import json
import unittest
import zipfile
from pathlib import Path

import numpy as np

from p3d.cli import main as cli_main
from p3d.mesh.io import write_stl
from p3d.threemf.bambu_project import BambuProject
from p3d.threemf.numbers import matrix16, number_unsigned_zero, transform12
from p3d.threemf.project_builder import (BuildError, build_project, load_settings, plate_columns, plate_origin,
                                         rotation)
from tests.helpers import box, temp_dir

SETTINGS = {
    "version": "02.08.02.61",
    "printable_area": ["0x0", "350x0", "350x320", "0x320"],
    "printable_height": "325",
    "bed_exclude_area": [],
    "extruder_printable_area": ["0x0,325x0,325x320,0x320", "25x0,350x0,350x320,25x320"],
    "filament_colour": ["#FFFFFF", "#000000", "#FF0000", "#00FF00"],
    "filament_type": ["PLA", "PLA", "PLA", "PLA"],
    "layer_height": "0.2",
    "initial_layer_print_height": "0.2",
    "wall_loops": "2",
    "enable_support": "0",
    "enable_prime_tower": "0",
    "prime_tower_width": "35",
    "wipe_tower_x": ["165"],
    "wipe_tower_y": ["250"],
}


class Job:
    def __init__(self, test):
        self.dir = temp_dir(test)          # removed when the test finishes
        (self.dir / "settings.json").write_text(json.dumps(SETTINGS))

    def stl(self, name, size, origin=(0, 0, 0)):
        write_stl(box(size, origin), self.dir / name)
        return name

    def write(self, **job):
        job.setdefault("settings", "settings.json")
        path = self.dir / "job.json"
        path.write_text(json.dumps(job))
        return path


class ProjectBuilderTest(unittest.TestCase):
    def test_plate_layout_matches_studio(self):
        self.assertEqual([plate_columns(n) for n in (1, 2, 3, 4, 5, 9, 10, 36)], [1, 2, 2, 2, 3, 3, 4, 6])
        np.testing.assert_allclose(plate_origin(0, 1, 350, 320), [0, 0, 0])
        np.testing.assert_allclose(plate_origin(1, 2, 350, 320), [420, 0, 0])
        np.testing.assert_allclose(plate_origin(2, 3, 350, 320), [0, -384, 0])

    def test_transform_text_is_column_major_and_writers_differ_only_in_signed_zero(self):
        m = np.array([[1, -0.0, 0, 10], [0, 0.5, -1, 20.25], [0, 1, 1 / 3, -0.0], [0, 0, 0, 1]])
        self.assertEqual(transform12(m), "1 0 0 -0 0.5 1 0 -1 0.333333333 10 20.25 -0")
        self.assertEqual(transform12(m, number_unsigned_zero), "1 0 0 0 0.5 1 0 -1 0.333333333 10 20.25 0")
        self.assertEqual(matrix16(m).split()[:4], ["1", "-0", "0", "10"])
        self.assertEqual(matrix16(m, number_unsigned_zero).split()[:4], ["1", "0", "0", "10"])

    def test_rotation_order_is_x_then_y_then_z(self):
        p = np.array([0, 1, 0, 1.0])
        np.testing.assert_allclose((rotation([90, 0, 0]) @ p)[:3], [0, 0, 1], atol=1e-12)
        np.testing.assert_allclose((rotation([90, 0, 90]) @ p)[:3], [0, 0, 1], atol=1e-12)
        np.testing.assert_allclose((rotation([0, 0, 90]) @ p)[:3], [-1, 0, 0], atol=1e-12)

    def test_multicolour_multipart_build_round_trips(self):
        j = Job(self)
        body, cap = j.stl("body.stl", (20, 20, 10)), j.stl("cap.stl", (20, 20, 5), (0, 0, 10))
        other = j.stl("other.stl", (30, 10, 8), (500, 500, 7))   # arbitrary source frame
        job = j.write(title="t", objects=[
            {"name": "figure", "parts": [{"mesh": body, "filament": 1}, {"mesh": cap, "filament": 3, "name": "cap"}]},
            {"name": "other", "parts": [{"mesh": other, "filament": 2}]}])
        out = j.dir / "out" / "project.3mf"
        r = build_project(job, out)
        self.assertTrue(r["roundtrip"]["ok"], r["roundtrip"])
        self.assertLess(r["roundtrip"]["max_vertex_error_mm"], 1e-6)
        self.assertEqual(r["plates"], 1)
        proj = BambuProject(str(out))
        self.assertEqual(sorted((v.name, v.extruder, v.plate) for v in proj.volumes),
                         [("body", 1, 1), ("cap", 3, 1), ("other", 2, 1)])
        allv = np.vstack([v.world_mesh().vertices for v in proj.volumes])
        self.assertAlmostEqual(allv[:, 2].min(), 0.0, places=6)
        self.assertTrue((allv[:, 0] >= 0).all() and (allv[:, 0] <= 350).all())
        self.assertTrue((allv[:, 1] >= 0).all() and (allv[:, 1] <= 320).all())
        # the two parts keep their relative placement (cap sits on the body)
        cap_v = next(v for v in proj.volumes if v.name == "cap").world_mesh().vertices
        self.assertAlmostEqual(cap_v[:, 2].min(), 10.0, places=6)
        with zipfile.ZipFile(out) as z:
            names = z.namelist()
            model = z.read("3D/3dmodel.model").decode()
            settings = json.loads(z.read("Metadata/project_settings.config"))
        self.assertIn('<metadata name="Application">BambuStudio-02.08.02.61</metadata>', model)
        self.assertEqual(settings, SETTINGS)
        for member in ("[Content_Types].xml", "_rels/.rels", "3D/_rels/3dmodel.model.rels",
                       "3D/Objects/object_1.model", "Metadata/model_settings.config", "Metadata/p3d_build.json"):
            self.assertIn(member, names)
        self.assertEqual(r["bed_contact"][0]["contact_area_mm2"], 400.0)
        self.assertEqual([p["colour"] for p in r["layout"][0]["parts"]], ["#FFFFFF", "#FF0000"])
        self.assertEqual(r["warnings"], [])  # auto placement stays where both nozzles reach

    def test_single_auto_object_is_centred_in_common_nozzle_area(self):
        j = Job(self)
        cube = j.stl("cube.stl", (20, 20, 20), (-3, 7, 2))
        r = build_project(j.write(objects=[{"name": "a", "parts": [{"mesh": cube}]}]), j.dir / "c.3mf")
        self.assertEqual(r["layout"][0]["centre_on_plate_mm"], [175.0, 160.0])

    def test_orientation_is_applied_and_height_checked(self):
        j = Job(self)
        tall = j.stl("tall.stl", (10, 20, 330))
        with self.assertRaises(BuildError) as ctx:
            build_project(j.write(objects=[{"name": "tall", "parts": [{"mesh": tall}]}]), j.dir / "a.3mf")
        self.assertIn("printable height", str(ctx.exception))
        r = build_project(j.write(objects=[{"name": "tall", "rotate_deg": [0, 90, 0], "parts": [{"mesh": tall}]}]),
                          j.dir / "b.3mf")
        self.assertAlmostEqual(r["layout"][0]["height_mm"], 10.0, places=6)
        self.assertFalse((j.dir / "a.3mf").exists())

    def test_overflow_goes_to_next_plate_only_when_auto(self):
        j = Job(self)
        big = j.stl("big.stl", (300, 300, 5))
        objs = [{"name": f"b{i}", "plate": "auto", "parts": [{"mesh": big}]} for i in range(2)]
        r = build_project(j.write(objects=objs), j.dir / "auto.3mf")
        self.assertEqual(r["plates"], 2)
        self.assertEqual(sorted(x["plate"] for x in r["layout"]), [1, 2])
        self.assertEqual(r["layout"][1]["plate_origin_world_mm"], [420.0, 0.0, 0.0])
        proj = BambuProject(str(j.dir / "auto.3mf"))
        self.assertEqual(sorted(proj.plates), [1, 2])
        pinned = [{"name": f"b{i}", "plate": 1, "parts": [{"mesh": big}]} for i in range(2)]
        with self.assertRaises(BuildError) as ctx:
            build_project(j.write(objects=pinned), j.dir / "pinned.3mf")
        self.assertIn("not moved elsewhere automatically", str(ctx.exception))

    def test_explicit_positions_are_checked_not_moved(self):
        j = Job(self)
        cube = j.stl("cube.stl", (20, 20, 20))
        r = build_project(j.write(objects=[{"name": "a", "position_mm": [100, 100], "parts": [{"mesh": cube}]}]),
                          j.dir / "ok.3mf")
        self.assertEqual(r["layout"][0]["centre_on_plate_mm"], [100.0, 100.0])
        clash = [{"name": "a", "position_mm": [100, 100], "parts": [{"mesh": cube}]},
                 {"name": "b", "position_mm": [110, 100], "parts": [{"mesh": cube}]}]
        with self.assertRaises(BuildError):
            build_project(j.write(objects=clash), j.dir / "clash.3mf")
        with self.assertRaises(BuildError):
            build_project(j.write(objects=[{"name": "a", "position_mm": [345, 100], "parts": [{"mesh": cube}]}]),
                          j.dir / "edge.3mf")

    def test_settings_changes_are_declared_and_validated(self):
        j = Job(self)
        cube = j.stl("cube.stl", (20, 20, 20))
        r = build_project(j.write(settings_overrides={"layer_height": 0.12, "enable_support": True},
                                  filament_colours={"2": "#123456"},
                                  objects=[{"name": "a", "settings": {"wall_loops": 4},
                                            "parts": [{"mesh": cube, "filament": 2, "settings": {"wall_loops": 3}}]}]),
                          j.dir / "s.3mf")
        keys = [d["key"] for d in r["settings_diff"]]
        self.assertEqual(keys, ["layer_height", "enable_support", "filament_colour"])
        with zipfile.ZipFile(j.dir / "s.3mf") as z:
            s = json.loads(z.read("Metadata/project_settings.config"))
            cfg = z.read("Metadata/model_settings.config").decode()
        self.assertEqual((s["layer_height"], s["enable_support"], s["filament_colour"][1]), ("0.12", "1", "#123456"))
        self.assertIn('<metadata key="wall_loops" value="4"/>', cfg)
        self.assertIn('<metadata key="wall_loops" value="3"/>', cfg)
        bad = j.write(settings_overrides={"no_such_key": 1, "filament_type": "PETG"},
                      objects=[{"name": "a", "parts": [{"mesh": cube, "filament": 9}]}])
        with self.assertRaises(BuildError) as ctx:
            build_project(bad, j.dir / "bad.3mf")
        text = str(ctx.exception)
        self.assertIn("no_such_key", text)
        self.assertIn("filament_type", text)
        self.assertIn("filament 9", text)

    def test_overrides_cannot_change_the_bed_placement_uses(self):
        # placement, bed checks and plate origins read the template's bed: an override of it would describe a
        # different bed from the one the parts were checked against, so it is refused, not written
        j = Job(self)
        cube = j.stl("cube.stl", (20, 20, 20))
        for key, value in (("printable_area", ["0x0", "100x0", "100x100", "0x100"]), ("printable_height", "10"),
                           ("bed_exclude_area", ["0x0", "50x0", "50x50", "0x50"]),
                           ("extruder_printable_area", ["0x0,300x0,300x320,0x320", "50x0,350x0,350x320,50x320"])):
            with self.subTest(key=key), self.assertRaises(BuildError) as ctx:
                build_project(j.write(settings_overrides={key: value},
                                      objects=[{"name": "a", "parts": [{"mesh": cube}]}]), j.dir / f"{key}.3mf")
            self.assertIn(f"setting {key!r} defines the printer's bed", str(ctx.exception))
            self.assertFalse((j.dir / f"{key}.3mf").exists())

    def test_template_from_project_and_no_overwrite(self):
        j = Job(self)
        cube = j.stl("cube.stl", (20, 20, 20))
        first = j.dir / "first.3mf"
        build_project(j.write(objects=[{"name": "a", "parts": [{"mesh": cube}]}]), first)
        tpl = load_settings(first)
        self.assertEqual(tpl.application, "BambuStudio-02.08.02.61")
        self.assertEqual(tpl.settings, SETTINGS)
        job = j.write(settings="first.3mf", objects=[{"name": "a", "parts": [{"mesh": cube}]}])
        with self.assertRaises(FileExistsError):
            build_project(job, first)
        build_project(job, j.dir / "second.3mf")

    def test_multi_mesh_source_needs_explicit_selection(self):
        from tests.helpers import write_bambu_like_3mf
        j = Job(self)
        src = write_bambu_like_3mf(j.dir / "src.3mf")
        with self.assertRaises(BuildError) as ctx:
            build_project(j.write(objects=[{"name": "a", "parts": [{"mesh": "src.3mf"}]}]), j.dir / "x.3mf")
        self.assertIn("select", str(ctx.exception))
        from p3d.mesh.io import load_parts
        name = load_parts(src)[0].name
        r = build_project(j.write(objects=[{"name": "a", "parts": [{"mesh": "src.3mf", "select": name}]}]), j.dir / "y.3mf")
        self.assertTrue(r["roundtrip"]["ok"])

    def test_nozzle_reach_and_prime_tower_warnings(self):
        j = Job(self)
        (j.dir / "settings.json").write_text(json.dumps({**SETTINGS, "enable_prime_tower": "1"}))
        a, b = j.stl("a.stl", (20, 20, 20)), j.stl("b.stl", (20, 20, 20))
        r = build_project(j.write(objects=[
            {"name": "left", "plate": 1, "position_mm": [12, 100], "parts": [{"mesh": a, "filament": 1}]},
            {"name": "tower", "plate": 1, "position_mm": [180, 260], "parts": [{"mesh": b, "filament": 2}]}]),
            j.dir / "w.3mf")
        text = " ".join(r["warnings"])
        self.assertIn("'left' lies outside the printable area of nozzle(s) [2]", text)
        self.assertIn("prime-tower", text)

    def test_cli_reports_problems_with_exit_2(self):
        import contextlib, io
        j = Job(self)
        with contextlib.redirect_stdout(io.StringIO()):
            self._cli(j)

    def _cli(self, j):
        job = j.write(objects=[{"name": "a", "parts": [{"mesh": "missing.stl"}]}])
        self.assertEqual(cli_main(["build-3mf", str(job), "--out", str(j.dir / "o.3mf")]), 2)
        cube = j.stl("cube.stl", (5, 5, 5))
        job = j.write(objects=[{"name": "a", "parts": [{"mesh": cube}]}])
        self.assertEqual(cli_main(["build-3mf", str(job), "--out", str(j.dir / "o.3mf")]), 0)

    def test_engine_layer_analysis_reads_built_project(self):
        from p3d.assembly.pipeline import analyse_project_layers
        j = Job(self)
        cube = j.stl("cube.stl", (20, 20, 4))
        build_project(j.write(objects=[{"name": "a", "parts": [{"mesh": cube}]}]), j.dir / "l.3mf")
        r = analyse_project_layers(str(j.dir / "l.3mf"), log=lambda *a: None)
        self.assertAlmostEqual(r["volumes"][0]["first_layer_area_mm2"], 400.0, delta=20.0)

    def test_agent_tool_stays_in_workspace(self):
        from p3d.agent.tools import Workspace, build_tools
        from p3d.config import Config
        j = Job(self)
        cube = j.stl("cube.stl", (5, 5, 5))
        j.write(objects=[{"name": "a", "parts": [{"mesh": cube}]}])
        _, handlers = build_tools(Workspace(str(j.dir)), Config.load())
        r = handlers["build_project_3mf"]("job.json", "outputs/p.3mf")
        self.assertTrue(r["roundtrip"]["ok"])
        (j.dir / "job2.json").write_text(json.dumps({"settings": "settings.json", "objects": [
            {"name": "a", "parts": [{"mesh": "../../etc/passwd"}]}]}))
        with self.assertRaises(PermissionError):
            handlers["build_project_3mf"]("job2.json", "outputs/q.3mf")


if __name__ == "__main__":
    unittest.main()
