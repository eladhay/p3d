import contextlib
import io
import json
import unittest
import zipfile
from pathlib import Path

from p3d.gcode import evidence as gev, toolpath
from p3d.threemf import assembly, report as tr
from tests.helpers import GCODE, temp_dir, write_bambu_like_3mf, write_gcode, write_gcode_3mf


class ThreeMFTests(unittest.TestCase):
    def setUp(self):
        self.tmp = temp_dir(self)

    def test_metadata_preservation_detection(self):
        a = write_bambu_like_3mf(self.tmp / "a.3mf")
        b = self.tmp / "b.3mf"
        with zipfile.ZipFile(a) as zin, zipfile.ZipFile(b, "w") as zout:
            for info in zin.infolist():
                data = zin.read(info.filename)
                if info.filename == "Metadata/project_settings.config":
                    data = b'{"layer_height": "0.12"}'
                zout.writestr(info.filename, data)
        cmp = tr.compare(tr.inspect(a), tr.inspect(b), [])
        self.assertEqual(cmp["metadata_changed_unallowed"], ["Metadata/project_settings.config"])
        allowed = tr.compare(tr.inspect(a), tr.inspect(b), ["Metadata/project_settings.config"])
        self.assertEqual(allowed["metadata_changed_unallowed"], [])

    def test_assembly_coherent_vs_exploded(self):
        good = assembly.analyze(write_bambu_like_3mf(self.tmp / "g.3mf", offsets_coherent=True), 1e-4)
        self.assertTrue(good["summary"]["saved_offsets_form_coherent_rest_pose_candidate"])
        bad = assembly.analyze(write_bambu_like_3mf(self.tmp / "b.3mf", offsets_coherent=False), 1e-4)
        self.assertFalse(bad["summary"]["saved_offsets_form_coherent_rest_pose_candidate"])


class GcodeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = temp_dir(self)

    def test_valid_package_and_features(self):
        r = gev.inspect_package(write_gcode_3mf(self.tmp / "g.gcode.3mf"))
        self.assertTrue(r["valid"])
        self.assertEqual(r["gcode"]["tool_change_count"], 1)
        self.assertIn("Support interface", r["gcode"]["features"])

    def test_md5_tamper_is_caught(self):
        p = self.tmp / "t.gcode.3mf"
        with zipfile.ZipFile(p, "w") as z:
            z.writestr("Metadata/plate_1.gcode", GCODE)
            z.writestr("Metadata/plate_1.gcode.md5", "0" * 32)
        self.assertFalse(gev.inspect_package(p)["valid"])

    def test_expected_settings_assertions(self):
        g = write_gcode(self.tmp / "x.gcode")
        ok = self.tmp / "ok.json"; ok.write_text(json.dumps({"layer_height": 0.2, "wall_loops": 2}))
        bad = self.tmp / "bad.json"; bad.write_text(json.dumps({"wall_loops": 3}))
        self.assertTrue(gev.inspect_package(g, expected_path=ok)["valid"])
        r = gev.inspect_package(g, expected_path=bad)
        self.assertFalse(r["valid"])
        self.assertEqual(r["settings_assertions"]["mismatches"]["wall_loops"]["actual"], "2")

    def test_failed_native_result_invalidates(self):
        g = write_gcode(self.tmp / "x.gcode")
        res = self.tmp / "result.json"; res.write_text(json.dumps({"return_code": 3, "error_string": "boom"}))
        self.assertFalse(gev.inspect_package(g, result_path=res)["valid"])

    def test_malformed_result_json_is_an_invalid_result_not_a_crash(self):
        g = write_gcode(self.tmp / "x.gcode")
        res = self.tmp / "result.json"
        for payload, reason in (([{"return_code": 0}], "result.json is not a JSON object"), ("Success.", None),
                                ({"return_code": 0, "error_string": "Success.", "sliced_plates": ["plate"]}, None)):
            res.write_text(json.dumps(payload))
            r = gev.inspect_package(g, result_path=res)
            if reason:
                self.assertFalse(r["valid"])
                self.assertEqual(r["slice_result"]["problems"], [reason])
            elif isinstance(payload, dict):                      # a stray plate entry: no plate fields, still valid
                self.assertTrue(r["valid"])
                self.assertIsNone(r["slice_result"]["total_seconds"])
            else:
                self.assertFalse(r["valid"])

    def test_layer_render_and_bundle_run_offline(self):
        g = write_gcode_3mf(self.tmp / "g.gcode.3mf")
        out = self.tmp / "layers"
        with contextlib.redirect_stdout(io.StringIO()):
            code = gev.main(["render", str(g), "--output-dir", str(out)])
        self.assertEqual(code, 0)
        self.assertTrue(list(out.glob("*.svg")) or list(out.rglob("*.svg")))

    def test_toolpath_views_are_framed_on_the_bed_and_flag_paths_outside_it(self):
        # a 180 x 180 bed named by the G-code; layer 2's support runs off it to x = 200 and back (two paths)
        text = GCODE.replace("; layer_height = 0.2", "; layer_height = 0.2\n; printable_area = 0x0,180x0,180x180,0x180")
        text = text.replace("G1 X5 Y0 E0.3", "G1 X200 Y0 E0.3")
        text = text.replace("T0\n", "T0\nG1 X-20 Y-20 F3000\nG1 X-10 Y-20 E2\n", 1)    # a start-G-code purge off the bed
        g = write_gcode(self.tmp / "bed.gcode", text)
        out = self.tmp / "bed-layers"
        m = gev.render_layers(g, out, [1, 2])
        self.assertEqual(m["bed_mm"], [0.0, 0.0, 180.0, 180.0])
        self.assertEqual((m["layers"]["1"]["segments_outside_bed"], m["layers"]["2"]["segments_outside_bed"]), (0, 2))
        # drawing layer 1 only still counts layer 2's paths off the bed in the whole-print total (not the purge
        # before layer 1)
        only = gev.render_layers(g, self.tmp / "bed-layer-1", [1])
        self.assertEqual((only["layers"]["1"]["segments_outside_bed"], only["segments_outside_bed_all_layers"]), (0, 2))
        one = (out / "layer-0001-feature.svg").read_text()
        self.assertIn('viewBox="-5.000 -185.000 190.000 190.000"', one)        # the bed and a margin
        self.assertIn('viewBox="-5.000 -185.000 210.000 190.000"', (out / "layer-0002-feature.svg").read_text())
        self.assertIn("M0.000 -0.000L180.000 -0.000L180.000 -180.000L0.000 -180.000Z", one)   # the bed outlined
        # no printable area: the former 330 x 320 frame, nothing said about the bed
        m = gev.render_layers(write_gcode(self.tmp / "plain.gcode"), self.tmp / "plain", [1])
        self.assertIsNone(m["bed_mm"])
        self.assertIsNone(m["layers"]["1"]["segments_outside_bed"])
        self.assertEqual(gev.bed_box({"printable_area": "nonsense"}), None)

    def test_a_bed_that_is_no_rectangle_counts_paths_off_its_cut_corners(self):
        octagon = gev.bed_outline({"printable_area": "20x0,160x0,180x20,180x160,160x180,20x180,0x160,0x20"})
        self.assertEqual(len(octagon), 8)
        self.assertEqual(gev.bed_box({"printable_area": "20x0,160x0,180x20,180x160,160x180,20x180,0x160,0x20"}),
                         (0.0, 0.0, 180.0, 180.0))
        seg = lambda *pts: {"points": list(pts)}                              # noqa: E731
        # inside the bed's box but off its cut corner; on the bed; on a cut edge (within the tolerance)
        self.assertEqual(gev.outside_bed([seg((2.0, 2.0)), seg((90.0, 90.0), (5.0, 30.0)), seg((10.0, 10.0))],
                                         octagon), 1)
        # a U-shaped bed: a straight move between its two arms crosses the notch, its ends both on the bed
        u = gev.bed_outline({"printable_area": "0x0,180x0,180x180,120x180,120x60,60x60,60x180,0x180"})
        self.assertEqual(gev.outside_bed([seg((30.0, 150.0), (150.0, 150.0)), seg((30.0, 30.0), (150.0, 30.0)),
                                          seg((30.0, 150.0), (30.0, 10.0), (150.0, 10.0), (150.0, 150.0))], u), 1)
        square = gev.bed_outline({"printable_area": "0x0,180x0,180x180,0x180"})
        # a reserved corner (an X1's cutter area): a point in it, and a move crossing it, are off the bed
        reserved = gev.bed_excluded({"bed_exclude_area": "0x0,20x0,20x20,0x20"})
        self.assertEqual(reserved, [(0.0, 0.0, 20.0, 20.0)])
        self.assertEqual(gev.outside_bed([seg((10.0, 10.0)), seg((30.0, 10.0), (10.0, 30.0)), seg((30.0, 5.0), (5.0, 15.0)),
                                          seg((40.0, 40.0), (90.0, 90.0)), seg((20.2, 5.0))], square, reserved), 2)
        # paths exactly OUTSIDE_TOL into the reserved corner, along its edge, are not deeper than the tolerance
        self.assertEqual(gev.outside_bed([seg((5.0, 0.5), (15.0, 0.5)), seg((19.5, 5.0), (19.5, 15.0)), seg((0.5, 0.5))],
                                         square, reserved), 0)
        self.assertEqual(gev.bed_excluded({}), [])
        self.assertEqual(gev.bed_excluded({"bed_exclude_area": "junk"}), [])
        self.assertEqual(gev.outside_bed([seg((2.0, 2.0)), seg((181.0, 90.0)), seg((90.0, 90.0))], square), 1)

    def test_path_stats_and_complexity_flag(self):
        s = toolpath.path_stats(write_gcode(self.tmp / "x.gcode"))
        self.assertEqual(s["first_layer_features"], ["Bottom surface", "Outer wall"])
        self.assertEqual(s["support_layer_count"], 1)
        cand = {"features": {"Internal solid infill": {"segments": 900, "short_fraction": 0.7},
                             "Outer wall": {"segments": 900, "short_fraction": 0.9}}}
        ctrl = {"features": {"Internal solid infill": {"segments": 100, "short_fraction": 0.1},
                             "Outer wall": {"segments": 100, "short_fraction": 0.1}}}
        cmp = toolpath.compare_path_complexity(cand, ctrl)
        flags = {f["feature"]: f["flagged"] for f in cmp["findings"]}
        self.assertTrue(flags["Internal solid infill"])
        self.assertFalse(flags["Outer wall"])  # dense outer walls can be intentional fidelity


if __name__ == "__main__":
    unittest.main()


class EditTests(unittest.TestCase):
    def test_mesh_only_edit_preserves_everything_else(self):
        from p3d.mesh.io import load_parts
        from p3d.threemf.edit import move_vertices
        tmp = temp_dir(self)
        src = write_bambu_like_3mf(tmp / "a.3mf")
        res = move_vertices(str(src), str(tmp / "b.3mf"), "3D/Objects/object_1.model",
                            [-6, -6, 4], [6, 6, 6], [0, 0, 1])
        self.assertEqual(res["moved_vertex_count"], 4)
        self.assertTrue(res["only_target_member_changed"])
        self.assertTrue(res["protected_metadata_unchanged"])
        self.assertEqual(load_parts(tmp / "b.3mf")[0].mesh.bounds[1][2], 11.0)   # 10 -> 11
        self.assertEqual(load_parts(src)[0].mesh.bounds[1][2], 10.0)              # source untouched
        with self.assertRaises(FileExistsError):
            move_vertices(str(src), str(tmp / "b.3mf"), "3D/Objects/object_1.model", [0] * 3, [1] * 3, [0] * 3)
