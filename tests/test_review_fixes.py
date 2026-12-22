"""Regression tests for review follow-ups: slice acceptance, stale outputs, bundle binding, live summary,
inventory quantities, topology defects, signed slicer compensation and attribute-order-free 3MF parsing."""

import contextlib
import io
import json
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

from p3d import cli
from p3d.gcode import evidence as gev
from p3d.inventory.store import Inventory, Item
from p3d.mesh.io import write_stl
from p3d.mesh.model import Mesh
from p3d.preflight import record as pf
from p3d.threemf.fastmesh import read_member_meshes
from p3d.tools import bambu_studio
from p3d.tools.base import RunResult
from p3d.verify import contract as ct
from p3d.verify.ladder import run_ladder
from tests.helpers import box, temp_dir, write_gcode_3mf


class SliceResultRuleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = temp_dir(self)
        self.art = write_gcode_3mf(self.tmp / "plate_1.gcode.3mf")

    def _result(self, **payload):
        path = self.tmp / "result.json"
        path.write_text(json.dumps(payload))
        return path

    def test_package_needs_success_error_string_as_well_as_return_code_zero(self):
        ok = gev.inspect_package(self.art, self._result(return_code=0, error_string="Success."))
        self.assertTrue(ok["valid"])
        bad = gev.inspect_package(self.art, self._result(return_code=0, error_string="Fail"))
        self.assertFalse(bad["valid"])
        self.assertEqual(bad["slice_result"]["problems"], ["error_string='Fail'"])

    def test_native_validator_and_package_share_the_rule(self):
        self._result(return_code=0, error_string="Fail")
        v = bambu_studio.validate_slice_output(str(self.tmp))
        self.assertFalse(v["ok"])
        self.assertIn("error_string='Fail'", v["problems"])

    def test_native_validator_reads_stray_plate_entries_as_absent(self):
        self._result(return_code=0, error_string="Success.", sliced_plates=["plate", {"warning_message": "w"}])
        v = bambu_studio.validate_slice_output(str(self.tmp))
        self.assertTrue(v["ok"])
        self.assertEqual(v["warnings"], ["w"])

    def test_md5_sidecar_is_not_a_gcode_artifact(self):
        self._result(return_code=0, error_string="Success.")
        self.art.unlink()
        (self.tmp / "plate_1.gcode.md5").write_text("0" * 32)
        v = bambu_studio.validate_slice_output(str(self.tmp))
        self.assertFalse(v["ok"])
        self.assertIn("no G-code output found", v["problems"])
        (self.tmp / "plate_1.gcode").write_text(";")
        v = bambu_studio.validate_slice_output(str(self.tmp))
        self.assertTrue(v["ok"])
        self.assertEqual([Path(g).name for g in v["gcode_files"]], ["plate_1.gcode"])


def _studio_cfg(workspace: Path):
    """A native runtime that exists (any executable) and no sandbox: confinement is what is under test."""
    import sys
    from p3d.config import Config
    return Config(workspace_root=str(workspace), bambu_runtime="native", bambu_studio_bin=sys.executable,
                  sandbox="none")


class StaleSliceOutputTests(unittest.TestCase):
    def test_reused_out_dir_cannot_validate_previous_artifacts(self):
        out = temp_dir(self) / "slice"
        out.mkdir()
        (out / "result.json").write_text(json.dumps({"return_code": 0, "error_string": "Success."}))
        for name in ("plate_1.gcode", "plate_1.gcode.md5", "plate_1.gcode.3mf", "notes.txt"):
            (out / name).write_text(";")
        (out / "Metadata").mkdir()
        (out / "Metadata" / "plate_1.gcode").write_text(";")
        project = out / "model.3mf"
        project.write_text("project")
        failed = RunResult(["bambu-studio"], 1)
        with mock.patch.object(bambu_studio, "studio", return_value=failed) as studio:
            v = bambu_studio.slice_project(str(project), str(out), str(out / "datadir"), cfg=_studio_cfg(out.parent))
        studio.assert_called_once()
        self.assertFalse(v["ok"])
        self.assertIn("result.json is missing", v["problems"])
        self.assertIn("no G-code output found", v["problems"])
        self.assertEqual(len(v["removed_stale_outputs"]), 5)
        self.assertTrue((out / "notes.txt").is_file())
        self.assertTrue(project.is_file())

    def test_out_dir_outside_the_workspace_is_rejected_before_cleanup(self):
        from p3d.tools.base import ToolUnavailable
        ws, outside = temp_dir(self), temp_dir(self)
        project = ws / "model.3mf"
        project.write_text("project")
        (outside / "plate_1.gcode").write_text("; sentinel")
        (outside / "result.json").write_text("{}")
        (ws / "link").symlink_to(outside, target_is_directory=True)   # a symlink inside resolves outside
        for out in (outside, ws / "link"):
            with mock.patch.object(bambu_studio, "studio") as studio, self.assertRaises(ToolUnavailable):
                bambu_studio.slice_project(str(project), str(out), str(ws / "datadir"), cfg=_studio_cfg(ws))
            studio.assert_not_called()
        self.assertEqual((outside / "plate_1.gcode").read_text(), "; sentinel")
        self.assertTrue((outside / "result.json").is_file())

    def test_missing_runtime_is_found_before_cleanup(self):
        from p3d.tools.base import ToolUnavailable
        ws = temp_dir(self)
        (ws / "out").mkdir()
        (ws / "out" / "plate_1.gcode").write_text("; sentinel")
        cfg = _studio_cfg(ws)
        cfg.bambu_studio_bin = str(ws / "no-such-studio")
        with self.assertRaises(ToolUnavailable):
            bambu_studio.slice_project(str(ws / "model.3mf"), str(ws / "out"), str(ws / "datadir"), cfg=cfg)
        self.assertTrue((ws / "out" / "plate_1.gcode").is_file())

    def test_input_project_in_out_dir_is_kept(self):
        out = temp_dir(self)
        project = out / "job.gcode.3mf"
        project.write_text(";")
        removed = bambu_studio.clear_slice_outputs(str(out), keep=[str(project)])
        self.assertEqual(removed, [])
        self.assertTrue(project.is_file())


class ApprovalBundleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = temp_dir(self)
        self.art = write_gcode_3mf(self.tmp / "a.gcode.3mf")
        self.sha = gev.sha256(self.art)

    def _gaps(self, manifest):
        rec = pf.build_preflight(str(self.art), {}, str(self.tmp / "o"), approval_bundle_manifest=manifest)
        return " | ".join(rec["unresolved_gaps"])

    def test_nonexistent_manifest_is_a_gap(self):
        self.assertIn("approval-bundle manifest", self._gaps(str(self.tmp / "missing.json")))

    def test_manifest_for_another_artifact_is_a_gap(self):
        path = self.tmp / "bundle-manifest.json"
        path.write_text(json.dumps({"artifact_sha256": "0" * 64, "artifact_valid": True,
                                    "artifact_unchanged_during_evidence_generation": True}))
        self.assertIn("different artifact hash", self._gaps(str(path)))
        path.write_text(json.dumps({"artifact_sha256": self.sha, "artifact_valid": True,
                                    "artifact_unchanged_during_evidence_generation": True}))
        gaps = self._gaps(str(path))
        self.assertNotIn("different artifact hash", gaps)
        self.assertNotIn("approval-bundle manifest", gaps)


class LiveSummaryTests(unittest.TestCase):
    def test_missing_hms_count_fails_closed(self):
        tmp = temp_dir(self)
        path = tmp / "current-state-summary.json"
        path.write_text(json.dumps({"summary": {"latest_device_timestamp": 1_000_000_000_000}}))
        gaps = []
        pf.check_live_summary(str(path), gaps, now=1_000_000_000.0 + 5)
        text = " | ".join(gaps)
        self.assertIn("active HMS item count", text)
        self.assertNotIn("stale", text)


class InventoryQuantityTests(unittest.TestCase):
    def _inv(self):
        return Inventory([Item("pin", "hardware", "8 mm pin", procurement="delivered", received_quantity=4)])

    def test_negative_reserve_and_consume_are_rejected(self):
        inv = self._inv()
        with self.assertRaises(ValueError):
            inv.reserve("pin", -10)
        with self.assertRaises(ValueError):
            inv.consume("pin", -10)
        self.assertEqual(inv.get("pin").available, 4)

    def test_bom_demand_is_summed_per_item(self):
        inv = Inventory([Item("pin", "hardware", "8 mm pin", procurement="delivered", received_quantity=1)])
        r = inv.check_bom([{"id": "pin", "required_quantity": 1}, {"id": "pin", "required_quantity": 1}])
        self.assertFalse(r["buildable"])
        self.assertEqual([x["status"] for x in r["lines"]], ["insufficient_verified_stock"] * 2)
        self.assertEqual(r["lines"][0]["total_required"], 2)
        self.assertEqual(len(r["blockers"]), 1)                         # one item, one shortfall
        self.assertIn("need 2", r["blockers"][0])
        self.assertTrue(inv.check_bom([{"id": "pin", "required_quantity": 1}])["buildable"])

    def test_bom_quantities_must_be_whole_and_not_negative(self):
        inv = self._inv()
        for bad in (-1, 1.5, "1.5", True, None):
            with self.subTest(quantity=bad):
                r = inv.check_bom([{"id": "pin", "required_quantity": bad}, {"id": "pin", "required_quantity": 4}])
                self.assertFalse(r["buildable"])
                self.assertEqual(r["lines"][0]["status"], "invalid_quantity")
                self.assertIn("required_quantity", r["blockers"][0])
        self.assertTrue(inv.check_bom([{"id": "pin", "required_quantity": 2.0}, {"id": "pin", "required_quantity": "2"}])
                        ["buildable"])

    def test_quarantined_stock_is_not_offered(self):
        inv = Inventory([Item("pin", "hardware", "8 mm pin", procurement="delivered", received_quantity=4,
                              use_evidence="quarantined")])
        self.assertEqual(inv.get("pin").available, 0)
        self.assertFalse(inv.check_bom([{"id": "pin", "required_quantity": 1}])["buildable"])

    def test_an_empty_measurement_does_not_promote(self):
        inv = self._inv()
        for empty in ({}, None, [("od_mm", 8)]):
            with self.assertRaises(ValueError):
                inv.record_measurement("pin", empty)
        self.assertEqual(inv.get("pin").use_evidence, "listing_only")

    def test_cli_refuses_negative_reservation_without_saving(self):
        path = temp_dir(self) / "inv.json"
        self._inv().save(str(path))
        before = path.read_text()
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            code = cli.main(["inventory", "reserve", "--file", str(path), "--id", "pin", "--quantity", "-10"])
        self.assertEqual(code, 2)
        self.assertEqual(path.read_text(), before)


class TopologyDefectTests(unittest.TestCase):
    def test_degenerate_face_fails_topology(self):
        tmp = temp_dir(self)
        m = box((10, 10, 10))
        write_stl(Mesh(m.vertices, np.vstack([m.faces, [[0, 1, 1]]])), tmp / "g.stl")
        r = run_ladder(str(tmp / "g.stl"), str(tmp / "o"), render=False)
        topo = r["levels"][2]
        self.assertEqual(topo["status"], "failed")
        self.assertIn("degenerate_faces=", " ".join(topo["findings"]))


class SlicerCompensationSignTests(unittest.TestCase):
    def test_pin_slicer_compensation_is_signed_like_cad(self):
        extras = [ct.Allowance("xy_fit", 0.1, "slicer")]
        pin = ct.ToleranceStack(measured_mm=8.0, feature="pin", extras=extras).resolve()
        hole = ct.ToleranceStack(measured_mm=8.0, feature="hole", extras=extras).resolve()
        self.assertAlmostEqual(pin["slicer_compensation_mm"], -0.1)
        self.assertAlmostEqual(hole["slicer_compensation_mm"], 0.1)
        none = ct.ToleranceStack(measured_mm=8.0, feature="pin").resolve()
        self.assertEqual(json.dumps(none["slicer_compensation_mm"]), "0.0")


class FastMeshAttributeOrderTests(unittest.TestCase):
    def _member(self, verts, tris):
        path = temp_dir(self) / "m.3mf"
        xml = ('<model><resources><object id="7" type="model"><mesh><vertices>' + verts + '</vertices>'
               '<triangles>' + tris + '</triangles></mesh></object></resources></model>')
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("3D/Objects/object_1.model", xml)
        with zipfile.ZipFile(path) as z:
            return read_member_meshes(z, "3D/Objects/object_1.model")[7]

    def test_shuffled_attribute_order_matches_core_order(self):
        m = box((1, 2, 3))
        core = self._member(
            "".join(f'<vertex x="{x}" y="{y}" z="{z}"/>' for x, y, z in m.vertices),
            "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in m.faces))
        shuffled = self._member(
            "".join(f"<vertex z='{z}'  x=\"{x}\" y = \"{y}\"/>" for x, y, z in m.vertices),
            "".join(f'<triangle p1="0" v3="{c}" v1="{a}" pid="1" v2="{b}"/>' for a, b, c in m.faces))
        np.testing.assert_allclose(core.vertices, m.vertices)
        np.testing.assert_array_equal(core.faces, m.faces)
        np.testing.assert_allclose(shuffled.vertices, m.vertices)
        np.testing.assert_array_equal(shuffled.faces, m.faces)

    def test_missing_coordinate_is_an_error_not_a_misaligned_mesh(self):
        with self.assertRaises(ValueError):
            self._member('<vertex y="0" x="0"/><vertex z="1" y="0" x="0"/>', "")


if __name__ == "__main__":
    unittest.main()
