"""Ladder levels 3, 4, 6 and 7 apply every check the skill defines (audit follow-up)."""

import json
import shutil
import unittest
import zipfile
from pathlib import Path

import numpy as np

from p3d.mesh.io import write_stl
from p3d.mesh.model import Mesh
from p3d.threemf.project_builder import build_project
from p3d.verify.ladder import run_ladder
from tests.helpers import box, temp_dir, write_bambu_like_3mf, write_gcode_3mf
from tests.test_project_builder import SETTINGS


def status(r):
    return {lv["level"]: lv["status"] for lv in r["levels"]}


class StrictLadderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = temp_dir(self)

    def test_duplicate_faces_fail_topology(self):
        m = box((10, 10, 10))
        dup = Mesh(m.vertices, np.vstack([m.faces, m.faces[:1]]))
        write_stl(dup, self.tmp / "d.stl")
        r = run_ladder(str(self.tmp / "d.stl"), str(self.tmp / "o"), render=False)
        self.assertEqual(status(r)["topology"], "failed")
        self.assertIn("duplicate_faces=1", " ".join(r["levels"][2]["findings"]))

    def test_disconnected_bodies_need_confirmation(self):
        two = Mesh.concatenate([box((5, 5, 5)), box((5, 5, 5), (20, 0, 0))])
        write_stl(two, self.tmp / "two.stl")
        r = run_ladder(str(self.tmp / "two.stl"), str(self.tmp / "o"), render=False)
        self.assertEqual(status(r)["topology"], "partial")
        r = run_ladder(str(self.tmp / "two.stl"), str(self.tmp / "o2"), render=False, expect_bodies=2)
        self.assertEqual(status(r)["topology"], "passed")
        r = run_ladder(str(self.tmp / "two.stl"), str(self.tmp / "o3"), render=False, expect_bodies=1)
        self.assertEqual(status(r)["topology"], "failed")

    def _with_changed_settings(self, src, dst):
        with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w") as zout:
            for info in zin.infolist():
                data = zin.read(info.filename)
                if info.filename == "Metadata/project_settings.config":
                    data = b'{"layer_height": "0.12"}'
                zout.writestr(info, data)
        return dst

    def test_protected_metadata_change_fails_unless_declared(self):
        a = write_bambu_like_3mf(self.tmp / "a.3mf")
        b = self._with_changed_settings(a, self.tmp / "b.3mf")
        r = run_ladder(str(b), str(self.tmp / "o"), before=str(a), render=False)
        self.assertEqual(status(r)["change_scope"], "failed")
        self.assertIn("metadata changed", r["evidence_statement"])
        r = run_ladder(str(b), str(self.tmp / "o2"), before=str(a), render=False,
                       allow_metadata_change=("Metadata/project_settings.config",))
        self.assertEqual(status(r)["change_scope"], "passed")

    def test_member_set_can_be_required(self):
        a = write_bambu_like_3mf(self.tmp / "a.3mf")
        b = self.tmp / "b.3mf"
        shutil.copy(a, b)
        with zipfile.ZipFile(b, "a") as z:
            z.writestr("Auxiliaries/extra.txt", "x")
        r = run_ladder(str(b), str(self.tmp / "o"), before=str(a), render=False, require_same_members=True)
        self.assertEqual(status(r)["change_scope"], "failed")

    def test_layer_analysis_flags_unsupported_mid_air_part(self):
        d = self.tmp
        (d / "settings.json").write_text(json.dumps(SETTINGS))
        write_stl(box((20, 20, 10)), d / "base.stl")
        write_stl(box((10, 10, 5), (5, 5, 20)), d / "floating.stl")   # 10 mm above the base: mid-air start
        (d / "job.json").write_text(json.dumps({"settings": "settings.json", "objects": [
            {"name": "o", "parts": [{"mesh": "base.stl"}, {"mesh": "floating.stl", "name": "floating"}]}]}))
        build_project(d / "job.json", d / "p.3mf")
        r = run_ladder(str(d / "p.3mf"), str(d / "o"), render=False)
        lv = r["levels"][5]
        self.assertEqual(lv["status"], "failed")
        self.assertIn("floating", " ".join(lv["findings"]))
        self.assertIn("geometric layer analysis", r["evidence_statement"])

    def test_layer_analysis_does_not_call_supported_mid_air_part_unsupported(self):
        d = self.tmp
        (d / "settings.json").write_text(json.dumps(dict(SETTINGS, enable_support="1")))
        write_stl(box((20, 20, 10)), d / "base.stl")
        write_stl(box((10, 10, 5), (5, 5, 20)), d / "floating.stl")
        (d / "job.json").write_text(json.dumps({"settings": "settings.json", "objects": [
            {"name": "o", "parts": [{"mesh": "base.stl"}, {"mesh": "floating.stl", "name": "floating"}]}]}))
        build_project(d / "job.json", d / "p.3mf")
        r = run_ladder(str(d / "p.3mf"), str(d / "o"), render=False)
        lv = r["levels"][5]
        self.assertEqual(lv["status"], "partial")
        joined = " ".join(lv["findings"])
        self.assertNotIn("support required but not enabled", joined)
        self.assertIn("inspect generated supports", joined)

    def _support_job(self, objects, enable_support="1"):
        d = self.tmp
        (d / "settings.json").write_text(json.dumps(dict(SETTINGS, enable_support=enable_support)))
        write_stl(box((20, 20, 10)), d / "base.stl")
        write_stl(box((10, 10, 5), (5, 5, 20)), d / "floating.stl")
        (d / "job.json").write_text(json.dumps({"settings": "settings.json", "objects": objects}))
        build_project(d / "job.json", d / "p.3mf")
        return run_ladder(str(d / "p.3mf"), str(d / "o"), render=False)["levels"][5]

    def test_part_level_support_off_overrides_enabled_project(self):
        lv = self._support_job([{"name": "o", "parts": [
            {"mesh": "base.stl"},
            {"mesh": "floating.stl", "name": "floating", "settings": {"enable_support": "0"}}]}])
        self.assertEqual(lv["status"], "failed")
        self.assertIn("support required but not enabled for: floating", " ".join(lv["findings"]))

    def test_same_part_name_in_another_object_does_not_share_support_state(self):
        lv = self._support_job([
            {"name": "a", "settings": {"enable_support": "0"}, "parts": [{"mesh": "base.stl", "name": "part"}]},
            {"name": "b", "parts": [{"mesh": "base.stl"}, {"mesh": "floating.stl", "name": "part"}]}])
        self.assertEqual(lv["status"], "partial")
        self.assertNotIn("support required but not enabled", " ".join(lv["findings"]))

    def _native(self, warnings=()):
        out = self.tmp / "slice"
        out.mkdir()
        pkg = write_gcode_3mf(out / "plate_1.gcode.3mf")
        (out / "result.json").write_text(json.dumps({"return_code": 0, "error_string": "Success.",
                                                     "sliced_plates": [{"warning_message": ""}]}))
        return {"ok": True, "problems": [], "gcode_files": [str(pkg)], "warnings": list(warnings),
                "result_path": str(out / "result.json")}

    def test_native_slice_alone_never_auto_passes(self):
        src = write_bambu_like_3mf(self.tmp / "a.3mf")
        r = run_ladder(str(src), str(self.tmp / "o"), render=False, native_slice=self._native())
        lv = r["levels"][6]
        self.assertEqual(lv["status"], "partial")               # no --info, no settings assertions
        self.assertIn("package_inspection", lv)
        self.assertTrue((self.tmp / "o" / "critical-layers" / "manifest.json").is_file())
        (self.tmp / "expect.json").write_text(json.dumps({"layer_height": "0.2"}))
        r = run_ladder(str(src), str(self.tmp / "o2"), render=False, native_slice=r["levels"][6]["native_slice"], native_info={"returncode": 0},
                       expect_settings=str(self.tmp / "expect.json"))
        self.assertEqual(r["levels"][6]["status"], "needs_judgment")   # rendered layers still need review
        r = run_ladder(str(src), str(self.tmp / "o3"), render=False, native_slice=r["levels"][6]["native_slice"],
                       native_info={"returncode": 3})
        self.assertEqual(r["levels"][6]["status"], "failed")


if __name__ == "__main__":
    unittest.main()
