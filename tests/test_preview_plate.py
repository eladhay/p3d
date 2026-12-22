"""The assembled preview takes its bed and plate settings from the source project, not fixed defaults."""
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from p3d.threemf.assembled_writer import write_assembled
from p3d.threemf.bambu_project import BambuProject
from tests.helpers import box, centred, write_saved_assembly_3mf

PLATE = ('<plate><metadata key="plater_id" value="1"/><metadata key="plater_name" value="src"/>'
         '<metadata key="locked" value="false"/><metadata key="filament_map_mode" value="Auto For Flush"/>'
         '<metadata key="filament_maps" value="1 1"/><metadata key="filament_volume_maps" value="0 0"/>'
         '<metadata key="thumbnail_file" value="Metadata/plate_1.png"/>'
         '<metadata key="prediction" value="5321"/><metadata key="weight" value="41.2"/>'
         '<metadata key="outside" value="false"/><metadata key="support_used" value="false"/>')


def _project(path: Path, settings: dict) -> Path:
    obj = {"id": 1, "parts": [(centred(box((40, 30, 20))), np.eye(4), "normal_part")],
           "saved": np.eye(4), "offset": np.zeros(3)}
    tmp = write_saved_assembly_3mf(path.with_suffix(".tmp.3mf"), [obj])
    with zipfile.ZipFile(tmp) as zin, zipfile.ZipFile(path, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "Metadata/project_settings.config":
                data = json.dumps(settings).encode()
            elif info.filename == "Metadata/model_settings.config":
                data = data.replace(b'<plate><metadata key="plater_id" value="1"/>', PLATE.encode())
            zout.writestr(info, data)
    return path


def _item_xy(out: Path):
    with zipfile.ZipFile(out) as z:
        model = z.read("3D/3dmodel.model").decode()
    tf = model.split('<item ')[1].split('transform="')[1].split('"')[0].split()
    return float(tf[9]), float(tf[10])


class PreviewPlateTests(unittest.TestCase):
    def test_preview_is_centred_on_the_projects_own_bed(self):
        with tempfile.TemporaryDirectory() as d:
            src = _project(Path(d) / "mini.3mf", {"printable_area": ["0x0", "180x0", "180x180", "0x180"],
                                                   "printable_height": "180", "filament_colour": ["#FFF", "#000"]})
            r = write_assembled(BambuProject(str(src)), {1: np.eye(4)}, str(Path(d) / "out.3mf"), object_level=True)
            self.assertEqual(_item_xy(Path(d) / "out.3mf"), (90.0, 90.0))
            self.assertEqual(r["bed"]["size_mm"], [180.0, 180.0])
            self.assertEqual((r["bed"]["centre"], r["bed"]["preview_centre"]), ([90.0, 90.0], [90.0, 90.0]))
            self.assertTrue(r["bed"]["fits"])

    def test_a_multi_nozzle_preview_is_centred_on_the_common_nozzle_area(self):
        with tempfile.TemporaryDirectory() as d:
            src = _project(Path(d) / "dual.3mf", {"printable_area": ["0x0", "200x0", "200x180", "0x180"],
                                                   "extruder_printable_area": ["0x0,180x0,180x180,0x180",
                                                                               "30x0,200x0,200x180,30x180"],
                                                   "printable_height": "180"})
            r = write_assembled(BambuProject(str(src)), {1: np.eye(4)}, str(Path(d) / "out.3mf"), object_level=True)
            self.assertEqual(_item_xy(Path(d) / "out.3mf"), (105.0, 90.0))   # middle of x 30..180, not of 0..200
            self.assertEqual(r["bed"]["size_mm"], [200.0, 180.0])             # the full bed is still reported
            self.assertEqual(r["bed"]["centre"], [100.0, 90.0])               # its centre beside its size
            self.assertEqual(r["bed"]["preview_centre"], [105.0, 90.0])       # where the preview was placed
            self.assertTrue(r["bed"]["fits"])

    def test_without_a_printable_area_the_legacy_centre_is_kept(self):
        with tempfile.TemporaryDirectory() as d:
            src = _project(Path(d) / "bare.3mf", {"layer_height": "0.2"})
            r = write_assembled(BambuProject(str(src)), {1: np.eye(4)}, str(Path(d) / "out.3mf"), object_level=True)
            self.assertEqual(_item_xy(Path(d) / "out.3mf"), (128.0, 128.0))
            self.assertEqual((r["bed"]["centre"], r["bed"]["preview_centre"]), (None, [128.0, 128.0]))
            self.assertIsNone(r["bed"]["fits"])

    def test_oversized_assembly_is_reported_as_not_fitting(self):
        with tempfile.TemporaryDirectory() as d:
            src = _project(Path(d) / "tiny.3mf", {"printable_area": ["0x0", "35x0", "35x35", "0x35"],
                                                   "printable_height": "15"})
            r = write_assembled(BambuProject(str(src)), {1: np.eye(4)}, str(Path(d) / "out.3mf"), object_level=True)
            self.assertFalse(r["bed"]["fits"])

    def test_fit_is_judged_where_the_preview_is_actually_placed(self):
        with tempfile.TemporaryDirectory() as d:
            src = _project(Path(d) / "corner.3mf", {"printable_area": ["0x0", "180x0", "180x180", "0x180"],
                                                     "printable_height": "180"})
            r = write_assembled(BambuProject(str(src)), {1: np.eye(4)}, str(Path(d) / "out.3mf"), object_level=True,
                                bed_centre=(0.0, 0.0))
            self.assertFalse(r["bed"]["fits"])                # half of it hangs off the plate's corner

    def test_a_footprint_over_an_excluded_bed_corner_does_not_fit(self):
        with tempfile.TemporaryDirectory() as d:
            src = _project(Path(d) / "excl.3mf", {"printable_area": ["0x0", "180x0", "180x180", "0x180"],
                                                   "bed_exclude_area": ["0x0", "100x0", "100x100", "0x100"],
                                                   "printable_height": "180"})
            r = write_assembled(BambuProject(str(src)), {1: np.eye(4)}, str(Path(d) / "out.3mf"), object_level=True)
            self.assertFalse(r["bed"]["fits"])                # centred at 90/90, it reaches into the excluded corner

    def test_source_plate_metadata_is_carried_over_without_images(self):
        with tempfile.TemporaryDirectory() as d:
            src = _project(Path(d) / "p.3mf", {"printable_area": ["0x0", "256x0", "256x256", "0x256"]})
            write_assembled(BambuProject(str(src)), {1: np.eye(4)}, str(Path(d) / "out.3mf"), object_level=True)
            with zipfile.ZipFile(Path(d) / "out.3mf") as z:
                cfg = z.read("Metadata/model_settings.config").decode()
            plate = cfg.split("<plate>")[1]
            self.assertIn('key="filament_volume_maps" value="0 0"', plate)
            self.assertIn('key="filament_maps" value="1 1"', plate)
            self.assertNotIn("thumbnail_file", plate)
            for stale in ("prediction", "weight", "outside", "support_used"):            # a past slice's results
                self.assertNotIn(f'key="{stale}"', plate)
            self.assertEqual(plate.count('key="plater_id"'), 1)
            self.assertIn('key="plater_name" value="assembly preview"', plate)


if __name__ == "__main__":
    unittest.main()
