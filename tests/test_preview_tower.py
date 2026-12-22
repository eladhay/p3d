"""The assembled preview is kept clear of the project's prime tower, so the slice has no tower path conflict.
The tower's footprint follows Bambu Studio's own pre-slice estimate."""
import json
import unittest
import zipfile
from pathlib import Path

import numpy as np

from p3d.threemf import assembled_writer as writer
from p3d.threemf.assembled_writer import write_assembled
from p3d.threemf.bambu_project import BambuProject
from tests.helpers import box, centred, temp_dir, write_saved_assembly_3mf

BED = {"printable_area": ["0x0", "256x0", "256x256", "0x256"], "printable_height": "256",
       "filament_colour": ["#FFF", "#000"], "filament_diameter": ["1.75", "1.75"], "nozzle_diameter": ["0.4"],
       "enable_prime_tower": "1", "prime_tower_width": "60", "layer_height": "0.2",
       "filament_prime_volume": ["30", "30"], "prime_tower_brim_width": "3", "brim_type": "no_brim",
       "prime_tower_rib_wall": "0"}


def _project(path: Path, settings: dict, size, extruders=(1, 2)) -> BambuProject:
    half = (size[0], size[1] / 2, size[2])
    parts = []
    for k in range(2):                                  # two halves side by side in y, one per filament
        component = np.eye(4)
        component[1, 3] = (k - 0.5) * size[1] / 2
        parts.append((centred(box(half)), component, "normal_part"))
    obj = {"id": 1, "parts": parts, "saved": np.eye(4), "offset": np.zeros(3)}
    tmp = write_saved_assembly_3mf(path.with_suffix(".tmp.3mf"), [obj])
    with zipfile.ZipFile(tmp) as zin, zipfile.ZipFile(path, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "Metadata/project_settings.config":
                data = json.dumps(settings, indent=4).encode()
            zout.writestr(info, data)
    proj = BambuProject(str(path))
    for v, e in zip(sorted(proj.volumes, key=lambda v: v.part_id), extruders):
        v.extruder = e
    return proj


def _item_xy(out: Path):
    with zipfile.ZipFile(out) as z:
        model = z.read("3D/3dmodel.model").decode()
    tf = model.split('<item ')[1].split('transform="')[1].split('"')[0].split()
    return float(tf[9]), float(tf[10])


def _settings(out: Path) -> dict:
    with zipfile.ZipFile(out) as z:
        return json.loads(z.read("Metadata/project_settings.config"))


def _apart(r, xy, half, gap):
    """The model's box (grown by ``gap``) and the tower's reported footprint box do not overlap."""
    t = r["prime_tower"]
    (lx, ly), (hx, hy) = t["footprint_offsets_mm"]
    ax, ay = t["anchor_mm"]
    x, y = xy
    return (x + half + gap <= ax + lx + 1e-6 or ax + hx + gap <= x - half + 1e-6
            or y + half + gap <= ay + ly + 1e-6 or ay + hy + gap <= y - half + 1e-6)


class _Writes:
    def _write(self, settings, size, extruders=(1, 2), **kw):
        d = str(temp_dir(self))
        proj = _project(Path(d) / "src.3mf", settings, size, extruders)
        out = Path(d) / "out.3mf"
        return write_assembled(proj, {1: np.eye(4)}, str(out), object_level=True, **kw), out


class PreviewTowerTests(_Writes, unittest.TestCase):

    def test_a_clear_tower_leaves_the_preview_centred_and_the_settings_alone(self):
        r, out = self._write({**BED, "wipe_tower_x": ["190"], "wipe_tower_y": ["180"]}, (60, 60, 40))
        self.assertEqual(_item_xy(out), (128.0, 128.0))
        self.assertEqual(r["prime_tower"]["anchor_mm"], [190.0, 180.0])
        self.assertEqual((r["prime_tower"]["moved"], r["prime_tower"]["clear"]), (False, True))
        self.assertEqual(_settings(out)["wipe_tower_x"], ["190"])

    def test_the_preview_moves_off_a_tower_it_would_cover(self):
        # a 160 mm model centred on the bed covers the saved tower; there is room beside it
        r, out = self._write({**BED, "wipe_tower_x": ["170", "40"], "wipe_tower_y": ["150", "200"]}, (160, 160, 40))
        tower = r["prime_tower"]
        self.assertEqual((tower["moved"], tower["clear"]), (False, True))
        self.assertEqual(tower["anchor_mm"], [170.0, 150.0])
        self.assertTrue(_apart(r, _item_xy(out), 80, 2.0))
        self.assertTrue(r["bed"]["fits"])
        self.assertEqual(r["bed"]["preview_centre"], list(_item_xy(out)))
        self.assertEqual(_settings(out)["wipe_tower_x"], ["170", "40"])

    def test_the_tower_moves_when_no_preview_position_clears_it(self):
        # the tower sits mid-bed: no position of a 170 mm model avoids it, so plate 1's anchor moves aside
        r, out = self._write({**BED, "wipe_tower_x": ["100", "40"], "wipe_tower_y": ["100", "200"]}, (170, 170, 40))
        tower = r["prime_tower"]
        self.assertEqual((tower["moved"], tower["clear"]), (True, True))
        s = _settings(out)
        self.assertEqual([float(s["wipe_tower_x"][0]), float(s["wipe_tower_y"][0])], tower["anchor_mm"])
        self.assertEqual((s["wipe_tower_x"][1], s["wipe_tower_y"][1]), ("40", "200"))    # other plates untouched
        self.assertTrue(_apart(r, _item_xy(out), 85, 2.0))
        (lx, ly), (hx, hy) = tower["footprint_offsets_mm"]
        ax, ay = tower["anchor_mm"]
        self.assertTrue(ax + lx >= 0 and ay + ly >= 0 and ax + hx <= 256 and ay + hy <= 256)   # brim on the bed
        self.assertTrue(r["bed"]["fits"])

    def test_only_the_tower_values_change_in_the_settings_file(self):
        r, out = self._write({**BED, "wipe_tower_x": ["100"], "wipe_tower_y": ["100"]}, (170, 170, 40))
        with zipfile.ZipFile(out) as z:
            text = z.read("Metadata/project_settings.config").decode()
        ax, ay = r["prime_tower"]["anchor_mm"]
        self.assertEqual(json.loads(text), {**BED, "wipe_tower_x": [f"{ax:g}"], "wipe_tower_y": [f"{ay:g}"]})

    def test_a_saved_tower_off_the_bed_is_moved(self):
        # anchored so its brim would cross the bed's edge: Studio would not print it there
        r, out = self._write({**BED, "wipe_tower_x": ["250"], "wipe_tower_y": ["10"]}, (60, 60, 40))
        self.assertEqual((r["prime_tower"]["moved"], r["prime_tower"]["clear"]), (True, True))

    def test_tower_presence_follows_the_slicer(self):
        base = {**BED, "wipe_tower_x": ["100"], "wipe_tower_y": ["100"]}
        r, _ = self._write({**base, "enable_prime_tower": "0"}, (170, 170, 40))
        self.assertIsNone(r["prime_tower"])
        r, out = self._write({**base, "filament_diameter": ["1.75"]}, (170, 170, 40), extruders=(1, 1))
        self.assertIsNone(r["prime_tower"])                 # one filament, no smooth timelapse: no tower
        self.assertEqual(_item_xy(out), (128.0, 128.0))
        r, _ = self._write({**base, "filament_diameter": ["1.75"], "timelapse_type": "1"}, (170, 170, 40),
                           extruders=(1, 1))
        self.assertTrue(r["prime_tower"]["clear"])          # a smooth timelapse prints one anyway
        r, _ = self._write(base, (170, 170, 40), extruders=(1, 1))
        self.assertTrue(r["prime_tower"]["clear"])          # a multi-filament project's tower, as Studio decides

    def test_nothing_fits_is_reported_and_the_preview_stays_centred(self):
        r, out = self._write({**BED, "wipe_tower_x": ["100"], "wipe_tower_y": ["100"]}, (250, 250, 40))
        self.assertEqual((r["prime_tower"]["moved"], r["prime_tower"]["clear"]), (False, False))
        self.assertEqual(_item_xy(out), (128.0, 128.0))

    def test_a_caller_centre_is_kept(self):
        r, out = self._write({**BED, "wipe_tower_x": ["100"], "wipe_tower_y": ["100"]}, (60, 60, 40),
                             bed_centre=(128.0, 128.0))
        self.assertEqual(_item_xy(out), (128.0, 128.0))
        self.assertIsNone(r["prime_tower"]["clear"])


    def test_separate_exclusion_rectangles_leave_the_gap_between_them(self):
        two = ["0x0", "20x0", "20x20", "0x20", "236x0", "256x0", "256x20", "236x20"]
        self.assertEqual(writer._excluded({"bed_exclude_area": two}), [[0, 0, 20, 20], [236, 0, 256, 20]])
        self.assertEqual(writer._excluded({"bed_exclude_area": two[:3]}), [[0, 0, 20, 20]])

    def test_a_moved_preview_keeps_out_of_the_wrapping_area(self):
        s = {**BED, "wipe_tower_x": ["170"], "wipe_tower_y": ["150"], "enable_wrapping_detection": "1",
             "wrapping_exclude_area": ["0x0", "60x0", "60x256", "0x256"]}
        r, out = self._write(s, (160, 160, 40))
        x, _ = _item_xy(out)
        self.assertGreaterEqual(x - 80, 60 - 1e-6)
        self.assertTrue(r["prime_tower"]["clear"])
        self.assertTrue(r["prime_tower"]["moved"])           # no room beside the saved tower once x < 60 is out

    def test_support_filaments_count_toward_the_tower(self):
        vols = [type("V", (), {"extruder": 1})()]
        self.assertEqual(writer._print_filaments({"enable_support": "1", "support_filament": "3",
                                                  "support_interface_filament": "0"}, vols), {1, 3})
        self.assertEqual(writer._print_filaments({"enable_support": "0", "support_filament": "3"}, vols), {1})

    def test_a_compacted_tower_is_not_reported_clear(self):
        r, _ = self._write({**BED, "wipe_tower_x": ["190"], "wipe_tower_y": ["180"],
                            "wipe_tower_no_sparse_layers": "1"}, (60, 60, 40))
        self.assertIsNone(r["prime_tower"]["clear"])
        self.assertIn("compacted", r["prime_tower"]["note"])

    def test_a_tower_beside_supports_is_not_reported_clear(self):
        r, _ = self._write({**BED, "wipe_tower_x": ["190"], "wipe_tower_y": ["180"], "enable_support": "1"},
                           (60, 60, 40))
        self.assertIsNone(r["prime_tower"]["clear"])        # support material is not in the model's footprint
        self.assertIn("supports on", r["prime_tower"]["note"])

    def test_part_extruder_zero_prints_with_the_first_filament(self):
        vols = [type("V", (), {"extruder": 0})(), type("V", (), {"extruder": 2})()]
        self.assertEqual(writer._print_filaments({"filament_colour": ["#0", "#1"]}, vols), {1, 2})


    def test_a_tower_in_the_wrapping_area_is_moved_out(self):
        s = {**BED, "wipe_tower_x": ["190"], "wipe_tower_y": ["180"], "enable_wrapping_detection": "1",
             "wrapping_exclude_area": ["180x170", "256x170", "256x256", "180x256"]}
        r, _ = self._write(s, (60, 60, 40))
        tower = r["prime_tower"]
        self.assertEqual((tower["moved"], tower["clear"]), (True, True))
        (lx, ly), (hx, hy) = tower["footprint_offsets_mm"]
        ax, ay = tower["anchor_mm"]
        self.assertTrue(ax + hx <= 180 + 1e-6 or ay + hy <= 170 + 1e-6)

    def test_a_placement_between_obstacles_off_the_lattice_is_found(self):
        # the only room for the model is a strip whose edges are not on the 2 mm lattice
        # (x 87.7..87.8: right of the excluded strip, left of the tower; the model's depth rules out y)
        s = {**BED, "wipe_tower_x": ["173.6"], "wipe_tower_y": ["20"], "bed_exclude_area":
             ["0x0", "7.7x0", "7.7x256", "0x256"]}
        r, out = self._write(s, (160, 236, 40))
        self.assertEqual((r["prime_tower"]["moved"], r["prime_tower"]["clear"]), (False, True))
        x, _ = _item_xy(out)
        self.assertGreaterEqual(x - 80, 7.7 - 1e-6)
        self.assertTrue(_apart(r, _item_xy(out), 80, 2.0))

    def test_painted_faces_count_every_project_filament(self):
        vols = [type("V", (), {"extruder": 1})()]
        s = {"filament_colour": ["#1", "#2", "#3"]}
        self.assertEqual(writer._print_filaments(s, vols, painted=True), {1, 2, 3})
        self.assertEqual(writer._print_filaments(s, vols), {1})


class TowerEstimateTests(_Writes, unittest.TestCase):
    def test_depth_floor_by_height_matches_the_slicer_table(self):
        for h, d in ((1, 5), (5, 5), (52.5, 12.5), (100, 20), (175, 30), (300, 50), (350, 60), (500, 60)):
            self.assertAlmostEqual(writer._depth_by_height(h), d)

    def test_rib_wall_towers_are_square_and_tall_prints_get_the_auto_brim(self):
        s = {**BED, "wipe_tower_x": ["10"], "wipe_tower_y": ["10"], "prime_tower_rib_wall": "1",
             "prime_tower_rib_width": "8", "prime_tower_extra_rib_length": "0", "prime_tower_infill_gap": "150%",
             "prime_tower_brim_width": "-1", "layer_height": "0.16", "filament_prime_volume": ["30"] * 5}
        t = writer._tower(s, {1, 2, 3, 4, 5}, 195.5)
        floor, grown = writer._depth_by_height(195.5), np.sqrt(30 * 4 / 0.16 * 1.5)
        side = max(floor, grown) + 8 / np.sqrt(2)
        np.testing.assert_allclose(t["size"], [side, side])
        self.assertEqual(t["brim"], 8.0)                    # 8 mm at 100 mm and above
        np.testing.assert_allclose(t["lo"], [-8.8, -8.8])   # brim plus two line widths
        self.assertAlmostEqual(writer._tower({**s, "prime_tower_brim_width": "-1"}, {1, 2}, 50.0)["brim"], 4.0)

    def test_missing_options_take_the_slicers_defaults(self):
        s = {k: v for k, v in BED.items() if k not in ("prime_tower_rib_wall", "prime_tower_brim_width")}
        t = writer._tower({**s, "wipe_tower_x": ["10"], "wipe_tower_y": ["10"]}, {1, 2}, 40.0)
        side = max(writer._depth_by_height(40.0), np.sqrt(30 / 0.2 * 1.5)) + 8 / np.sqrt(2)
        np.testing.assert_allclose(t["size"], [side, side])     # rib wall, 150 % gap, 8 mm ribs
        self.assertEqual(t["brim"], 3.0)

    def test_a_rotated_tower_is_boxed_around_its_turned_corners(self):
        s = {**BED, "wipe_tower_x": ["100"], "wipe_tower_y": ["100"], "prime_tower_brim_width": "0"}
        flat = writer._tower(s, {1, 2}, 40.0)
        turned = writer._tower({**s, "wipe_tower_rotation_angle": "45"}, {1, 2}, 40.0)
        w, d = flat["size"] + 1.6
        np.testing.assert_allclose(turned["hi"][1] - turned["lo"][1], (w + d) / np.sqrt(2), atol=1e-9)
        self.assertLess(turned["lo"][0], flat["lo"][0])     # its far corner swings back past the anchor

    def test_forced_supports_and_rafts_count_their_filaments(self):
        vols = [type("V", (), {"extruder": 1})()]
        for key in ("raft_layers", "enforce_support_layers"):     # supports on without enable_support
            self.assertEqual(writer._print_filaments({"enable_support": "0", key: "2", "support_filament": "3"},
                                                     vols), {1, 3}, key)
        self.assertEqual(writer._print_filaments({"raft_layers": "0", "enforce_support_layers": "0",
                                                  "support_filament": "3"}, vols), {1})

    def test_legacy_option_names_are_read(self):
        old = {k: v for k, v in BED.items()
               if k not in ("enable_prime_tower", "prime_tower_width", "filament_prime_volume", "prime_tower_brim_width")}
        old.update(enable_wipe_tower="1", wipe_tower_width="60", wiping_volume="30", wipe_tower_brim_width="3",
                   wipe_tower_x=["10"], wipe_tower_y=["10"])
        new = {**BED, "wipe_tower_x": ["10"], "wipe_tower_y": ["10"]}
        a, b = writer._tower(writer._current_names(old), {1, 2}, 40.0), writer._tower(new, {1, 2}, 40.0)
        np.testing.assert_allclose(a["size"], b["size"])
        self.assertEqual(a["brim"], b["brim"])
        self.assertIsNone(writer._tower(old, {1, 2}, 40.0))      # unread, the old name looks like no tower
        r, _ = self._write({**old, "wipe_tower_x": ["100"], "wipe_tower_y": ["100"]}, (60, 60, 40))
        self.assertIsNotNone(r["prime_tower"])
        self.assertEqual(writer._current_names({"prime_volume": "5", "filament_prime_volume": ["9"]})
                         ["filament_prime_volume"], ["9"])        # the current name wins

    def test_a_cut_corner_bed_keeps_both_inside_its_outline(self):
        cut = 70                                            # an octagon: each corner of the 256 mm square cut off
        octagon = [f"{x}x{y}" for x, y in ((cut, 0), (256 - cut, 0), (256, cut), (256, 256 - cut),
                                            (256 - cut, 256), (cut, 256), (0, 256 - cut), (0, cut))]
        # the saved tower sits in a cut-off corner: inside the bed's box, outside its outline
        settings = {**BED, "printable_area": octagon, "wipe_tower_x": ["10"], "wipe_tower_y": ["10"]}
        r, out = self._write(settings, (100, 100, 40))
        tower = r["prime_tower"]
        self.assertTrue(tower["moved"])
        outline = writer._bed(settings)["outline"]
        (lx, ly), (hx, hy) = tower["footprint_offsets_mm"]
        ax, ay = tower["anchor_mm"]
        self.assertTrue(writer._inside_outline(outline, np.array([ax + lx, ay + ly]), np.array([ax + hx, ay + hy]))[0])
        self.assertTrue(_apart(r, _item_xy(out), 50, 2.0))
        self.assertTrue(r["bed"]["fits"])
        bed = writer._bed(settings)
        self.assertFalse(writer._fits(bed, np.array([30.0, 30.0]), np.array([40.0, 40.0, 10.0])))  # a cut corner
        self.assertTrue(writer._fits(bed, np.array([128.0, 128.0]), np.array([40.0, 40.0, 10.0])))
        self.assertIsNone(writer._bed(BED)["outline"])      # a rectangle has no outline beyond its box

    def test_the_tower_search_stays_quick_on_a_large_bed(self):
        import time
        settings = {**BED, "printable_area": ["0x0", "400x0", "400x400", "0x400"],
                    "wipe_tower_x": ["170"], "wipe_tower_y": ["170"]}
        bed = writer._bed(settings)
        tower = writer._tower(settings, {1, 2}, 40.0)
        t0 = time.perf_counter()
        for size in (300.0, 330.0):                         # moved tower; nothing fits
            writer._clear_of_tower(bed, tower, np.array([size, size, 40.0]), np.array([200.0, 200.0]), settings)
        self.assertLess(time.perf_counter() - t0, 20.0)

    def test_written_positions_are_the_ones_checked(self):
        # a turned tower has irrational offsets: the anchor written (to the micrometre) still keeps it on the bed
        settings = {**BED, "wipe_tower_x": ["100"], "wipe_tower_y": ["100"], "wipe_tower_rotation_angle": "30"}
        r, out = self._write(settings, (170, 170, 40))
        tower = r["prime_tower"]
        self.assertTrue(tower["moved"])
        s = _settings(out)
        ax, ay = float(s["wipe_tower_x"][0]), float(s["wipe_tower_y"][0])
        t = writer._tower(settings, {1, 2}, 40.0)
        self.assertTrue(np.all(np.array([ax, ay]) + t["lo"] >= 0) and np.all(np.array([ax, ay]) + t["hi"] <= 256))
        x, y = _item_xy(out)
        self.assertTrue(x - 85 >= 0 and x + 85 <= 256 and y - 85 >= 0 and y + 85 <= 256)

    def test_a_notch_between_two_corners_is_not_inside(self):
        # a 256 mm square with a narrow notch cut in from the bottom edge to y = 100
        outline = [[0, 0], [126, 0], [128, 100], [130, 0], [256, 0], [256, 256], [0, 256]]
        box = (np.array([100.0, 50.0]), np.array([160.0, 120.0]))   # all four corners on the bed, notch across it
        self.assertFalse(writer._inside_outline(outline, *box)[0])
        self.assertTrue(writer._inside_outline(outline, np.array([10.0, 10.0]), np.array([60.0, 60.0]))[0])
        self.assertTrue(writer._inside_outline(outline, np.array([100.0, 110.0]), np.array([160.0, 200.0]))[0])

    def test_more_legacy_names_are_read(self):
        s = writer._current_names({"timelapse_no_toolhead": "1", "support_material_extruder": "3",
                                   "support_material_interface_extruder": "4", "support_material_enforce_layers": "2"})
        self.assertEqual((s["timelapse_type"], s["support_filament"], s["support_interface_filament"],
                          s["enforce_support_layers"]), ("1", "3", "4", "2"))
        vols = [type("V", (), {"extruder": 1})()]
        self.assertEqual(writer._print_filaments(s, vols), {1, 3, 4})

    def test_the_search_is_bounded_when_nothing_fits(self):
        import time
        settings = {**BED, "printable_area": ["0x0", "1000x0", "1000x1000", "0x1000"],
                    "wipe_tower_x": ["480"], "wipe_tower_y": ["480"]}
        bed = writer._bed(settings)
        tower = writer._tower(settings, {1, 2}, 40.0)
        t0 = time.perf_counter()
        self.assertIsNone(writer._clear_of_tower(bed, tower, np.array([990.0, 990.0, 40.0]), np.array([500.0, 500.0]),
                                                 settings))
        # a large model on a large bed: the tower moves far, past where the nearest anchors run out the bound
        centre, anchor, moved = writer._clear_of_tower(bed, tower, np.array([900.0, 900.0, 40.0]),
                                                       np.array([500.0, 500.0]), settings)
        self.assertTrue(moved)
        lo, hi = centre - 452, centre + 452
        self.assertFalse(np.all((anchor + tower["lo"] < hi) & (lo < anchor + tower["hi"])))
        self.assertLess(time.perf_counter() - t0, 30.0)

    def test_rafts_widen_the_model_and_prime_volume_defaults_to_45(self):
        self.assertEqual(writer._model_margin({"brim_type": "no_brim", "raft_layers": "2"}), 1.5 + 3.0)
        self.assertEqual(writer._model_margin({"brim_type": "outer_only", "brim_width": "4", "raft_layers": "1",
                                               "raft_expansion": "2", "raft_first_layer_expansion": "1"}), 7.0)
        self.assertEqual(writer._model_margin({"brim_type": "no_brim", "raft_layers": "0"}), 0.0)
        s = {k: v for k, v in BED.items() if k != "filament_prime_volume"}
        t = writer._tower({**s, "wipe_tower_x": ["10"], "wipe_tower_y": ["10"]}, {1, 2}, 40.0)
        self.assertAlmostEqual(t["size"][1], max(writer._depth_by_height(40.0), 45 / (0.2 * 60) * 1.5))

    def test_a_many_pointed_outline_is_tested_in_batches(self):
        import tracemalloc
        turn = np.linspace(0, 2 * np.pi, 5000, endpoint=False)    # a round bed of 5000 points
        outline = np.stack([128 + 128 * np.cos(turn), 128 + 128 * np.sin(turn)], 1)
        lo = np.stack(np.meshgrid(np.arange(0, 200, 2.0), np.arange(0, 200, 2.0)), -1).reshape(-1, 2)
        tracemalloc.start()
        ok = writer._inside_outline(outline, lo, lo + 40)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        self.assertLess(peak, 200 * 2 ** 20)
        self.assertTrue(ok[np.argmin(np.linalg.norm(lo + 20 - 128, axis=1))])     # the centred box
        self.assertFalse(ok[0])                                                   # the corner box

    def test_thousands_of_regions_are_boxed_as_one(self):
        import time
        spots = [f"{x}x{y}" for i in range(5000) for x, y in
                 ((40 + i * 0.01, 40), (40.005 + i * 0.01, 40), (40.005 + i * 0.01, 40.005), (40 + i * 0.01, 40.005))]
        settings = {**BED, "bed_exclude_area": spots, "wipe_tower_x": ["100"], "wipe_tower_y": ["100"]}
        bed = writer._bed(settings)
        tower = writer._tower(settings, {1, 2}, 40.0)
        t0 = time.perf_counter()
        centre, anchor, moved = writer._clear_of_tower(bed, tower, np.array([100.0, 100.0, 40.0]),
                                                       np.array([128.0, 128.0]), settings)
        self.assertLess(time.perf_counter() - t0, 30.0)
        lo, hi = centre - 50, centre + 50                   # clear of the box around the strip of spots
        self.assertFalse(lo[0] < 90.0 and hi[0] > 40.0 and lo[1] < 40.005 and hi[1] > 40.0)

    def test_tool_changes_and_feature_filaments_count(self):
        d = temp_dir(self)
        path = d / "p.3mf"
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("Metadata/custom_gcode_per_layer.xml",
                       '<custom_gcodes_per_layer><plate><plate_info id="1"/>'
                       '<layer top_z="5" type="2" extruder="3" color="#F00" extra="" gcode="tool_change"/>'
                       '<layer top_z="6" type="0" extruder="4" color="#0F0" extra="" gcode="M600"/></plate>'
                       '<plate><plate_info id="2"/><layer top_z="5" type="2" extruder="5"/></plate>'
                       '</custom_gcodes_per_layer>')
            z.writestr("Metadata/model_settings.config",          # rewritten by the writer: overrides not kept
                       '<config><object id="1"><metadata key="wall_filament" value="6"/></object></config>')
        self.assertEqual(writer._retained_filaments(str(path)), {3})     # plate 1's tool change only
        vols = [type("V", (), {"extruder": 1})()]
        s = {"filament_colour": ["#0"] * 8, "sparse_infill_filament": "2"}
        self.assertEqual(writer._print_filaments(s, vols, retained={3, 9}), {1, 2, 3})   # 9: past the project's
        self.assertEqual(writer._current_names({"infill_extruder": "2"})["sparse_infill_filament"], "2")

    def test_a_wrapping_polygon_is_kept_whole(self):
        octagon = ["10x0", "20x0", "30x10", "30x20", "20x30", "10x30", "0x20", "0x10"]
        box = writer._wrapping_box({"enable_wrapping_detection": "1", "wrapping_exclude_area": octagon})
        self.assertEqual(box, [[0.0, 0.0, 30.0, 30.0]])      # not two four-point boxes that miss its corners
        self.assertEqual(writer._wrapping_box({"enable_wrapping_detection": "0", "wrapping_exclude_area": octagon}), [])

    def test_stale_support_slots_print_with_the_first_and_compaction_follows_the_slicer(self):
        vols = [type("V", (), {"extruder": 2})()]
        s = {"filament_colour": ["#0", "#1"], "enable_support": "1", "support_filament": "3"}
        self.assertEqual(writer._print_filaments(s, vols), {1, 2})
        self.assertTrue(writer._compacted({"wipe_tower_no_sparse_layers": "1"}))
        self.assertFalse(writer._compacted({"wipe_tower_no_sparse_layers": "1", "timelapse_type": "1"}))
        self.assertFalse(writer._compacted({"wipe_tower_no_sparse_layers": "1", "enable_wrapping_detection": "1"}))
        self.assertFalse(writer._compacted({"wipe_tower_no_sparse_layers": "1", "print_sequence": "by object"}))
        self.assertTrue(writer._compacted({"wipe_tower_no_sparse_layers": "1", "print_sequence": "by layer"}))

    def test_repeated_points_are_dropped_and_huge_outlines_refused(self):
        oct_ = [(70, 0), (186, 0), (256, 70), (256, 186), (186, 256), (70, 256), (0, 186), (0, 70)]
        padded = [f"{x}x{y}" for x, y in oct_ for _ in range(1000)]          # each corner repeated
        bed = writer._bed({**BED, "printable_area": padded})
        self.assertEqual(len(bed["outline"]), 8)
        turn = np.linspace(0, 2 * np.pi, 5000, endpoint=False)
        ring = [f"{128 + 128 * np.cos(t)}x{128 + 128 * np.sin(t)}" for t in turn]
        self.assertIsNone(writer._bed({**BED, "printable_area": ring}))     # past OUTLINE_MAX_POINTS: no claims

    def test_huge_beds_and_tool_change_lists_stay_bounded(self):
        import time
        settings = {**BED, "printable_area": ["0x0", "10000x0", "10000x10000", "0x10000"],
                    "wipe_tower_x": ["10"], "wipe_tower_y": ["10"]}
        bed = writer._bed(settings)
        tower = writer._tower(settings, {1, 2}, 40.0)
        t0 = time.perf_counter()
        writer._clear_of_tower(bed, tower, np.array([10.0, 10.0, 40.0]), np.array([5000.0, 5000.0]), settings)
        wide = {**tower, "lo": np.array([0.0, 0.0]), "hi": np.array([10001.0, 50.0])}    # wider than the bed
        self.assertIsNone(writer._clear_of_tower(bed, wide, np.array([10.0, 10.0, 40.0]),
                                                 np.array([5000.0, 5000.0]), settings))
        self.assertLess(time.perf_counter() - t0, 30.0)
        path = temp_dir(self) / "p.3mf"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("Metadata/custom_gcode_per_layer.xml", '<custom_gcodes_per_layer><plate><plate_info id="1"/>'
                       + '<layer top_z="5" type="2" extruder="3"/>' * 200_000 + '</plate></custom_gcodes_per_layer>')
        self.assertIsNone(writer._retained_filaments(str(path)))     # past CUSTOM_GCODE_MAX_BYTES: not read
        vols = [type("V", (), {"extruder": 1})()]
        self.assertEqual(writer._print_filaments({"filament_colour": ["#0", "#1", "#2"]}, vols, retained=None),
                         {1, 2, 3})                         # so any project filament may print

    def test_obstacle_edges_count_toward_the_lattice_cap(self):
        rng = np.random.default_rng(0)
        x0, y0 = rng.uniform(100, 9800, 32) + 0.3217, rng.uniform(100, 9800, 32) + 0.5791    # off the lattice
        excluded = [f"{a}x{b}" for x, y in zip(x0, y0) for a, b in ((x, y), (x + 7, y), (x + 7, y + 7), (x, y + 7))]
        settings = {**BED, "printable_area": ["0x0", "10000x0", "10000x10000", "0x10000"],
                    "bed_exclude_area": excluded, "wipe_tower_x": ["10"], "wipe_tower_y": ["10"]}
        bed = writer._bed(settings)
        self.assertEqual(len(bed["excluded"]), writer.TOWER_MAX_REGIONS)
        tower = writer._tower(settings, {1, 2}, 40.0)
        sizes, inside = [], writer._inside_outline

        def counted(outline, lo_, hi_):
            sizes.append(len(lo_))
            return inside(outline, lo_, hi_)
        writer._inside_outline = counted
        try:
            writer._clear_of_tower(bed, tower, np.array([10.0, 10.0, 40.0]), np.array([5000.0, 5000.0]), settings)
        finally:
            writer._inside_outline = inside
        self.assertTrue(sizes)
        self.assertLessEqual(max(sizes), writer.TOWER_MAX_CELLS)

    def test_plate_one_print_sequence_decides_compaction(self):
        d = temp_dir(self)
        _project(d / "a.3mf", {**BED, "wipe_tower_x": ["190"], "wipe_tower_y": ["180"],
                               "wipe_tower_no_sparse_layers": "1"}, (60, 60, 40))
        with zipfile.ZipFile(d / "a.3mf") as zin, zipfile.ZipFile(d / "src.3mf", "w") as zout:
            for info in zin.infolist():
                data = zin.read(info.filename)
                if info.filename == "Metadata/model_settings.config":
                    data = data.replace(b'<metadata key="plater_id" value="1"/>',
                                        b'<metadata key="plater_id" value="1"/>'
                                        b'<metadata key="print_sequence" value="by object"/>')
                zout.writestr(info, data)
        proj = BambuProject(str(d / "src.3mf"))
        r = write_assembled(proj, {1: np.eye(4)}, str(d / "out.3mf"), object_level=True)
        self.assertTrue(r["prime_tower"]["clear"])          # by object on plate 1: Studio does not compact


if __name__ == "__main__":
    unittest.main()
