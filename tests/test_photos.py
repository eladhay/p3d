"""The designer's photos as a judge (p3d.assembly.photos): synthetic photos drawn from a known arrangement."""

from __future__ import annotations

import io
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from p3d.assembly import photos
from p3d.assembly.params import DEFAULT, using
from tests.helpers import box

BLUE, RED = np.array([0.15, 0.25, 0.8]), np.array([0.85, 0.15, 0.1])


def _move(x, y, z):
    T = np.eye(4)
    T[:3, 3] = (x, y, z)
    return T


def _model(head_at):
    """A blue body (20 x 20 x 40 mm) and a red head (12 mm cube) at ``head_at`` (its lower corner)."""
    return ({"body": box((20, 20, 40)), "head": box((12, 12, 12), head_at)}, {"body": BLUE, "head": RED})


def _photo(meshes, colours, cam=(30.0, 15.0, 0.0, np.log(1.6), 64.0, 100.0, 0), size=128):
    """A photo of the parts: their filament colours, a little darker and noisier as a print looks, on a light
    background that shades from one side to the other."""
    palette = list(colours.values())
    X, L, _ = photos.coloured_samples(meshes, colours, palette, n=20000)
    spacing = float(np.sqrt(sum(m.area for m in meshes.values()) / len(X)))
    lab = photos.render(X, L, np.array(cam), (size, size), spacing)
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[0:size, 0:size]
    img = np.dstack([0.92 - 0.1 * xx / size] * 3)
    for i, c in enumerate(palette, 1):
        img[lab == i] = 0.85 * c
    return np.clip(img + rng.normal(0, 0.01, img.shape), 0, 1)


class PhotoJudgeTests(unittest.TestCase):
    def test_the_arrangement_in_the_photo_scores_as_a_usable_view(self):
        meshes, colours = _model((4, 4, 40))
        out = photos.judge("unused.3mf", meshes, colours, pictures=[("front.jpg", _photo(meshes, colours))])
        self.assertEqual(out["usable"], 1)
        self.assertGreater(out["score"], 0.6)

    def test_an_alternative_matching_the_photo_beats_the_chosen_arrangement(self):
        right, colours = _model((4, 4, 40))
        wrong, _ = _model((20, 4, 14))               # the head on the body's side (no turn of the whole matches)
        img = _photo(right, colours)
        out = photos.judge("unused.3mf", wrong, colours, pictures=[("front.jpg", img)],
                           alternatives=[{"head": _move(-16, 0, 26)}])
        alt = out["alternatives"][0]
        self.assertEqual(len(alt["per_photo"]), out["usable"])
        if out["usable"]:                             # the wrong arrangement may not even fit as a view
            self.assertGreater(alt["per_photo"][0], alt["chosen_per_photo"][0])
        # and the other way round: the chosen arrangement is the photo's, the alternative is not
        out = photos.judge("unused.3mf", right, colours, pictures=[("front.jpg", img)],
                           alternatives=[{"head": _move(16, 0, -26)}])
        alt = out["alternatives"][0]
        self.assertEqual(out["usable"], 1)
        self.assertLess(alt["per_photo"][0], alt["chosen_per_photo"][0])

    def test_a_photo_the_chosen_tree_does_not_fit_still_counts_when_the_alternative_does(self):
        # a wrong chosen tree must not discard the very photos that contradict it
        right, colours = _model((4, 4, 40))
        wrong, _ = _model((20, 4, 14))
        img = _photo(right, colours)
        with using(DEFAULT.with_changes(photos={"photo_min_score": 0.85})):   # between the two arrangements' fits here
            out = photos.judge("unused.3mf", wrong, colours, pictures=[("front.jpg", img)],
                               alternatives=[{"head": _move(-16, 0, 26)}])
        self.assertEqual(out["usable"], 0)
        alt = out["alternatives"][0]
        self.assertEqual((alt["usable"], alt["photos"]), (1, ["front.jpg"]))
        # the chosen tree's paired aggregate: over the same views, after the same refine
        self.assertAlmostEqual(alt["chosen_score"], np.mean(alt["chosen_per_photo"]), places=2)
        self.assertGreater(alt["per_photo"][0], alt["chosen_per_photo"][0])

    def test_a_photo_whose_background_is_not_told_apart_says_nothing(self):
        meshes, colours = _model((4, 4, 40))
        busy = np.random.default_rng(0).random((128, 128, 3))
        out = photos.judge("unused.3mf", meshes, colours, pictures=[("desk.jpg", busy)])
        self.assertEqual(out["usable"], 0)
        self.assertIsNone(out["score"])
        self.assertFalse(out["photos"][0]["usable"])

    def test_a_model_standing_y_up_is_still_fitted(self):
        meshes, colours = _model((4, 4, 40))
        Y_UP = np.array([[1.0, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]])   # its +Z stored as +Y
        img = _photo(meshes, colours)
        lying = {k: m.copy().apply_transform(Y_UP) for k, m in meshes.items()}
        out = photos.judge("unused.3mf", lying, colours, pictures=[("front.jpg", img)])
        self.assertEqual(out["usable"], 1)
        self.assertGreater(out["score"], 0.6)

    def test_only_the_model_pictures_of_a_project_are_read(self):
        from PIL import Image
        meshes, colours = _model((4, 4, 40))
        buf, big = io.BytesIO(), io.BytesIO()
        Image.fromarray((_photo(meshes, colours) * 255).astype(np.uint8)).save(buf, "PNG")
        Image.new("RGB", (2400, 1800), (200, 200, 200)).save(big, "JPEG")      # a phone-sized photo
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "p.3mf"
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("Auxiliaries/Model Pictures/front.png", buf.getvalue())
                z.writestr("Auxiliaries/Model Pictures/notes.txt", b"not an image")
                z.writestr("Auxiliaries/Model Pictures/phone.jpg", big.getvalue())
                z.writestr("Metadata/plate_1.png", buf.getvalue())
            pics = photos.model_pictures(str(path))
        self.assertEqual([n for n, _ in pics], ["front.png", "phone.jpg"])
        self.assertEqual(pics[0][1].shape, (128, 128, 3))
        self.assertEqual(pics[1][1].shape, (240, 320, 3))   # read at most PHOTO_SIZE on its longer side

    def test_the_graph_stage_says_when_the_photos_favour_an_alternative(self):
        from types import SimpleNamespace

        from PIL import Image

        from p3d.assembly.pipeline import _photo_judge
        right, colours = _model((4, 4, 40))
        hexes = {"body": "#2640CC", "head": "#D9261A"}
        vols = [SimpleNamespace(is_model=True, object_id=o, part_id=1, mesh=m, component_matrix=np.eye(4),
                                extruder=e) for e, (o, m) in enumerate(_model((20, 4, 14))[0].items(), 1)]
        project = SimpleNamespace(volumes=vols, filament=lambda e: {"colour": hexes[["body", "head"][e - 1]]})
        poses = {"body": np.eye(4), "head": np.eye(4)}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "p.3mf"
            with zipfile.ZipFile(path, "w") as z:
                for turn in (30.0, 120.0):
                    buf = io.BytesIO()
                    img = _photo(right, colours, cam=(turn, 15.0, 0.0, np.log(1.6), 64.0, 100.0, 0))
                    Image.fromarray((img * 255).astype(np.uint8)).save(buf, "PNG")
                    z.writestr(f"Auxiliaries/Model Pictures/{turn:.0f}.png", buf.getvalue())
            report = {"close_alternatives": [{"parts": ["head"], "moved_mm": [30.0], "score": 4.1,
                                              "chosen_score": 4.3}]}
            said = _photo_judge(report, project, str(path), poses, [{"head": _move(-16, 0, 26)}], lambda m: None)
        self.assertEqual(report["photos"]["usable"], 2)
        self.assertIn("the designer's photos favour placing ['head'] elsewhere", said)
        self.assertEqual(len(report["close_alternatives"][0]["photos"]["per_photo"]), 2)

    def test_a_negative_volume_takes_its_samples_away(self):
        meshes, colours = _model((4, 4, 40))
        hole = box((10, 30, 10), (5, -5, 15))         # through the body, front to back
        palette = list(colours.values())
        X, _, P = photos.coloured_samples(meshes, colours, palette, cutters={"body": [hole]})
        body = X[P == 0]
        opening = ((body[:, 1] < 0.5) | (body[:, 1] > 19.5)) & (body[:, 0] > 5.5) & (body[:, 0] < 14.5) \
            & (body[:, 2] > 15.5) & (body[:, 2] < 24.5)
        self.assertFalse(opening.any())                  # no material drawn across the hole's openings
        wall = (np.abs(body[:, 0] - 5) < 0.01) & (body[:, 1] > 0.5) & (body[:, 1] < 19.5) \
            & (body[:, 2] > 15) & (body[:, 2] < 25)
        self.assertTrue(wall.any())                      # the hole's wall inside the body is printed surface

    def test_cutter_walls_stay_within_the_sample_budget(self):
        meshes, colours = _model((4, 4, 40))
        holes = [box((4, 30, 4), (3 + 5 * i, -5, 5 + 6 * j)) for i in range(3) for j in range(5)]
        X, _, P = photos.coloured_samples(meshes, colours, list(colours.values()), n=6000, cutters={"body": holes})
        X0, _, P0 = photos.coloured_samples(meshes, colours, list(colours.values()), n=6000)
        self.assertLessEqual((P == 0).sum(), (P0 == 0).sum())

    def test_a_camera_that_crops_the_model_scores_what_it_kept(self):
        meshes, colours = _model((4, 4, 40))
        palette = list(colours.values())
        X, L, _ = photos.coloured_samples(meshes, colours, palette)
        cam = np.array([30.0, 15.0, 0.0, np.log(1.6), 64.0, 100.0, 0])
        lab = photos.render(X, L, cam, (128, 128), 0.5)
        self.assertAlmostEqual(photos.look(X, L, cam, lab, spacing=0.5), photos.score(lab, lab), places=2)
        far = X.copy()
        far[:len(X) // 2] += (500.0, 0.0, 0.0)          # half the model drawn far out of the frame
        self.assertLess(photos.look(far, L, cam, lab, spacing=0.5),
                        0.6 * photos.score(photos.render(far, L, cam, (128, 128), 0.5), lab) + 1e-9)

    def test_a_project_with_painted_faces_is_told(self):
        with tempfile.TemporaryDirectory() as d:
            plain, paint = Path(d) / "a.3mf", Path(d) / "b.3mf"
            with zipfile.ZipFile(plain, "w") as z:
                z.writestr("3D/Objects/o.model", b'<triangle v1="0" v2="1" v3="2"/>')
            with zipfile.ZipFile(paint, "w") as z:
                z.writestr("3D/Objects/o.model", b'<triangle v1="0" v2="1" v3="2" paint_color="4"/>')
            self.assertFalse(photos.painted(str(plain)))
            self.assertTrue(photos.painted(str(paint)))


if __name__ == "__main__":
    unittest.main()
