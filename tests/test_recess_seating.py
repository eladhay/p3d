"""Clear recesses and seating of loose parts (synthetic): pocket axis and depth, occupancy, exact distances,
surface sampling, and the end-to-end loose path (a domed peg stored sideways is turned and seated)."""

import unittest
from pathlib import Path

import numpy as np

from p3d.assembly.pipeline import assemble_project
from p3d.assembly.recess import clear_recesses
from p3d.mesh.distance import closest_on_triangles
from p3d.mesh.model import Mesh
from p3d.mesh.sdf import SDF, surface_points
from p3d.threemf.bambu_project import BambuProject
from tests.helpers import box, temp_dir, write_saved_assembly_3mf


def revolve(profile, n=64) -> Mesh:
    """Closed solid of revolution about +Z from an (r, z) profile that starts and ends on the axis (r = 0)."""
    verts, rings = [], []
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    for r, z in profile:
        if r == 0:
            rings.append([len(verts)])
            verts.append((0.0, 0.0, z))
        else:
            rings.append(list(range(len(verts), len(verts) + n)))
            verts.extend((r * np.cos(a), r * np.sin(a), z) for a in ang)
    faces = []
    for a, b in zip(rings[:-1], rings[1:]):
        for i in range(n):
            j = (i + 1) % n
            if len(a) == 1:
                faces.append((a[0], b[j], b[i]))
            elif len(b) == 1:
                faces.append((a[i], a[j], b[0]))
            else:
                faces += [(a[i], a[j], b[j]), (a[i], b[j], b[i])]
    m = Mesh(np.array(verts, float), np.array(faces, np.int64))
    if m.volume < 0:
        m = Mesh(m.vertices, m.faces[:, ::-1].copy())
    return m


def puck_with_hole(R=12.0, H=8.0, r=2.5, D=3.0) -> Mesh:
    """A disc with a flat-bottomed blind hole of radius ``r`` and depth ``D`` in its top face."""
    return revolve([(0, 0), (R, 0), (R, H), (r, H), (r, H - D), (0, H - D)])


def domed_peg(r=2.45, cyl=3.0) -> Mesh:
    """A cylinder with a flat back and a hemispherical dome (an eye): axis +Z, flat end at z = 0."""
    dome = [(r * np.cos(p), cyl + r * np.sin(p)) for p in np.linspace(0, np.pi / 2, 10)[:-1]]
    return revolve([(0, 0), (r, 0), *dome, (0, cyl + r)])


def rot(axis, deg):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    t = np.deg2rad(deg)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * k + (1 - np.cos(t)) * k @ k


def moved(mesh, R=np.eye(3), t=(0, 0, 0)) -> Mesh:
    return Mesh(mesh.vertices @ R.T + np.asarray(t, float), mesh.faces.copy())


class GeometryTests(unittest.TestCase):
    def test_skinny_triangles_are_covered_at_area_cost(self):
        tri = Mesh(np.array([[0, 0, 0], [50, 0, 0], [25, 0.05, 0]], float), np.array([[0, 1, 2]]))
        pts = surface_points(tri, 0.5)
        self.assertLess(len(pts), 400)                        # a square grid would need ~5000
        rng = np.random.default_rng(1)
        u, v = rng.random((2, 2000))
        f = u + v > 1
        u[f], v[f] = 1 - u[f], 1 - v[f]
        t = tri.vertices
        q = t[0] + (t[1] - t[0]) * u[:, None] + (t[2] - t[0]) * v[:, None]
        from scipy.spatial import cKDTree
        self.assertLessEqual(cKDTree(pts).query(q)[0].max(), 0.5)

    def test_point_triangle_distance_matches_brute_force(self):
        rng = np.random.default_rng(0)
        a, b, c = rng.normal(size=(3, 300, 3))
        p = rng.normal(size=(300, 3)) * 2
        d = np.linalg.norm(closest_on_triangles(p, a, b, c) - p, axis=1)
        brute = np.full(300, np.inf)
        for u in np.linspace(0, 1, 61):
            for v in np.linspace(0, 1 - u, max(2, int(61 * (1 - u)))):
                brute = np.minimum(brute, np.linalg.norm(a + (b - a) * u + (c - a) * v - p, axis=1))
        self.assertTrue(np.all(d <= brute + 1e-9))
        self.assertLess(float((brute - d).max()), 0.02)

    def test_thin_wall_keeps_its_sign(self):
        wall = box((20, 20, 0.3))                             # thinner than two voxels
        s = SDF(wall, voxel=0.25)
        self.assertLess(float(s(np.array([[10, 10, 0.15]]))[0]), 0)
        self.assertGreater(float(s(np.array([[10, 10, 0.8]]))[0]), 0)


class RecessTests(unittest.TestCase):
    R = rot([1, 0.3, 0], 25)
    T = np.array([5.0, -3.0, 2.0])

    def test_tilted_blind_hole_axis_and_depth(self):
        puck = moved(puck_with_hole(), self.R, self.T)
        none = lambda q: np.zeros(len(q), bool)  # noqa: E731
        recs = clear_recesses([puck], none, radius=3.0, voxel=0.25, min_volume=5.0, path_length=6.0)
        self.assertEqual(len(recs), 1)
        rec = recs[0]
        true_axis = self.R @ [0, 0, 1.0]
        self.assertLess(np.degrees(np.arccos(np.clip(rec.axis @ true_axis, -1, 1))), 1.0)
        self.assertEqual(rec.axis_basis, "pocket floor")
        self.assertAlmostEqual(rec.depth, 3.0, delta=0.4)

    def test_rays_dropped_once_blocked_give_the_same_escape_axis(self):
        from unittest import mock
        from p3d.assembly import recess
        puck = moved(puck_with_hole(), self.R, self.T)
        field = SDF(puck, voxel=0.25)
        g = np.random.default_rng(1).uniform([-2, -2, 5.2], [2, 2, 7.8], (600, 3))
        pts = (g[np.hypot(g[:, 0], g[:, 1]) < 2.2] @ self.R.T) + self.T
        hint = self.R @ [0, 0, 1.0]
        fast = recess.escape_axis(field, pts, hint, 6.0)
        with mock.patch.object(recess, "ESCAPE_STEPS", 10 ** 6):    # every step walked at once, as before
            full = recess.escape_axis(field, pts, hint, 6.0)
        np.testing.assert_array_equal(fast[0], full[0])
        self.assertEqual(fast[1], full[1])

    def test_occupied_hole_is_not_clear(self):
        puck = moved(puck_with_hole(), self.R, self.T)
        filler = moved(revolve([(0, 0), (2.4, 0), (2.4, 2.9), (0, 2.9)]), self.R, self.R @ [0, 0, 5.05] + self.T)
        field = SDF(filler, voxel=0.2)
        occupied = lambda q: field(q) < 0  # noqa: E731
        recs = clear_recesses([puck], occupied, radius=3.0, voxel=0.25, min_volume=5.0, path_length=6.0)
        self.assertEqual(recs, [])


class LooseSeatingTests(unittest.TestCase):
    def test_peg_stored_sideways_is_turned_and_seated(self):
        R = rot([1, 0.3, 0], 25)
        puck = moved(puck_with_hole(), R)
        peg = moved(domed_peg(), rot([0, 1, 0], 90))           # stored lying on its side
        peg = Mesh(peg.vertices - peg.bounds.mean(0), peg.faces)
        objs = [{"id": 1, "parts": [(puck, np.eye(4), "normal_part")], "offset": np.zeros(3),
                 "saved": np.eye(4)},
                {"id": 2, "parts": [(peg, np.eye(4), "normal_part")], "offset": np.zeros(3),
                 "saved": np.array([[1, 0, 0, 60], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], float)}]
        path = write_saved_assembly_3mf(temp_dir(self) / "loose.3mf", objs)
        r = assemble_project(str(path), str(path.parent / "out"), log=lambda *a: None, effort="fast")
        self.assertEqual(r["status"], "solved", r.get("failures"))
        g = next(g for g in r["groups"] if g["members"] == [2])
        seat = g["seat"]
        self.assertTrue(seat["seated"], seat)
        self.assertIn("bottoms out", seat["verdict"])
        self.assertTrue(seat["orientation_changed"])
        self.assertGreater(seat["protrusion_mm"], 1.5)        # the dome stands out by design: not a fault
        self.assertEqual(r["judgment_items"], [])
        # flat back first: the peg's axis points out of the hole, its flat end on the floor
        pose = np.array(r["poses"]["2"])
        proj = BambuProject(str(path))
        v = next(v for v in proj.volumes if v.object_id == 2)
        world = v.mesh.copy().apply_transform(pose @ v.component_matrix)
        axis = R @ [0, 0, 1.0]
        h = world.vertices @ axis
        floor = float((R @ [0, 0, 5.0]) @ axis)
        self.assertAlmostEqual(h.min(), floor, delta=0.3)
        self.assertAlmostEqual(h.max() - h.min(), 3.0 + 2.45, delta=0.1)


if __name__ == "__main__":
    unittest.main()


def diamond_prism(half_diag: float, height: float) -> Mesh:
    """Square cross-section turned 45 degrees (Bambu's dowel shape), axis +Z, z from 0 to height."""
    b = box((half_diag * np.sqrt(2), half_diag * np.sqrt(2), height))
    b = Mesh(b.vertices - [half_diag / np.sqrt(2), half_diag / np.sqrt(2), 0], b.faces)
    return moved(b, rot([0, 0, 1], 45))


class CutConnectorTests(unittest.TestCase):
    def test_misplaced_cut_piece_is_registered_and_dowels_seated(self):
        lower, upper = box((40, 30, 10)), box((40, 30, 10), origin=(0, 0, 10))
        parts_l, parts_u = [(lower, np.eye(4), "normal_part")], [(upper, np.eye(4), "normal_part")]
        for k, x in ((1, 10.0), (2, 30.0)):
            hole = diamond_prism(5.1, 3.1)
            parts_u.append((moved(hole, t=(x, 15, 10)), np.eye(4), "negative_part", f"Connector-{k}_A"))
            parts_l.append((moved(hole, rot([1, 0, 0], 180), (x, 15, 10)), np.eye(4), "negative_part",
                            f"Connector-{k}_B"))
        # the upper piece's own frame is off (as a Studio cut can leave it): 8 degrees and a shift
        err = rot([1, 0.2, 0], 8)
        pivot = np.array([20.0, 15, 10])
        parts_u = [(moved(m, err, pivot - err @ pivot + [0.5, -0.3, 0.4]), c, *rest) for m, c, *rest in parts_u]
        saved = np.eye(4)
        saved[:3, 3] = (5, 5, 5)
        dowel = diamond_prism(5.0, 5.0)
        dowel = Mesh(dowel.vertices - [0, 0, 2.5], dowel.faces)
        cut = {"cut_id": 7, "connectors": [1, 2]}             # volumes 1 and 2 of each piece are its connectors
        objs = [{"id": 1, "parts": parts_l, "offset": np.zeros(3), "saved": saved, "cut": cut},
                {"id": 2, "parts": parts_u, "offset": np.zeros(3), "saved": saved, "cut": cut},
                # parked at the lower piece's centre, like Studio's dowels at the origin
                {"id": 3, "parts": [(moved(dowel, t=(20, 15, 5)), np.eye(4), "normal_part")],
                 "offset": np.zeros(3), "saved": saved},
                {"id": 4, "parts": [(moved(dowel, t=(20, 8, 5)), np.eye(4), "normal_part")],
                 "offset": np.zeros(3), "saved": saved}]
        path = write_saved_assembly_3mf(temp_dir(self) / "cut.3mf", objs)
        r = assemble_project(str(path), str(path.parent / "out"), log=lambda *a: None, effort="fast")
        self.assertEqual(r["status"], "solved", r.get("failures"))
        self.assertEqual(sorted(r["decode"]["buried_members"]), [3, 4])
        reg = r["decode"]["cut_registration"][0]
        moved_pieces = [o for o, p in reg["pieces"].items() if p["moved"]]
        self.assertEqual(len(moved_pieces), 1)
        self.assertAlmostEqual(reg["pieces"][moved_pieces[0]]["rotation_deg"], 8.0, delta=0.3)
        # assembled: the two pieces meet on z = 10 again (in the lower piece's frame)
        poses = {int(k): np.array(v) for k, v in r["poses"].items()}
        proj = BambuProject(str(path))
        world = {v.object_id: v.mesh.copy().apply_transform(poses[v.object_id] @ v.component_matrix)
                 for v in proj.volumes if v.subtype == "normal_part"}
        rel = np.linalg.inv(poses[1])
        up = world[2].copy().apply_transform(rel)
        self.assertAlmostEqual(float(up.vertices[:, 2].min()), 10.0, delta=0.1)
        self.assertAlmostEqual(float(up.vertices[:, 2].max()), 20.0, delta=0.1)
        # each dowel spans the cut: centred on z = 10, inside one hole pair
        for o in (3, 4):
            d = world[o].copy().apply_transform(rel)
            self.assertAlmostEqual(float(d.vertices[:, 2].mean()), 10.0, delta=0.3)
            self.assertTrue(any(abs(float(d.vertices[:, 0].mean()) - x) < 0.3 for x in (10.0, 30.0)))


class ReviewFixTests(unittest.TestCase):
    """Assembly-side fixes from code review."""

    def test_surface_distance_finds_a_long_face_behind_many_small_ones(self):
        from p3d.mesh.distance import SurfaceDistance
        rng = np.random.default_rng(0)
        tiny = [c + rng.normal(size=(3, 3)) * 0.05 for c in rng.uniform(-5, 5, (2000, 3)) + [0, 0, 1.0]]
        long = np.array([[-100, 0, 0], [100, 0.1, 0], [0, -0.1, 0]], float)
        tris = np.vstack([np.array(tiny), long[None]])
        m = Mesh(tris.reshape(-1, 3), np.arange(len(tris) * 3).reshape(-1, 3))
        q = rng.uniform(-5, 5, (200, 3)) * [1, 1, 0.1]
        brute = np.full(len(q), np.inf)
        for t in tris:
            c = closest_on_triangles(q, *[np.repeat(t[i][None], len(q), 0) for i in range(3)])
            brute = np.minimum(brute, np.linalg.norm(c - q, axis=1))
        np.testing.assert_allclose(SurfaceDistance(m)(q), brute, atol=1e-9)

    def test_ball_search_in_batches_gives_the_same_exact_distances(self):
        from p3d.mesh.distance import SurfaceDistance
        m = revolve([(0, -10), (6, -9), (9, -5), (10, 0), (9, 5), (6, 9), (0, 10)], n=96)
        rng = np.random.default_rng(3)
        q = rng.normal(size=(300, 3)) * 3.0                  # deep inside: large balls, the batching case
        whole = SurfaceDistance(m)
        whole.BALL_PAIRS = 10 ** 12
        batched = SurfaceDistance(m)
        batched.BALL_PAIRS = 500                             # forces many batches (one point each when needed)
        np.testing.assert_array_equal(batched(q), whole(q))

    def test_a_body_of_many_pieces_gives_the_nearest_piece_distance(self):
        from p3d.mesh.distance import UnionDistance, surface_index
        g = np.random.default_rng(3)
        pieces = [revolve([(0, 0), (1.5, 0), (1.5, 2.0), (0, 2.0)], n=24) for _ in range(12)]
        pieces = [moved(m, rot(g.normal(size=3), g.uniform(0, 180)), g.uniform(-30, 30, 3)) for m in pieces]
        q = g.uniform(-35, 35, (3000, 3))
        body = UnionDistance(pieces)
        for exact in (True, False):
            want = np.min([surface_index(m)(q, exact) for m in pieces], axis=0)
            np.testing.assert_array_equal(body(q, exact), want)

    def test_one_point_over_the_pair_budget_is_searched_in_chunks(self):
        from p3d.mesh.distance import SurfaceDistance
        m = revolve([(0, -10), (6, -9), (9, -5), (10, 0), (9, 5), (6, 9), (0, 10)], n=96)
        q = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, -1.0]])                    # the centre: every sample in reach
        whole = SurfaceDistance(m)
        whole.BALL_PAIRS = 10 ** 12
        tiny = SurfaceDistance(m)
        tiny.BALL_PAIRS = 7                                                   # every point alone exceeds it
        np.testing.assert_allclose(tiny(q), whole(q), atol=1e-12)

    def test_open_mesh_distances_stay_unsigned(self):
        m = box((10, 10, 10))
        m = Mesh(m.vertices, m.faces[2:])                    # leaks
        s = SDF(m, voxel=0.5)
        self.assertFalse(s.closed)
        self.assertGreaterEqual(float(s.field.min()), 0.0)

    def test_mirrored_twins_do_not_share_a_cache_entry(self):
        from p3d.assembly.recess import _fingerprint
        a = puck_with_hole()
        a = moved(a, t=(3, 0, 0))
        b = Mesh(a.vertices * [-1, 1, 1], a.faces[:, ::-1].copy())
        b = moved(b, t=(0, 0, 0))
        self.assertNotEqual(_fingerprint(a), _fingerprint(b))

    def test_small_contact_is_found_from_either_side(self):
        from p3d.assembly.saved import _touching_clusters
        big = box((200, 200, 10))
        small = box((0.5, 0.5, 0.5), origin=(100, 100, 10.2))  # a tiny patch: the big part's samples miss it
        self.assertEqual(len(_touching_clusters([big, small])), 1)

    def test_loose_scale_keeps_per_axis_stretch(self):
        from p3d.assembly.saved import _stretch
        A = rot([0, 0, 1], 30) @ np.diag([2.0, 1.0, 1.0])
        np.testing.assert_allclose(np.linalg.svd(_stretch(A), compute_uv=False), [2, 1, 1], atol=1e-9)
        np.testing.assert_allclose(_stretch(A) @ [1, 0, 0], [2, 0, 0], atol=1e-9)

    def test_connector_names_without_a_cut_record_are_not_evidence(self):
        from p3d.assembly.cut_connectors import pair_frames
        piece = box((20, 20, 10))
        other = box((20, 20, 10), origin=(0, 0, 10))
        hole = box((4, 4, 3), origin=(8, 8, 7))
        cutters = [("vent_A", 1, 11, hole), ("vent_B", 2, 12, moved(hole, t=(0, 0, 3)))]
        self.assertEqual(pair_frames(cutters, {1: piece, 2: other}, {}), [])
        info = {1: {"cut_id": "5", "connector_parts": {11}}, 2: {"cut_id": "5", "connector_parts": {12}}}
        self.assertEqual(len(pair_frames(cutters, {1: piece, 2: other}, info)), 1)

    def test_connector_pairs_no_rigid_move_can_meet_are_left_for_judgment(self):
        from p3d.assembly.cut_connectors import register
        def f(oid, mouth, axis):
            return {"oid": oid, "name": "", "mouth": np.array(mouth, float), "axis": np.array(axis, float)}
        # piece 2's two holes are 10 mm apart, piece 1's 20 mm: no rigid move joins both pairs
        pairs = [(f(1, [0, 0, 0], [0, 0, 1]), f(2, [0, 0, 1], [0, 0, -1])),
                 (f(1, [20, 0, 0], [0, 0, 1]), f(2, [10, 0, 1], [0, 0, -1]))]
        T, rep = register(pairs, {1: 10.0, 2: 1.0})
        self.assertEqual(T, {})
        self.assertTrue(rep["pieces"][2]["unresolved"])

    def test_compound_hole_takes_its_halves(self):
        from p3d.assembly.rigid import seat_connectors
        a, b = box((10, 10, 3)), box((10, 10, 3), origin=(0, 0, 3))
        holes = [{"centre": m.bounds.mean(0), "extents": m.extents, "mesh": m, "rotation": np.eye(3), "ids": {k}}
                 for k, m in enumerate((a, b))]
        both = Mesh.concatenate([a, b])
        holes.append({"centre": both.bounds.mean(0), "extents": both.extents, "mesh": both, "rotation": None,
                      "compound": True, "ids": {0, 1}})
        parts = {"long": box((9.9, 9.9, 5.9)), "short": box((9.9, 9.9, 2.9))}
        out = seat_connectors(holes, parts)
        self.assertIn("long", out)
        self.assertNotIn("short", out)                        # its halves are already taken


class ProjectReaderTests(unittest.TestCase):
    def test_repeated_build_items_and_cut_record(self):
        import zipfile
        objs = [{"id": 1, "parts": [(box((10, 10, 10)), np.eye(4), "normal_part"),
                                    (box((2, 2, 2)), np.eye(4), "negative_part", "Connector-1_A")],
                 "offset": np.zeros(3), "saved": np.eye(4), "cut": {"cut_id": 9, "connectors": [1]}}]
        path = write_saved_assembly_3mf(temp_dir(self) / "rep.3mf", objs)
        src = Path(str(path) + ".src")
        path.rename(src)
        with zipfile.ZipFile(src) as zi, zipfile.ZipFile(path, "w") as zo:
            for n in zi.namelist():
                data = zi.read(n)
                if n == "3D/3dmodel.model":                    # print the object twice
                    t = data.decode()
                    item = t[t.index("<item "):t.index("/>", t.index("<item ")) + 2]
                    data = t.replace(item, item + item.replace(" 100 20\"", " 150 20\"")).encode()
                zo.writestr(n, data)
        p = BambuProject(str(path), include_modifiers=True)
        self.assertEqual(len(p.volumes), 2)                   # assembly still sees each object once
        self.assertEqual(len([v for v in p.printed_volumes() if v.is_model]), 2)
        self.assertEqual(p.cut_info[1]["cut_id"], "9")
        cutter = next(v for v in p.volumes if v.subtype == "negative_part")
        self.assertEqual(p.cut_info[1]["connector_parts"], {cutter.part_id})


class LateReviewFixTests(unittest.TestCase):
    """Fixes for the review of the review-fix PR."""

    def test_skinny_face_respects_the_sample_cap(self):
        from p3d.mesh.distance import SurfaceDistance
        big = box((10, 10, 10))
        sliver = Mesh(np.array([[0, 0, 20], [5000, 0, 20], [2500, 1e-4, 20]], float), np.array([[0, 1, 2]]))
        m = Mesh.concatenate([big, sliver])
        sd = SurfaceDistance(m, max_samples=20000)
        self.assertLessEqual(sd.tree.n, 40000)
        q = np.array([[2500.0, 0, 21.0]])
        self.assertAlmostEqual(float(sd(q)[0]), 1.0, delta=1e-6)

    def test_one_sliver_does_not_coarsen_a_mesh_of_more_faces_than_the_budget(self):
        from p3d.mesh.distance import SurfaceDistance
        rng = np.random.default_rng(1)
        tiny = [c + rng.normal(size=(3, 3)) * 0.05 for c in rng.uniform(-5, 5, (3000, 3)) * [1, 1, 0]]
        sliver = np.array([[-5, 0, 2], [5, 0.01, 2], [0, -0.01, 2]], float)
        tris = np.vstack([np.array(tiny), sliver[None]])
        m = Mesh(tris.reshape(-1, 3), np.arange(len(tris) * 3).reshape(-1, 3))
        sd = SurfaceDistance(m, max_samples=2000)          # more faces than the budget: each keeps its centroid
        self.assertLess(sd.c, 1.0)                           # the sliver gets samples; the spacing stays fine
        q = rng.uniform(-5, 5, (100, 3)) * [1, 1, 0.3]
        brute = np.full(len(q), np.inf)
        for t in tris:
            c = closest_on_triangles(q, *[np.repeat(t[i][None], len(q), 0) for i in range(3)])
            brute = np.minimum(brute, np.linalg.norm(c - q, axis=1))
        np.testing.assert_allclose(sd(q), brute, atol=1e-9)

    def test_hole_rotation_is_orthogonal_under_stretch(self):
        A = rot([0, 0, 1], 30) @ np.diag([2.0, 1.0, 1.0])
        U, _, Vt = np.linalg.svd(A)
        R = U @ Vt
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)

    def test_input_project_is_not_a_slice_output(self):
        import json
        from p3d.tools.bambu_studio import validate_slice_output
        d = temp_dir(self)
        (d / "result.json").write_text(json.dumps({"return_code": 0, "error_string": "Success."}))
        project = d / "job.gcode.3mf"
        project.write_bytes(b"not an output")
        self.assertFalse(validate_slice_output(str(d), exclude=[str(project)])["ok"])
        (d / "plate_1.gcode").write_text("G1 X0")
        self.assertTrue(validate_slice_output(str(d), exclude=[str(project)])["ok"])


class CavityWallTests(unittest.TestCase):
    def test_cavity_walls_are_the_material_around_it(self):
        from p3d.assembly.recess import _pocket_regions
        block = box((20, 20, 10))
        # two cutters meeting face to face form one 5 x 5 x 6 socket open at the top; the upper one sticks out
        low = box((5, 5, 3), origin=(7.5, 7.5, 4))
        up = box((5, 5, 4), origin=(7.5, 7.5, 7))
        regs = _pocket_regions(block, 3.0, 0.25, (low, up))
        reg = max(regs, key=lambda r: len(r["pts"]))
        c = np.array([10.0, 10.0, 7.0])                                  # on the seam, 2.5 mm from the side walls
        k = int(np.argmin(np.linalg.norm(reg["pts"] - c, axis=1)))
        self.assertLess(float(np.linalg.norm(reg["pts"][k] - c)), 0.5)
        self.assertGreater(float(reg["own"][k]), 2.0)                    # neither the seam nor a cap counts
        near_wall = reg["pts"][:, 0] < 8.0
        self.assertLess(float(reg["own"][near_wall].max()), 0.6)         # next to a real wall: small


class FineStageOrderTests(unittest.TestCase):
    """The fine stage after a recess seat: a later ordinary (or bridge) group still refines against the groups placed
    before it. The seat comparison once reused the name of the placement-order map, so the next group crashed."""

    def test_recess_seat_then_ordinary_and_bridge_groups(self):
        from types import SimpleNamespace
        from unittest import mock

        from p3d.assembly import grouped

        def body(name):
            return SimpleNamespace(name=name, rotation=np.eye(3), position=np.zeros(3), pose=lambda: np.eye(4))
        anchor, peg, plate, strut = (body(n) for n in ("anchor", "peg", "plate", "strut"))
        bodies = [strut, plate, peg, anchor]                    # list order is not placement order
        asm = SimpleNamespace(
            results={"anchor": {"anchor": True}, "peg": {"objective": 0.0, "tie_break": "recess"},
                     "plate": {"objective": 0.0}, "strut": {"objective": 0.0, "tie_break": "bridge",
                                                             "bridge": {"joins": []}}},
            recess_of={"peg": SimpleNamespace(axis=np.array([0.0, 0.0, 1.0]))})
        group = SimpleNamespace(members=[0], poses={0: np.eye(4)})
        seat = {"seated": True, "pocket_fill": 0.5, "verdict": "seated", "pocket_depth_mm": 3.0,
                "insertion_depth_mm": 3.0}
        refined = {}

        def refine(b, others, tol, exact):
            refined[b.name] = [o.name for o in others]
            return {}
        with mock.patch.object(grouped, "axis_tolerance", return_value=(0.2, "test")), \
                mock.patch.object(grouped, "seat_along_axis", return_value=dict(seat)), \
                mock.patch.object(grouped, "orient_into_recess",
                                  return_value=[{"rotation": np.eye(3), "position": np.zeros(3)}]), \
                mock.patch.object(grouped, "refine_fine", side_effect=refine), \
                mock.patch.object(grouped, "_bridge_gaps", return_value=[0.0]):
            grouped._fine_stage(asm, bodies, {b.name: group for b in bodies}, None, {}, None, log=lambda *a: None)
        self.assertEqual(asm.results["peg"]["seat"]["verdict"], "seated")
        self.assertFalse(asm.results["peg"]["seat"]["orientation_changed"])   # stored kept unless clearly better
        self.assertEqual(refined, {"plate": ["peg", "anchor"], "strut": ["plate", "peg", "anchor"]})
