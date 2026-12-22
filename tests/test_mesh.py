import io as _io
import contextlib
import json
import unittest
from pathlib import Path

import numpy as np

from p3d.mesh import io as mio
from p3d.mesh.compare import compare_meshes
from p3d.mesh.mating import main as mating_main
from p3d.mesh.model import DisjointSets, Mesh
from p3d.mesh.report import build_report, main as report_main
from tests.helpers import box, temp_dir, write_bambu_like_3mf, write_box_stl


class MeshTests(unittest.TestCase):
    def setUp(self):
        self.tmp = temp_dir(self)

    def test_cube_metrics(self):
        r = build_report(write_box_stl(self.tmp / "b.stl", (10, 20, 30)))["combined"]
        self.assertEqual(r["extents"], [10.0, 20.0, 30.0])
        self.assertAlmostEqual(r["volume"], 6000.0)
        self.assertTrue(r["is_watertight"] and r["is_winding_consistent"] and r["is_volume"])
        self.assertEqual(r["euler_number"], 2)
        self.assertEqual(r["body_count"], 1)

    def test_open_mesh_detected_and_exit_code(self):
        m = box()
        m.faces = m.faces[:-1]  # drop one triangle
        path = self.tmp / "open.stl"
        mio.write_stl(m, path)
        r = build_report(path)["combined"]
        self.assertFalse(r["is_watertight"])
        self.assertEqual(r["boundary_edge_count"], 3)
        with contextlib.redirect_stdout(_io.StringIO()), contextlib.redirect_stderr(_io.StringIO()):
            self.assertEqual(report_main([str(path), "--require-watertight"]), 2)

    def test_inverted_volume_is_not_a_volume(self):
        m = box()
        m.faces = m.faces[:, ::-1]
        path = self.tmp / "inv.stl"
        mio.write_stl(m, path)
        r = build_report(path)["combined"]
        self.assertTrue(r["is_watertight"])
        self.assertLess(r["volume"], 0)
        self.assertFalse(r["is_volume"])

    def test_duplicate_and_degenerate_faces_counted_after_merge(self):
        m = box()
        m.faces = np.vstack([m.faces, m.faces[:1], [[0, 0, 1]]])
        r = build_report_from_mesh(self.tmp, m)
        self.assertEqual(r["duplicate_face_count"], 1)
        self.assertGreaterEqual(r["degenerate_face_count"], 1)
        self.assertTrue(r["is_watertight"])  # analysis copy drops them; source is untouched

    def test_two_bodies(self):
        m = Mesh.concatenate([box(), box(origin=(5, 5, 5))])
        r = build_report_from_mesh(self.tmp, m)
        self.assertEqual(r["body_count"], 2)

    def test_ascii_stl_and_obj(self):
        (self.tmp / "a.stl").write_text("solid s\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid s\n")
        self.assertEqual(len(mio.load_combined(self.tmp / "a.stl").faces), 1)
        (self.tmp / "q.obj").write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n")
        self.assertEqual(len(mio.load_combined(self.tmp / "q.obj").faces), 2)  # quad fan-triangulated

    def test_unsupported_format_is_explicit(self):
        (self.tmp / "x.step").write_bytes(b"ISO-10303-21;")
        with self.assertRaises(mio.UnsupportedFormat):
            mio.load_parts(self.tmp / "x.step")
        (self.tmp / "x.glb").write_bytes(b"glTF")
        with self.assertRaises(ValueError):  # truncated GLB: explicit error, not a crash
            mio.load_parts(self.tmp / "x.glb")

    def test_3mf_components_transforms_and_parts(self):
        parts = mio.load_parts(write_bambu_like_3mf(self.tmp / "a.3mf"))
        self.assertEqual(len(parts), 2)
        self.assertEqual(parts[1].mesh.bounds.tolist(), [[0, 0, 10], [10, 10, 15]])

    def test_mirror_transform_keeps_outward_normals(self):
        m = box().apply_transform(np.diag([-1.0, 1.0, 1.0, 1.0]))
        self.assertGreater(m.volume, 0)

    def test_compare_localises_a_targeted_change(self):
        a = write_box_stl(self.tmp / "a.stl", (10, 10, 10))
        m = box((10, 10, 10))
        v = m.vertices.copy()                     # a Mesh's arrays are read-only: edit a copy and assign it
        v[v[:, 2] > 5] += [0, 0, 2]  # raise the top four vertices
        m.vertices = v
        b = self.tmp / "b.stl"
        mio.write_stl(m, b)
        c = compare_meshes(a, b)
        self.assertTrue(c["same_connectivity"])
        self.assertEqual(c["vertex_change"]["changed_vertex_count"], 18)  # 4 raised vertices appear 18x among unmerged STL facet corners
        self.assertAlmostEqual(c["extents_delta"][2], 2.0)

    def test_mating_plane_signed_separation(self):
        parent = self.tmp / "p.stl"; child = self.tmp / "c.stl"
        mio.write_stl(box((10, 10, 10), (0, 0, 10)), parent)   # bottom face at z=10
        mio.write_stl(box((10, 10, 9), (0, 0, 0)), child)      # top face at z=9
        buf = _io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = mating_main([str(parent), str(child), "--axis", "0", "0", "1", "--max-separation", "0.5"])
        rep = json.loads(buf.getvalue())
        self.assertAlmostEqual(rep["signed_separation_mm"], 1.0)
        self.assertEqual(rep["interpretation"], "separated")
        self.assertEqual(code, 2)  # 1 mm exceeds the 0.5 mm limit


def build_report_from_mesh(tmp, mesh):
    p = tmp / "m.stl"
    mio.write_stl(mesh, p)
    return build_report(p)["combined"]


if __name__ == "__main__":
    unittest.main()


class DisjointSetsTests(unittest.TestCase):
    def test_roots_match_the_plain_union_find_it_replaced(self):
        rng = np.random.default_rng(3)
        for n in (1, 5, 40, 200):
            for _ in range(5):
                edges = rng.integers(0, n, size=(int(rng.integers(0, 2 * n)), 2)).tolist()
                parent = list(range(n))

                def find(x):
                    while parent[x] != x:
                        x = parent[x]
                    return x
                sets = DisjointSets(range(n))
                for a, b in edges:
                    parent[find(a)] = find(b)
                    sets.union(a, b)
                self.assertEqual([sets.find(i) for i in range(n)], [find(i) for i in range(n)])
                groups: dict = {}
                for i in range(n):
                    groups.setdefault(find(i), []).append(i)
                self.assertEqual(sets.groups(range(n)), groups)


class InsideTests(unittest.TestCase):
    def test_parity_and_penetration(self):
        from p3d.mesh.inside import InsideTester, penetration
        cube = box((10, 10, 10))
        t = InsideTester(cube, cell=2.0)
        self.assertEqual(t.contains(np.array([[5, 5, 5], [15, 5, 5], [5, 5, -1], [9.9, 0.1, 9.9]])).tolist(),
                         [True, False, False, True])
        overlap = penetration(box((10, 10, 10), (5, 0, 0)), cube, samples=12)
        self.assertGreater(overlap["inside_fraction"], 0)
        apart = penetration(box((10, 10, 10), (20, 0, 0)), cube, samples=12)
        self.assertEqual(apart["inside_fraction"], 0)

    def test_small_pair_batches_give_the_same_answers(self):
        # points meeting many triangles are tested in batches of point-triangle pairs; any batch size gives the
        # same parity, down to one pair per batch (each point's triangles split across batches)
        from unittest import mock
        from p3d.mesh import inside
        from p3d.mesh.model import DisjointSets, Mesh
        cubes = Mesh.concatenate([box((4, 4, 4), (i * 5.0, j * 5.0, 0)) for i in range(4) for j in range(4)])
        q = np.random.default_rng(3).random((500, 3)) * [20, 20, 6] - [0.5, 0.5, 1]
        whole = inside.InsideTester(cubes, cell=30.0).contains(q)
        self.assertTrue(whole.any() and not whole.all())
        for batch in (1, 7, 100):
            with mock.patch.object(inside, "PAIR_BATCH", batch):
                self.assertEqual(inside.InsideTester(cubes, cell=30.0).contains(q).tolist(), whole.tolist())

    def test_triangles_below_the_point_are_skipped_without_changing_answers(self):
        # a +Z ray meets only triangles whose top is above the point; with the cut-off disabled (every triangle of
        # the cell tested) the answers are the same, on points inside, outside, on faces and at vertices
        from p3d.mesh import inside
        from p3d.mesh.model import DisjointSets, Mesh
        parts = Mesh.concatenate([box((4, 4, 4), (i * 3.0, 0, i * 2.0)) for i in range(5)])
        rng = np.random.default_rng(7)
        q = np.vstack([rng.random((800, 3)) * [18, 5, 13] - 0.5, parts.vertices, parts.triangles.mean(1)])
        t = inside.InsideTester(parts, cell=1.0)
        got = t.contains(q)
        t.margin = np.inf
        self.assertEqual(got.tolist(), t.contains(q).tolist())
        self.assertTrue(got.any() and not got.all())


    def test_siblings_read_as_the_whole_less_the_piece(self):
        # graph.ports reads a piece's siblings as the parity of the whole soup less the piece's own: the same answers
        # as a tester of the siblings, on any cell, for overlapping and open pieces (an open piece's parity under its
        # box can be odd: ``below`` tests it there) and on points inside, outside, on faces and at vertices
        from p3d.mesh.inside import NUDGE, InsideTester, fitted_cell
        from tests.helpers import grid_box
        lid = grid_box((6, 6, 6), (2, 2, 9), n=3)
        pieces = [grid_box((10, 10, 10), n=4), grid_box((6, 6, 6), (7, 2, 2), n=3),
                  Mesh(lid.vertices, lid.faces[18:]), box((3, 3, 3), (3, 3, -6))]      # a lid: no bottom
        rng = np.random.default_rng(11)
        whole = Mesh.concatenate(pieces)
        q = np.vstack([rng.random((3000, 3)) * [18, 14, 24] - [2, 2, 8], whole.vertices, whole.triangles_center])
        for cell in (1.0, fitted_cell(whole), 0.3):
            soup = InsideTester(whole, cell=cell)
            for i, piece in enumerate(pieces):
                rest = Mesh.concatenate([p for j, p in enumerate(pieces) if j != i])
                lo, hi = rest.bounds
                got = np.all((q + NUDGE >= lo) & (q + NUDGE <= hi), axis=1)
                got[got] = soup.contains(q[got]) ^ InsideTester(piece, cell=cell).contains(q[got], below=True)
                want = InsideTester(rest, cell=1.0).contains(q)
                self.assertTrue(want.any() and not want.all())
                self.assertEqual(got.tolist(), want.tolist())

    def test_fitted_cell_follows_the_triangles(self):
        from p3d.mesh.inside import fitted_cell
        from tests.helpers import grid_box
        self.assertEqual(fitted_cell(box((10, 10, 10))), 1.0)          # coarse: the usual millimetre
        self.assertEqual(fitted_cell(grid_box((1, 1, 1), n=40)), 0.25)  # dense: no finer than a quarter
        self.assertTrue(0.25 < fitted_cell(grid_box((10, 10, 10), n=60)) < 1.0)


class DenseMeshBlockTests(unittest.TestCase):
    """Per-face work done a block of faces at a time gives the same values as the whole mesh at once."""

    def test_small_blocks_give_the_same_values(self):
        from unittest import mock
        from p3d.mesh import model, sdf
        from tests.helpers import grid_box
        m = Mesh.concatenate([grid_box((10, 8, 6), n=7), grid_box((4, 4, 12), (2, 2, 3), n=5)])
        m = Mesh(m.vertices, m.faces[np.random.default_rng(2).permutation(len(m.faces))])
        inverted = Mesh(m.vertices, m.faces[:, ::-1])

        def read():
            out = [m.area_faces, m.face_normals, m.triangles_center, m._cross, m.volume, m.area, m.centroid]
            for mesh in (m, inverted):
                f = sdf.SDF(mesh, voxel=0.4, pad=1.0)
                out += [f.field, f.closed, *sdf.surface_points(mesh, 0.3, with_faces=True),
                        sdf.surface_points(mesh, 0.7, with_normals=True)[1]]
            return out
        whole = read()
        with mock.patch.object(model, "FACE_BLOCK", 7), mock.patch.object(sdf, "SURFACE_BLOCK", 13):
            blocks = read()
        for a, b in zip(whole, blocks):
            self.assertTrue(np.array_equal(a, b))
            self.assertEqual(np.asarray(a).dtype, np.asarray(b).dtype)

    def test_pieces_hold_their_own_vertices(self):
        # a piece keeps only the vertices its faces use (the same triangles, in the same order), and a mesh holding
        # vertices no face uses (each a label of its own) splits into the same pieces
        from p3d.assembly.contact import connected_pieces
        a, b = box((2, 2, 2)), box((2, 2, 2), (5, 0, 0))
        stray = np.random.default_rng(4).random((500, 3)) * 50
        m = Mesh.concatenate([a, Mesh(stray, np.zeros((0, 3), int)), b])
        m = Mesh(np.vstack([stray, m.vertices]), m.faces + len(stray))
        pieces, owner = connected_pieces(m, labels=True)
        self.assertEqual(owner.tolist(), [0] * len(a.faces) + [1] * len(b.faces))
        for k, piece in enumerate(pieces):
            self.assertTrue(np.array_equal(piece.triangles, m.triangles[owner == k]))
            self.assertEqual(len(piece.vertices), 8)
            self.assertEqual(len(connected_pieces(piece)), 1)


class LayerAnalysisTests(unittest.TestCase):
    def test_box_on_bed_and_floating_box(self):
        from p3d.slicing.layers import SliceSettings, analyse_volume
        s = SliceSettings(pixel=0.1)
        r = analyse_volume(box((10, 10, 2)), s, "box")
        self.assertAlmostEqual(r["first_layer_area_mm2"], 100.0, delta=1.5)
        self.assertEqual(r["floating_island_count"], 0)
        self.assertEqual(r["layers"], 10)
        # T shape: a 20x4 bar on top of a 4x4 post -> large overhang, no mid-air start
        from p3d.mesh.model import DisjointSets, Mesh
        t = Mesh.concatenate([box((4, 4, 4), (8, 0, 0)), box((20, 4, 1), (0, 0, 4))])
        r = analyse_volume(t, s, "T")
        self.assertGreater(r["overhang_area_mm2_beyond_threshold"], 40)
        # two separate bodies, one starting at z=3 -> mid-air start
        f = Mesh.concatenate([box((4, 4, 4)), box((4, 4, 1), (10, 0, 3))])
        r = analyse_volume(f, s, "float")
        self.assertEqual(r["floating_island_count"], 1)
        self.assertAlmostEqual(r["floating_island_starts"][0]["area_mm2"], 16.0, delta=1.0)

    def test_thin_wall_detected(self):
        from p3d.slicing.layers import SliceSettings, analyse_volume
        r = analyse_volume(box((10, 0.3, 2)), SliceSettings(pixel=0.05), "wall")
        self.assertGreater(r["thin_feature_area_mm2"], 20)
        r = analyse_volume(box((10, 2.0, 2)), SliceSettings(pixel=0.05), "thick")
        self.assertLess(r["thin_feature_area_mm2"], 1.0)


class LayerSliceTests(unittest.TestCase):
    def test_cube_first_layer_and_floating_island(self):
        from p3d.slicing.layers import SliceSettings, analyse_volume
        s = SliceSettings(pixel=0.25)
        r = analyse_volume(box((10, 10, 5)), s)
        self.assertAlmostEqual(r["first_layer_area_mm2"], 100.0, delta=6.0)
        self.assertEqual(r["floating_island_count"], 0)
        self.assertEqual(r["overhang_area_mm2_beyond_threshold"], 0)
        # a block on the bed plus a separate block hovering 3 mm up: one mid-air start at z~3
        m = Mesh.concatenate([box((5, 5, 2)), box((5, 5, 2), (8, 0, 3))])
        r = analyse_volume(m, s)
        self.assertEqual(r["floating_island_count"], 1)
        self.assertAlmostEqual(r["floating_island_starts"][0]["z_mm"], 3.1, delta=0.15)
        # an overhanging shelf (T shape) is flagged as overhang
        t = Mesh.concatenate([box((2, 10, 4)), box((12, 10, 1), (-5, 0, 4))])
        self.assertGreater(analyse_volume(t, s)["overhang_area_mm2_beyond_threshold"], 50)


class LeanDistanceTransformTests(unittest.TestCase):
    """The distance transforms behind every field keep scipy's values at a fraction of its memory."""

    def test_edt_matches_scipy(self):
        from scipy import ndimage
        from p3d.mesh.sdf import edt, edt_squared
        rng = np.random.default_rng(0)
        for shape in ((17, 23, 9), (40, 1, 31), (5, 5, 5)):
            mask = rng.random(shape) > 0.05
            mask[0, 0, 0] = False
            ref = ndimage.distance_transform_edt(mask)
            self.assertTrue(np.array_equal(edt(mask), ref))
            self.assertTrue(np.array_equal(edt_squared(mask), np.rint(ref ** 2).astype(np.int32)))

    def test_edt_of_a_long_line_does_not_overflow(self):
        from scipy import ndimage
        from p3d.mesh.sdf import edt
        mask = np.ones(50_000, bool)
        mask[0] = False
        self.assertTrue(np.array_equal(edt(mask), ndimage.distance_transform_edt(mask)))

    def test_edt_bound_counts_scipys_virtual_border(self):
        # all foreground: the nearest background is scipy's virtual voxel just outside the array, n voxels from
        # the far end, so a line whose (n - 1) ** 2 fits int32 but n ** 2 does not must still sum in int64
        from scipy import ndimage
        from p3d.mesh.sdf import edt
        mask = np.ones(46_341, bool)
        self.assertTrue(np.array_equal(edt(mask), ndimage.distance_transform_edt(mask)))


class SectionTests(unittest.TestCase):
    """Plane sections through vertices: a vertex on the plane counts as below it (half-open), so a face touching
    the plane at a vertex or an edge still gives its segment, once, and a mere touch gives none."""

    def setUp(self):
        from p3d.mesh.model import DisjointSets, Mesh
        # apex A over the base B C D; the plane x = 0 passes through A and D and splits the edge B-C
        v = np.array([(0, 0, 1), (-1, -1, 0), (1, -1, 0), (0, 1, 0)], float)
        self.tet = Mesh(v, np.array([(0, 2, 1), (0, 3, 2), (0, 1, 3), (1, 2, 3)]))

    @staticmethod
    def loop(segs):
        """Endpoints rounded; a closed outline uses each an even number of times."""
        pts = [tuple(np.round(p, 6)) for p in segs.reshape(-1, 3)]
        return {p: pts.count(p) for p in pts}

    def test_plane_through_two_vertices_gives_the_closed_triangle(self):
        from p3d.mesh.section import section_segments
        segs = section_segments(self.tet, (0, 0, 0), (1, 0, 0))
        self.assertEqual(len(segs), 3)
        self.assertEqual(self.loop(segs), {(0.0, 0.0, 1.0): 2, (0.0, 1.0, 0.0): 2, (0.0, -1.0, 0.0): 2})
        for off in (-1e-9, 1e-9):                                     # either side: the same outline
            near = section_segments(self.tet, (off, 0, 0), (1, 0, 0))
            self.assertEqual(len(near), 3)
            self.assertAlmostEqual(float(np.linalg.norm(near[:, 1] - near[:, 0], axis=1).sum()),
                                   float(np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1).sum()), places=6)

    def test_plane_touching_one_vertex_gives_nothing(self):
        from p3d.mesh.section import section_segments
        self.assertEqual(len(section_segments(self.tet, (1, 0, 0), (1, 0, 0))), 0)
        self.assertEqual(len(section_segments(self.tet, (-1, 0, 0), (1, 0, 0))), 0)   # the rest above it
        self.assertEqual(len(section_segments(self.tet, (0, 0, 1), (0, 0, 1))), 0)

    def test_edge_on_the_plane_between_two_faces_above_is_kept_once(self):
        from p3d.mesh.model import DisjointSets, Mesh
        from p3d.mesh.section import section_segments
        v = np.array([(0, 0, 0), (1, 0, 0), (0.5, 1, 1), (0.5, -1, 1)], float)
        ridge = Mesh(v, np.array([(0, 1, 2), (0, 3, 1), (0, 2, 3), (1, 3, 2)]))
        segs = section_segments(ridge, (0, 0, 0), (0, 0, 1))
        self.assertEqual(len(segs), 1)
        self.assertEqual(sorted(map(tuple, segs[0])), [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)])

    def test_degenerate_normal_is_refused(self):
        from p3d.mesh.section import section_segments
        for n in ((0, 0, 0), (np.nan, 0, 1)):
            with self.assertRaises(ValueError):
                section_segments(self.tet, (0, 0, 0), n)
