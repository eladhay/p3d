"""Mesh-level caches and helpers: the written-out cross product, the content key, the shared inside testers and
the surface index LRU give the same answers as building everything afresh."""
import unittest
from collections import OrderedDict
from unittest.mock import patch

import numpy as np

from p3d.mesh import distance, inside
from p3d.mesh.model import Mesh, content_key, cross
from tests.helpers import box


class CrossTests(unittest.TestCase):
    def test_bitwise_equal_to_numpy(self):
        rng = np.random.default_rng(5)
        for n in (0, 1, 7, 10_000):
            a = rng.normal(size=(n, 3)) * rng.choice([1e-9, 1.0, 1e9], size=(n, 1))
            b = rng.normal(size=(n, 3))
            self.assertTrue(np.array_equal(cross(a, b), np.cross(a, b)))
            strided = a[:, [2, 0, 1]][::1]                  # non-contiguous views and column slices too
            self.assertTrue(np.array_equal(cross(strided, b), np.cross(strided, b)))
            t = rng.normal(size=(n, 3, 3))
            self.assertTrue(np.array_equal(cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]),
                                           np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])))


class ContentKeyTests(unittest.TestCase):
    def test_memoised_until_an_array_is_replaced(self):
        m = box((2, 3, 4))
        k = content_key(m)
        self.assertIs(content_key(m), k)
        m.apply_translation((1, 0, 0))                      # assigns a new vertex array
        self.assertNotEqual(content_key(m), k)
        self.assertEqual(content_key(m), content_key(Mesh(m.vertices.copy(), m.faces.copy())))

    def test_an_in_place_edit_of_a_keyed_mesh_raises(self):
        m = box((2, 3, 4))
        k = content_key(m)
        with self.assertRaises(ValueError):
            m.vertices += 1.0                               # would leave cached testers on the old geometry
        with self.assertRaises(ValueError):
            m.faces[0] = m.faces[1]
        self.assertEqual(content_key(m), k)
        m.vertices = m.vertices + 1.0                       # assigning a new array is the way to change it
        self.assertNotEqual(content_key(m), k)
        with self.assertRaises(ValueError):
            m.copy().vertices[0] = 0.0                      # a copy shares the arrays, read-only too

    def test_no_alias_can_edit_a_keyed_mesh(self):
        v, f = box((2, 3, 4)).vertices.copy(), box((2, 3, 4)).faces.copy()
        sibling = v.view()                                  # a writable view the caller took before building
        parent = Mesh(v, f)                                 # owns a copy: the caller's arrays stay the caller's
        piece = Mesh(parent.vertices, parent.faces[:6])     # shares its parent's vertices, no copy
        self.assertTrue(np.shares_memory(piece.vertices, parent.vertices))
        k = content_key(piece)
        v[0] = 99.0
        sibling[1] = 99.0                                   # the caller's own arrays are free to change...
        self.assertEqual(content_key(piece), k)             # ...without touching the mesh
        for alias in (parent.vertices, piece.vertices, parent.vertices[:, :2], parent.vertices.reshape(-1)):
            with self.assertRaises(ValueError):
                alias[0] = 99.0
        self.assertEqual(content_key(piece), content_key(Mesh(piece.vertices.copy(), piece.faces.copy())))

    def test_replacing_an_array_drops_the_caches_on_the_old_one(self):
        m = box((2, 3, 4))
        content_key(m), m.bounds
        c = m.copy()                                        # shares the arrays and the key
        self.assertTrue(np.shares_memory(c.vertices, m.vertices))
        c.apply_translation((1, 0, 0))
        self.assertNotIn("_content_cache", c.__dict__)      # holds no pre-move buffer
        self.assertNotIn("_bounds_cache", c.__dict__)
        self.assertEqual(c.bounds[0][0], m.bounds[0][0] + 1)

    def test_copy_carries_the_key(self):
        m = box((2, 3, 4))
        k = content_key(m)
        c = m.copy()
        self.assertEqual(content_key(c), k)
        c.vertices = c.vertices * 2
        self.assertNotEqual(content_key(c), k)
        self.assertEqual(content_key(m), k)

    def test_bounds_cache_follows_the_arrays_not_their_ids(self):
        m = box((2, 2, 2))
        np.testing.assert_array_equal(m.bounds, [[0, 0, 0], [2, 2, 2]])
        m.vertices = m.vertices + 1.0
        np.testing.assert_array_equal(m.bounds, [[1, 1, 1], [3, 3, 3]])
        self.assertIs(m._bounds_cache[0], m.vertices)


class InsideTesterCacheTests(unittest.TestCase):
    def setUp(self):
        inside.clear_tester_cache()

    def tearDown(self):
        inside.clear_tester_cache()

    def test_cached_tester_answers_as_a_fresh_one(self):
        parts = Mesh.concatenate([box((4, 4, 4), (i * 3.0, 0, i * 2.0)) for i in range(5)])
        q = np.random.default_rng(1).random((3000, 3)) * [18, 5, 13] - 0.5
        for cell in (1.0, 2.0):
            fresh = inside.InsideTester(parts, cell=cell).contains(q)
            t = inside.inside_tester(parts, cell=cell)
            self.assertTrue(np.array_equal(t.contains(q), fresh))
            self.assertIs(inside.inside_tester(parts, cell=cell), t)
            # the same content in another object shares the tester
            self.assertIs(inside.inside_tester(Mesh(parts.vertices.copy(), parts.faces.copy()), cell=cell), t)
        self.assertIsNot(inside.inside_tester(parts, cell=1.0), inside.inside_tester(parts, cell=2.0))

    def test_replaced_arrays_get_a_new_tester(self):
        m = box((4, 4, 4))
        t = inside.inside_tester(m)
        self.assertTrue(t.contains(np.array([[2.0, 2, 2]]))[0])
        m.apply_translation((10, 0, 0))
        moved = inside.inside_tester(m)
        self.assertIsNot(moved, t)
        self.assertEqual(moved.contains(np.array([[2.0, 2, 2], [12.0, 2, 2]])).tolist(), [False, True])

    def test_bounded_in_bytes_least_recently_used_first(self):
        a, b, c = (box((2, 2, 2), (5.0 * i, 0, 0)) for i in range(3))     # testers of one size
        ta = inside.inside_tester(a)
        one = inside.tester_cache_bytes()
        self.assertGreater(one, 0)
        with patch.object(inside, "TESTER_BYTES", 2 * one):
            tb = inside.inside_tester(b)
            self.assertIs(inside.inside_tester(a), ta)      # a hit: a is now the most recently used
            inside.inside_tester(c)                         # over the bound: b, the least recently used, goes
            self.assertEqual(len(inside._TESTERS), 2)
            self.assertIs(inside.inside_tester(a), ta)
            self.assertIsNot(inside.inside_tester(b), tb)

    def test_a_tester_larger_than_the_bound_is_not_held(self):
        with patch.object(inside, "TESTER_BYTES", 1):
            m = box((2, 2, 2))
            t = inside.inside_tester(m)
            self.assertTrue(t.contains(np.array([[1.0, 1, 1]]))[0])
            self.assertEqual(inside.tester_cache_bytes(), 0)
            self.assertIsNot(inside.inside_tester(m), t)

    def test_threads_sharing_the_caches_while_they_evict(self):
        from concurrent.futures import ThreadPoolExecutor
        meshes = [box((2 + i, 2, 2)) for i in range(12)]
        from p3d.telemetry import nbytes
        bound = 3 * nbytes(inside.InsideTester(meshes[-1]))     # room for about three: constant eviction
        with patch.object(inside, "TESTER_BYTES", bound), patch.object(distance, "INDEX_ENTRIES", 3):
            def work(i):
                m = meshes[i % len(meshes)]
                return (bool(inside.inside_tester(m).contains(np.array([[1.0, 1, 1]]))[0]),
                        float(distance.surface_index(m)(np.array([[1.0, 1, 1]]))[0]))
            with ThreadPoolExecutor(8) as pool:
                got = list(pool.map(work, range(400)))
        self.assertEqual(got, [(True, 1.0)] * 400)
        self.assertLessEqual(inside.tester_cache_bytes(), bound)

    def test_cleared_with_the_surface_indexes(self):
        inside.inside_tester(box((1, 1, 1)))
        distance.clear_index_cache()
        self.assertEqual(inside.tester_cache_bytes(), 0)


class SurfaceIndexLruTests(unittest.TestCase):
    def test_a_hit_moves_the_index_to_the_back(self):
        a, b, c = box((10, 10, 10)), box((20, 5, 5)), box((5, 5, 20))
        with patch.object(distance, "_INDEX", OrderedDict()), patch.object(distance, "_INDEX_BYTES", {}), \
                patch.object(distance, "INDEX_ENTRIES", 2):
            ia = distance.surface_index(a)
            ib = distance.surface_index(b)
            self.assertIs(distance.surface_index(a), ia)    # a hit: b is now the least recently used
            distance.surface_index(c)
            self.assertIs(distance.surface_index(a), ia)
            self.assertIsNot(distance.surface_index(b), ib)


class BatchSizeTests(unittest.TestCase):
    def test_pair_and_ball_batches_do_not_change_answers(self):
        # a fine sphere-like mesh with points deep inside it: every ball holds much of the surface, and coarse
        # cells give each point many triangles, so both batch limits are crossed at the sizes below
        from tests.helpers import box as _box
        rng = np.random.default_rng(2)
        m = Mesh.concatenate([_box((3, 3, 3), (i * 3.5, j * 3.5, k * 3.5))
                              for i in range(3) for j in range(3) for k in range(3)])
        q = rng.random((400, 3)) * 10
        whole = inside.InsideTester(m, cell=50.0)
        with patch.object(inside, "PAIR_BATCH", 10 ** 12):
            ref = whole.contains(q)
        for batch in (500_000, 2_000_000, 50):
            with patch.object(inside, "PAIR_BATCH", batch):
                self.assertTrue(np.array_equal(whole.contains(q), ref))
        idx = distance.SurfaceDistance(m)
        idx.BALL_PAIRS = 10 ** 12
        ref_c, ref_d = idx.nearest(q)
        for pairs in (500_000, 2_000_000, 300):
            idx.BALL_PAIRS = pairs
            c, d = idx.nearest(q)
            self.assertTrue(np.array_equal(c, ref_c) and np.array_equal(d, ref_d))


if __name__ == "__main__":
    unittest.main()
