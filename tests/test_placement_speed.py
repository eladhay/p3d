"""Placement speed and memory: shared bridge searches, the batched fine polish, bounded geometry caches and single
mesh copies give the same answers as computing everything afresh, one step after another."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from p3d.mesh.model import Mesh
from tests.helpers import blocks, box, temp_dir, write_saved_assembly_3mf


def cup() -> Mesh:
    """A 12 x 12 x 8 block with a 4 x 4 x 5 socket open at the top."""
    solid = np.ones((12, 12, 8), bool)
    solid[4:8, 4:8, 3:] = False
    return blocks(solid)


def same(a, b) -> bool:
    """Bit-identical nested results (arrays, numbers, lists, dicts)."""
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b))
    if hasattr(a, "__dict__") and not isinstance(a, type):
        return type(a) is type(b) and same(vars(a), vars(b))
    return a == b or (a != a and b != b)


class BoundedCacheTests(unittest.TestCase):
    def test_bounded_in_bytes_least_recently_used_first(self):
        from p3d.assembly.recess import BoundedCache
        c = BoundedCache(3000)
        for k in "abc":
            c[k] = np.zeros(100)                          # 800 bytes each
        self.assertIsNotNone(c.get("a"))                  # a hit moves it to the back
        c["d"] = np.zeros(100)
        self.assertIsNone(c.get("b"))
        self.assertEqual([k for k in "acd" if c.get(k) is not None], ["a", "c", "d"])
        self.assertEqual(c.nbytes(), 2400)
        c["big"] = np.zeros(1000)                         # larger than the bound: still kept, alone
        self.assertEqual(len(c), 1)
        self.assertIsNotNone(c.get("big"))
        c.clear()
        self.assertEqual((len(c), c.nbytes()), (0, 0))

    def test_an_empty_result_is_a_hit(self):
        from p3d.assembly.recess import BoundedCache
        c = BoundedCache(100)
        c["k"] = []
        self.assertEqual(c.get("k"), [])


class PocketCacheTests(unittest.TestCase):
    def setUp(self):
        from p3d.assembly import recess
        self.recess = recess
        recess.clear_caches()

    def read(self, piece, radii, voxel=0.25):
        out = []
        for r in radii:
            regs = self.recess._pocket_regions(piece, r, voxel)
            field = [self.recess._region_field(piece, reg) for reg in regs]
            out.append([{k: reg[k] for k in ("pts", "own", "mouth", "rim", "voxel")} for reg in regs]
                       + [(f.lo, f.shape, f.field) for f in field])
        return out

    def test_regions_read_again_after_clearing_are_the_same(self):
        # a narrow radius, then a wider one (a new, wider field), then the narrow one's neighbour: each reads its
        # pockets on whichever field the earlier calls left in service; read again from nothing held, every array
        # is the same to the bit
        piece = cup()
        first = self.read(piece, (1.0, 2.0, 1.5))
        self.assertTrue(first[0])
        self.recess.clear_caches()
        again = [self.read(piece, (r,))[0] for r in (1.0, 2.0, 1.5)]
        self.assertTrue(same(first, again))

    def test_regions_dropped_by_the_bound_are_read_on_the_same_field(self):
        piece = cup()
        first = self.read(piece, (1.0, 2.0, 1.5))
        with patch.object(self.recess._POCKETS, "max_bytes", 1), patch.object(self.recess._HELD, "max_bytes", 1):
            again = self.read(piece, (1.5, 1.0, 2.0))
        self.assertTrue(same(first, [again[1], again[2], again[0]]))

    def test_fields_with_pockets_are_held_once(self):
        piece = cup()
        regs = self.recess._pocket_regions(piece, 2.0, 0.25)
        a = self.recess._region_field(piece, regs[0])
        b = self.recess.piece_field(piece, 0.25, 1.0)    # the field the pockets were found on serves on
        self.assertIsNot(a, b)
        self.assertIs(a.field, b.field)                   # new objects sharing the one held grid
        self.recess.clear_caches()
        self.assertEqual(self.recess._HELD.nbytes(), 0)
        flat = box((2, 2, 2))                             # no pockets: its field is not held
        self.assertEqual(self.recess._pocket_regions(flat, 1.0, 0.25), [])
        self.assertEqual(self.recess._HELD.nbytes(), 0)

    def test_split_pieces_bounded_and_the_same(self):
        two = Mesh.concatenate([box((2, 2, 2)), box((2, 2, 2), origin=(5, 0, 0))])
        first = self.recess.split_components(two, min_faces=1)
        self.assertEqual(len(first), 2)
        with patch.object(self.recess._SPLITS, "max_bytes", 1):
            self.recess.split_components(box((3, 3, 3)), min_faces=1)
            self.assertEqual(len(self.recess._SPLITS), 1)
            again = self.recess.split_components(two, min_faces=1)
        self.assertIsNot(first, again)
        self.assertTrue(same([(p.vertices, p.faces) for p in first], [(p.vertices, p.faces) for p in again]))


class FeatureCacheTests(unittest.TestCase):
    def test_ports_computed_again_after_the_caches_drop_them_are_the_same(self):
        from p3d.assembly import graph, recess
        recess.clear_caches()
        m = cup()
        first = graph.ports(m)
        self.assertTrue(first)
        graph._FEATURES.clear()
        recess.clear_caches()
        newest = dict(recess._NEWEST)
        again = graph.ports(m)
        self.assertIsNot(first, again)
        self.assertTrue(same(first, again))
        self.assertEqual(newest, recess._NEWEST)          # computed again without building a new field

    def test_features_bounded_in_bytes(self):
        from p3d.assembly import graph
        with patch.object(graph._FEATURES, "max_bytes", 1):
            graph.pegs(box((2, 2, 20)))
            graph.pegs(box((2, 3, 20)))
            self.assertEqual(len(graph._FEATURES), 1)


class CutFieldTests(unittest.TestCase):
    def test_material_count_without_keeping_a_grid(self):
        from p3d.assembly.graph import _field, material_volume
        m, hole = box((10, 10, 10)), box((4, 4, 12), origin=(3, 3, -1))
        f = _field(m, [hole])
        v = material_volume(m, f, [hole])
        self.assertIsNone(f._grid)                        # a long-lived part field holds no second grid
        self.assertEqual(f.negative_voxels(), int((f.field < 0).sum()))
        self.assertEqual(v, float((f.field < 0).sum()) * f.voxel ** 3)
        fresh = _field(m, [hole])
        self.assertTrue(np.array_equal(fresh.field, f.field))


class ProjectViewTests(unittest.TestCase):
    def test_without_modifiers_is_the_project_read_without_them(self):
        from p3d.threemf.bambu_project import BambuProject
        I = np.eye(4)
        objs = [{"id": 1, "parts": [(box((10, 10, 10)), I, "normal_part"), (box((2, 2, 12)), I, "negative_part"),
                                    (box((3, 3, 3)), I, "modifier_part")],
                 "saved": I, "offset": (0, 0, 0)},
                {"id": 2, "parts": [(box((4, 4, 4)), I, "normal_part")], "saved": I, "offset": (0, 0, 20)}]
        path = write_saved_assembly_3mf(temp_dir(self) / "p.3mf", objs)
        full = BambuProject(str(path), include_modifiers=True)
        view, fresh = full.without_modifiers(), BambuProject(str(path))
        self.assertEqual(len(full.volumes), 4)
        self.assertEqual([(v.object_id, v.part_id, v.subtype) for v in view.volumes],
                         [(v.object_id, v.part_id, v.subtype) for v in fresh.volumes])
        for a, b in zip(view.volumes, fresh.volumes):
            self.assertTrue(np.array_equal(a.mesh.vertices, b.mesh.vertices))
            self.assertTrue(np.array_equal(a.mesh.faces, b.mesh.faces))
            self.assertTrue(np.array_equal(a.component_matrix, b.component_matrix))
        self.assertEqual(view.record, fresh.record)
        self.assertEqual(len(full.volumes), 4)            # the full project is unchanged


class SharedArrayTests(unittest.TestCase):
    def test_one_mesh_concatenated_shares_its_arrays(self):
        m = box((2, 3, 4))
        c = Mesh.concatenate([m, Mesh(np.zeros((0, 3)), np.zeros((0, 3), int))])
        self.assertTrue(np.shares_memory(c.vertices, m.vertices))
        self.assertTrue(np.shares_memory(c.faces, m.faces))
        self.assertIsNot(c, m)

    def test_several_concatenated_are_owned_once(self):
        a, b = box((1, 1, 1)), box((2, 2, 2), origin=(5, 0, 0))
        c = Mesh.concatenate([a, b])
        self.assertTrue(np.array_equal(c.vertices, np.vstack([a.vertices, b.vertices])))
        self.assertTrue(np.array_equal(c.faces, np.vstack([a.faces, b.faces + len(a.vertices)])))
        from p3d.mesh.model import _is_owned, _root
        self.assertTrue(_is_owned(_root(c.vertices)))     # the stacked array itself: no second copy taken
        self.assertIs(_root(c.vertices).base, None)

    def test_a_bodys_pieces_read_their_vertices_from_its_solids(self):
        from p3d.assembly.grouped import _joined
        a, b = box((1, 1, 1)), box((2, 2, 2), origin=(5, 0, 0))
        whole, (pa, pb) = _joined([a, b])
        self.assertTrue(np.shares_memory(pa.vertices, whole.vertices))
        self.assertTrue(np.shares_memory(pb.vertices, whole.vertices))
        for p, q in ((pa, a), (pb, b)):
            self.assertTrue(np.array_equal(p.vertices, q.vertices))
            self.assertTrue(np.shares_memory(p.faces, q.faces))
        self.assertTrue(np.array_equal(whole.vertices, Mesh.concatenate([a, b]).vertices))


class FineChecksTests(unittest.TestCase):
    """The fine stage's checks give the values they gave measured one call after another."""

    def bodies(self, overlap):
        from p3d.assembly.rigid import Body
        a = box((10, 10, 10))
        b = box((6, 6, 6), origin=(2, 2, 10 - overlap))
        out = [Body("a", a, None, solid_pieces=[a]), Body("b", b, None, solid_pieces=[b])]
        for x in out:
            x.fields(0.5)
            x.placed = True
        return out

    def test_fine_contacts_probe_base_is_the_pairs_own_measurement(self):
        from p3d.assembly.grouped import ExactField, fine_contacts
        tol = {"layer_height_mm": 0.2, "line_width_mm": 0.42}
        pairs = [{"a": "a", "b": "b", "touching": True, "max_depth_mm": 1.5}]
        row = fine_contacts(self.bodies(1.5), tol, pairs, ExactField(), n=2000)[0]
        a, b = self.bodies(1.5)
        exact, within = ExactField(), 3 * 0.42 + 0.2

        def depths(x, y, shift):                          # measured afresh, as the probe once did
            return exact.signed(x.samples(2000, seed=13) + x.position + shift, y, max(2.0, 3 * y._field.voxel),
                                exact=True, exact_within=within)
        d = np.zeros(3)
        base = float(np.clip(-depths(a, b, d), 0, None).sum() + np.clip(-depths(b, a, -d), 0, None).sum())
        self.assertEqual(row["overlap_probe"]["total_depth"], round(base, 2))
        self.assertGreater(base, 0)

    def test_refine_fine_polish(self):
        from p3d.assembly import rigid
        from p3d.assembly.grouped import ExactField, refine_fine
        tol = {"layer_height_mm": 0.2, "line_width_mm": 0.42}
        out = []
        for workers in (1, 3, rigid.WORKERS):
            a, b = self.bodies(0.3)
            with patch.object(rigid, "WORKERS", workers):
                r = refine_fine(b, [a, b], tol, ExactField(), n=800)
            out.append((r, b.position.tolist()))
        self.assertTrue(out[0][0]["shift_mm"] != [0.0, 0.0, 0.0])
        self.assertEqual(out[0], out[1])
        self.assertEqual(out[0], out[2])


class BridgeSharingTests(unittest.TestCase):
    def test_orientations_share_pieces_and_fields_with_the_same_result(self):
        # a rod lying on its side bridges only once turned: every orientation tried reads the placed pieces (and
        # their fields); read once for all of them, the chosen bridge is the one each fresh search gives
        from p3d.assembly.rigid import Body, RigidAssembler

        def run(fresh):
            post, top = box((10, 10, 10)), box((10, 10, 10), origin=(0, 0, 30))
            a = Body("a", post, None, solid_pieces=[post], piece_names=["object 1"])
            b = Body("b", top, None, solid_pieces=[top], piece_names=["object 2"])
            rod = box((20, 3, 3), origin=(40, 0, 0))
            r = Body("r", rod, None, solid_pieces=[rod], piece_names=["object 3"])
            asm = RigidAssembler([a, b, r], voxel=0.5, log=lambda *x: None, effort="fast")
            for x in (a, b):
                x.fields(0.5)
                x.placed = True
            built = []
            real, real_components = RigidAssembler.place_bridging, RigidAssembler._components

            def components(self):
                built.append(1)
                return real_components(self)

            def bridging(self, mov, *budget):
                if fresh:
                    self._bridge = None                   # as before: every orientation reads them afresh
                return real(self, mov, *budget)
            with patch.object(RigidAssembler, "_components", components), \
                    patch.object(RigidAssembler, "place_bridging", bridging):
                res = asm.place(r, bridge=True)
            return res, r.rotation.copy(), r.position.copy(), len(built)
        shared, fresh = run(False), run(True)
        self.assertEqual(shared[0].get("tie_break"), "bridge")
        res_s, res_f = dict(shared[0]), dict(fresh[0])
        res_s.pop("seconds"), res_f.pop("seconds")
        self.assertTrue(same(res_s, res_f))
        self.assertTrue(np.array_equal(shared[1], fresh[1]) and np.array_equal(shared[2], fresh[2]))
        self.assertEqual(shared[3], 1)
        self.assertGreater(fresh[3], 3)


    def test_a_turned_rod_searches_only_its_best_screened_turns_in_full(self):
        # every distinct turn is screened on a coarser grid; only BRIDGE.bridge_screen_keep are searched in
        # full, and the rod still bridges the gap end to end
        from p3d.assembly.rigid import BRIDGE, Body, RigidAssembler
        post, top = box((10, 10, 10)), box((10, 10, 10), origin=(0, 0, 30))
        a = Body("a", post, None, solid_pieces=[post], piece_names=["object 1"])
        b = Body("b", top, None, solid_pieces=[top], piece_names=["object 2"])
        rod = box((20, 3, 3), origin=(40, 0, 0))
        r = Body("r", rod, None, solid_pieces=[rod], piece_names=["object 3"])
        asm = RigidAssembler([a, b, r], voxel=0.5, log=lambda *x: None, effort="fast")
        for x in (a, b):
            x.fields(0.5)
            x.placed = True
        budgets, real = [], RigidAssembler.place_bridging

        def bridging(self, mov, candidates=None, seeds=None):
            budgets.append(candidates)
            return real(self, mov, candidates, seeds)
        with patch.object(RigidAssembler, "place_bridging", bridging):
            res = asm.place(r, bridge=True)
        self.assertEqual(res.get("tie_break"), "bridge")
        self.assertEqual(budgets[0], None)                         # the stored orientation, in full
        screens = [c for c in budgets[1:] if c is not None]
        self.assertTrue(screens and all(c == BRIDGE.bridge_screen_candidates for c in screens))
        self.assertLessEqual(budgets[1:].count(None), BRIDGE.bridge_screen_keep)


class BoxedReadTests(unittest.TestCase):
    def test_reading_only_near_each_body_keeps_every_value_that_counts(self):
        # a body's field is read only within its turned box padded by the band the caller weighs; every
        # distance at or under that band is exact, everything else reads above it
        from p3d.assembly.rigid import Body, RigidAssembler
        a_mesh, cut = box((10, 10, 10)), box((4, 4, 6), origin=(3, 3, 5))
        b_mesh = box((6, 20, 4), origin=(30, 0, 0))
        a = Body("a", a_mesh, cut, solid_pieces=[a_mesh], cutter_pieces=[cut])
        b = Body("b", b_mesh, None, solid_pieces=[b_mesh])
        asm = RigidAssembler([a, b], voxel=0.5, log=lambda *x: None, effort="fast")
        for x in (a, b):
            x.fields(0.5)
            x.placed = True
        b.rotation = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
        b.position = np.array([5.0, -3, 2])
        pts = np.random.default_rng(4).uniform(-30, 60, (20000, 3))
        exact = asm._placed_sdf(pts)
        for below in (-0.5, 0.0, 0.4, 1.5, 6.0):
            got = asm._placed_sdf(pts, below=below)
            weighed = exact <= below
            self.assertTrue(np.array_equal(got[weighed], exact[weighed]))
            self.assertTrue((got[~weighed] > below).all())
            self.assertLess(np.isfinite(got).mean(), 0.5)            # most points are never looked up

    def test_placements_are_the_same_as_reading_every_field_everywhere(self):
        from p3d.assembly.rigid import Body, RigidAssembler

        def run(boxed):
            post, top = box((10, 10, 10)), box((10, 10, 10), origin=(0, 0, 30))
            a = Body("a", post, None, solid_pieces=[post], piece_names=["object 1"])
            b = Body("b", top, None, solid_pieces=[top], piece_names=["object 2"])
            rod = box((20, 3, 3), origin=(40, 0, 0))
            r = Body("r", rod, None, solid_pieces=[rod], piece_names=["object 3"])
            cap = cup()
            c = Body("c", cap, None, solid_pieces=[cap], piece_names=["object 4"])
            asm = RigidAssembler([a, b, r, c], voxel=0.5, log=lambda *x: None, effort="fast")
            for x in (a, b):
                x.fields(0.5)
                x.placed = True
            everywhere = lambda self, p, below: self.sdf_local(p)          # noqa: E731
            with patch.object(Body, "sdf_below", Body.sdf_below if boxed else everywhere):
                res = [asm.place(r, bridge=True), asm.place(c)]
            for x in res:
                x.pop("seconds", None)
                (x.get("search") or {}).pop("seconds_by_stage", None)
            return res, [(x.rotation.copy(), x.position.copy()) for x in (r, c)]
        boxed, everywhere = run(True), run(False)
        self.assertEqual(boxed[0][0].get("tie_break"), "bridge")
        self.assertTrue(same(boxed, everywhere))


class ToolOutputTests(unittest.TestCase):
    def test_output_keeps_a_bounded_head_and_tail(self):
        from p3d.tools import base
        with patch.object(base, "OUTPUT_HEAD", 10), patch.object(base, "OUTPUT_TAIL", 20):
            r = base.run([sys.executable, "-c", "import sys\nfor i in range(5000): print(i)\n"
                                                "sys.stderr.write('done')"])
        self.assertTrue(r.ok)
        self.assertTrue(r.stdout.startswith("0\n1\n2\n3\n4\n"))
        self.assertTrue(r.stdout.endswith("4997\n4998\n4999\n"))
        self.assertIn("characters of output not kept", r.stdout)
        self.assertLess(len(r.stdout), 120)
        self.assertEqual(r.stderr, "done")

    def test_short_output_is_whole(self):
        from p3d.tools import base
        r = base.run([sys.executable, "-c", "print('a' * 5000)"])
        self.assertEqual(r.stdout, "a" * 5000 + "\n")


if __name__ == "__main__":
    unittest.main()
