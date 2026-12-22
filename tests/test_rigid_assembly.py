"""Generic assembly from a saved assembly view: groups, conventions, rigid placement, connectors (synthetic)."""

import unittest
from pathlib import Path

import numpy as np

from p3d.assembly.pipeline import assemble_project
from p3d.assembly.rigid import seat_connectors
from p3d.mesh.inside import InsideTester
from p3d.mesh.sdf import SDF
from p3d.threemf.bambu_project import BambuProject
from tests.helpers import box, centred, cylinder, temp_dir, write_saved_assembly_3mf

I = np.eye(4)


def T(s=1.0, t=(0, 0, 0)):
    m = np.eye(4)
    m[:3, :3] *= s
    m[:3, 3] = t
    return m


def saved_obj(oid, mesh_mm, scale, origin, rest_centre_mm, convention="scaled", comp=I, extra_parts=()):
    """Object whose rest centre (mm) is ``rest_centre_mm``; stored the way Studio stores it."""
    local = centred(mesh_mm)
    local.vertices = local.vertices / scale                                   # source units, scaled back down by the view
    offset = np.asarray(rest_centre_mm, float) / (scale if convention == "scaled" else 1.0)
    return {"id": oid, "parts": [(local, comp, "normal_part"), *extra_parts],
            "saved": T(scale, np.asarray(origin) + offset), "offset": offset}


class SdfTests(unittest.TestCase):
    def test_distances_and_sign_match_exact_tests(self):
        m = box((20, 10, 6))
        s = SDF(m, voxel=0.25)
        q = np.array([[10, 5, 3], [10, 5, 9], [25, 5, 3], [10, 5, 5.9]], float)
        d = s(q)
        self.assertAlmostEqual(d[0], -3.0, delta=0.3)          # centre: 3 mm from the nearest face
        self.assertAlmostEqual(d[1], 3.0, delta=0.3)
        self.assertAlmostEqual(d[2], 5.0, delta=0.3)
        self.assertLess(abs(d[3]), 0.35)
        rng = np.random.default_rng(0)
        pts = rng.uniform(-3, 23, (3000, 3))
        far = np.abs(s(pts)) > 0.5
        self.assertTrue(np.array_equal(s(pts)[far] < 0, InsideTester(m).contains(pts)[far]))
        self.assertTrue(s.closed)

    def test_open_mesh_is_reported(self):
        m = box((10, 10, 10))
        m.faces = m.faces[2:]                                   # remove the top: the flood fill leaks in
        self.assertFalse(SDF(m, voxel=0.5).closed)


class SavedAssemblyTests(unittest.TestCase):
    def build(self, shared_frame_for_c=True):
        base, top = box((20, 20, 10)), box((10, 10, 6))
        plate = box((30, 30, 4))
        nub = box((4, 4, 4))
        objs = [
            # group A (scaled 0.5, arrangement origin gA): base on z 0..10, top on z 10..16
            saved_obj(1, base, 0.5, (300, 0, 0), (0, 0, 5)),
            saved_obj(2, top, 0.5, (300, 0, 0), (0, 0, 13)),
            # group B (unit scale, different origin, own frame): plate + a nub on its side
            saved_obj(3, plate, 1.0, (500, 50, 7), (0, 0, 0), "raw"),
            saved_obj(4, nub, 1.0, (500, 50, 7), (17, 0, 0), "raw"),
            # group C shares group A's frame (a cap resting on the top box) but has its own origin
            saved_obj(5, box((12, 12, 2)), 1.0, (800, -40, 3), (0, 0, 17) if shared_frame_for_c else (40, 0, 0), "raw"),
            saved_obj(6, box((2, 2, 2)), 1.0, (800, -40, 3), (7, 0, 17) if shared_frame_for_c else (47, 0, 0), "raw"),
        ]
        path = temp_dir(self) / "saved.3mf"
        return write_saved_assembly_3mf(path, objs)

    def test_groups_conventions_and_placement(self):
        path = self.build()
        self.assertEqual(len(BambuProject(str(path)).saved_assembly), 6)
        r = assemble_project(str(path), str(path.parent / "out"), log=lambda *a: None, effort="fast")
        self.assertEqual(r["status"], "solved", r.get("failures"))
        groups = {tuple(g["members"]): g for g in r["groups"]}
        self.assertEqual(groups[(1, 2)]["convention"], "scaled")
        self.assertEqual(groups[(3, 4)]["convention"], "raw")
        poses = {int(k): np.array(v) for k, v in r["poses"].items()}
        proj = BambuProject(str(path))
        world = {v.object_id: v.mesh.copy().apply_transform(poses[v.object_id] @ v.component_matrix) for v in proj.volumes}
        # plate found directly under the base, centred by the symmetry prior
        self.assertAlmostEqual(world[3].bounds[1][2], world[1].bounds[0][2], delta=0.6)
        np.testing.assert_allclose(world[3].bounds.mean(0)[:2], world[1].bounds.mean(0)[:2], atol=0.8)
        # the cap group shares the saved frame: kept exactly there
        c = next(g for g in r["groups"] if g["members"] == [5, 6])
        self.assertTrue(c["consistent_with_saved_frame"])
        self.assertAlmostEqual(world[5].bounds[0][2], world[2].bounds[1][2], delta=0.05)
        self.assertTrue(r["preview"]["mesh_members_byte_identical"])

    def test_group_not_in_saved_frame_is_moved_and_reported(self):
        path = self.build(shared_frame_for_c=False)      # cap group saved 40 mm to the side: must be moved
        r = assemble_project(str(path), str(path.parent / "out"), log=lambda *a: None, effort="fast")
        c = next(g for g in r["groups"] if g["members"] == [5, 6])
        self.assertFalse(c["consistent_with_saved_frame"])
        self.assertTrue(r["validation"]["connected"])


class SharedFrameTests(unittest.TestCase):
    """Saved frames of separate imports that are one scene frame (the colours of a figure, each exported apart)."""

    def decode(self, objs):
        from p3d.assembly.saved import decode_saved_groups
        path = write_saved_assembly_3mf(temp_dir(self) / "frames.3mf", objs)
        proj = BambuProject(str(path))
        return decode_saved_groups(proj, {v.object_id: [(v.mesh, v.component_matrix)] for v in proj.volumes})

    def scene(self, middle):
        # import 1: two blocks 10 mm apart; import 2 (another arrangement origin): what lies between them
        return [saved_obj(1, box((10, 10, 10)), 1.0, (300, 0, 0), (5, 5, 5), "raw"),
                saved_obj(2, box((10, 10, 10)), 1.0, (300, 0, 0), (25, 5, 5), "raw"),
                saved_obj(3, middle, 1.0, (700, 0, 0), (15, 5, 5), "raw")]

    def test_frames_that_knit_into_one_whole_are_joined(self):
        groups, report = self.decode(self.scene(box((10, 10, 10))))       # the missing middle block
        self.assertEqual([g.members for g in groups], [[1, 2, 3]])
        self.assertEqual(report["shared_frame"][0]["joined"][0]["members"], [3])

    def test_a_frame_touching_one_piece_keeps_its_own_origin(self):
        objs = self.scene(box((10, 10, 10)))[:1] + [saved_obj(2, box((10, 10, 10)), 1.0, (300, 0, 0), (45, 5, 5),
                                                                "raw")] + self.scene(box((10, 10, 10)))[2:]
        groups, report = self.decode(objs)                                # block 2 is far away: knits one piece
        self.assertNotIn("shared_frame", report)
        self.assertIn([3], [g.members for g in groups])

    def test_a_small_import_centred_like_the_frame_is_not_trusted_there(self):
        # Studio centred both imports on their bounding boxes: the middle block's origin is its own centre, which
        # need not be the centre of the whole scene (a base's wisps are not at the figure's waist)
        objs = [saved_obj(1, box((10, 10, 10)), 1.0, (300, 0, 0), (-10, 0, 0), "raw"),
                saved_obj(2, box((10, 10, 10)), 1.0, (300, 0, 0), (10, 0, 0), "raw"),
                saved_obj(3, box((5, 10, 10)), 1.0, (700, 0, 0), (-2.5, 0, 0), "raw"),
                saved_obj(4, box((5, 10, 10)), 1.0, (700, 0, 0), (2.5, 0, 0), "raw")]
        groups, report = self.decode(objs)
        self.assertNotIn("shared_frame", report)
        self.assertIn([3, 4], [g.members for g in groups])
        objs[2:] = [saved_obj(3, box((5, 10, 10)), 1.0, (700, 0, 0), (2.5, 5, 5), "raw"),     # an uncentred import
                    saved_obj(4, box((5, 10, 10)), 1.0, (700, 0, 0), (7.5, 5, 5), "raw")]
        objs[:2] = [saved_obj(1, box((10, 10, 10)), 1.0, (300, 0, 0), (-5, 5, 5), "raw"),
                    saved_obj(2, box((10, 10, 10)), 1.0, (300, 0, 0), (15, 5, 5), "raw")]
        groups, report = self.decode(objs)
        self.assertEqual([g.members for g in groups], [[1, 2, 3, 4]])

    def test_frames_knitting_apart_from_the_largest_one_are_joined_too(self):
        far = [saved_obj(10 + k, box((10, 10, 10)), 1.0, (900, 0, 0), (200 + 30 * k, 0, 0), "raw") for k in range(4)]
        groups, report = self.decode(far + self.scene(box((10, 10, 10))))   # 4 unrelated blocks: the largest frame
        self.assertIn([1, 2, 3], [g.members for g in groups])
        self.assertEqual(report["shared_frame"][0]["base"], [1, 2])

    def test_a_join_whose_overlap_cannot_be_measured_is_refused(self):
        open_middle = box((10, 10, 10))
        open_middle.faces = open_middle.faces[2:]                         # a hole: its field is unsigned
        groups, report = self.decode(self.scene(open_middle))
        self.assertNotIn("shared_frame", report)

    def test_overlap_between_joined_imports_is_reported_for_judgment(self):
        path = write_saved_assembly_3mf(temp_dir(self) / "joined.3mf", self.scene(box((12, 10, 10))))
        r = assemble_project(str(path), str(path.parent / "out"), log=lambda *a: None, effort="fast")
        self.assertIn("shared_frame", r["decode"])                       # the middle block bites 1 mm into each
        self.assertEqual(r["status"], "needs_judgment")
        item = next(j for j in r["judgment_items"] if "imports joined into one frame" in j)
        self.assertRegex(item, r"import \d+ \[[^]]+\] / .* import \d+ \[[^]]+\]")   # each import names its parts
        path = write_saved_assembly_3mf(temp_dir(self) / "flush.3mf", self.scene(box((10, 10, 10))))
        r = assemble_project(str(path), str(path.parent / "out"), log=lambda *a: None, effort="fast")
        self.assertFalse(any("imports joined" in j for j in r["judgment_items"]))

    def test_a_negative_volume_reaching_into_the_other_import_keeps_them_apart(self):
        from p3d.assembly.saved import decode_saved_groups
        path = write_saved_assembly_3mf(temp_dir(self) / "cut.3mf", self.scene(box((10, 10, 10))))
        proj = BambuProject(str(path))
        meshes = {v.object_id: [(v.mesh, v.component_matrix)] for v in proj.volumes}
        m, c = meshes[1][0]
        lo, hi = m.bounds
        reach = box((4, 4, 4), origin=(hi[0] - 1, (lo[1] + hi[1]) / 2 - 2, (lo[2] + hi[2]) / 2 - 2))
        groups, report = decode_saved_groups(proj, meshes, {1: [(reach, c)]})     # 3 mm into the middle block
        self.assertNotIn("shared_frame", report)                          # one body would cut the other import
        inner = box((2, 2, 2), origin=(lo[0] + 4, lo[1] + 4, lo[2] + 4))
        groups, report = decode_saved_groups(proj, meshes, {1: [(inner, c)]})     # a cavity of its own
        self.assertIn("shared_frame", report)

    def test_a_frame_running_through_the_other_is_not_joined(self):
        groups, report = self.decode(self.scene(box((30, 4, 4))))         # a bar through both blocks
        self.assertNotIn("shared_frame", report)
        self.assertIn([1, 2], [g.members for g in groups])

    def test_an_import_with_no_offset_joins_where_it_knits_the_frame(self):
        # the middle block's offset was left at zero (centred on its own origin), and that origin is the scene's
        objs = [saved_obj(1, box((4, 10, 10)), 1.0, (300, 0, 0), (-7, 0, 0), "raw"),
                saved_obj(2, box((4, 10, 10)), 1.0, (300, 0, 0), (7, 0, 0), "raw"),
                saved_obj(3, box((10, 10, 10)), 1.0, (700, 0, 0), (0, 0, 0), "raw")]
        groups, report = self.decode(objs)
        self.assertEqual([g.members for g in groups], [[1, 2, 3]])
        self.assertEqual(report["shared_frame"][0]["joined"][0]["members"], [3])
        # touching one block only, or running through both (parked at the origin): it stays unanchored
        for third in (saved_obj(3, box((10, 10, 10)), 1.0, (700, 0, 0), (0, 0, 0), "raw"),
                      saved_obj(3, box((30, 4, 4)), 1.0, (700, 0, 0), (0, 0, 0), "raw")):
            far = [objs[0], saved_obj(2, box((4, 10, 10)), 1.0, (300, 0, 0), (40, 0, 0), "raw")] \
                if third["parts"][0][0].extents[0] < 20 else objs[:2]
            groups, report = self.decode(far + [third])
            self.assertNotIn("shared_frame", report)
            self.assertEqual(next(g for g in groups if g.members == [3]).convention, "unanchored")

    def test_an_import_off_its_own_centre_does_not_join_a_frame_centred_on_every_axis(self):
        # the frame's import was centred on its box on every axis; the other import's box is not centred (a middle
        # block and one laid out 40 mm aside, as a print layout puts a file's pieces), so its piece meeting the
        # frame's centre is a coincidence of two origins, not one scene
        objs = [saved_obj(1, box((10, 10, 10)), 1.0, (300, 0, 0), (-10, 0, 0), "raw"),
                saved_obj(2, box((10, 10, 10)), 1.0, (300, 0, 0), (10, 0, 0), "raw"),
                saved_obj(3, box((10, 10, 10)), 1.0, (700, 0, 0), (0, 0, 1e-4), "raw"),      # an offset, not none
                saved_obj(4, box((10, 10, 10)), 1.0, (700, 0, 0), (40, 0, 0), "raw")]
        groups, report = self.decode(objs)
        self.assertNotIn("shared_frame", report)
        self.assertEqual(sorted(g.members for g in groups), [[1, 2], [3, 4]])

    def test_an_import_with_no_offset_biting_into_the_frame_at_its_centre_is_parked_there(self):
        # no offset puts the block at its own origin, the frame's centre too: flush there it knits the frame (see
        # above), but biting 1 mm into both blocks it was parked on the frame's spot, not placed in its scene
        objs = [saved_obj(1, box((4, 10, 10)), 1.0, (300, 0, 0), (-7, 0, 0), "raw"),
                saved_obj(2, box((4, 10, 10)), 1.0, (300, 0, 0), (7, 0, 0), "raw"),
                saved_obj(3, box((12, 10, 10)), 1.0, (700, 0, 0), (0, 0, 0), "raw")]
        groups, report = self.decode(objs)
        self.assertNotIn("shared_frame", report)
        self.assertEqual(next(g for g in groups if g.members == [3]).convention, "unanchored")

    def test_a_single_import_in_source_units_joins_by_its_scaled_offset(self):
        # the middle block was scaled by 0.5 after import: its offset is in source units, so the raw reading
        # puts it 15 mm off; the scaled reading knits the frame
        objs = self.scene(box((10, 10, 10)))[:2] + [saved_obj(3, box((10, 10, 10)), 0.5, (700, 0, 0), (15, 5, 5))]
        groups, report = self.decode(objs)
        self.assertEqual([g.members for g in groups], [[1, 2, 3]])
        np.testing.assert_allclose(groups[0].poses[3][:3, 3], [15, 5, 5], atol=1e-6)
        # the same scale with the offset in assembly units: the raw reading knits, and is kept
        objs[2] = saved_obj(3, box((10, 10, 10)), 0.5, (700, 0, 0), (15, 5, 5), "raw")
        groups, report = self.decode(objs)
        self.assertEqual([g.members for g in groups], [[1, 2, 3]])
        np.testing.assert_allclose(groups[0].poses[3][:3, 3], [15, 5, 5], atol=1e-6)

    def test_a_single_whose_raw_pose_swallows_the_frame_takes_its_scaled_pose(self):
        # read raw, the scaled bar runs through both blocks (their volumes inside it, their faces on its own, so its
        # surface overlap is small); read scaled, it lies beside them, sunk 2 mm. Only the volume shows the raw
        # pose is the wrong one, as the join that follows measures it
        objs = [saved_obj(1, box((10, 10, 10)), 1.0, (300, 0, 0), (-16, 10, 0), "raw"),
                saved_obj(2, box((10, 10, 10)), 1.0, (300, 0, 0), (-16, -10, 0), "raw"),
                saved_obj(3, box((10, 30, 10)), 0.5, (700, 0, 0), (-8, 0, 0))]
        groups, report = self.decode(objs)
        self.assertEqual(report["single_pose"][0]["pose"], "scaled")
        self.assertEqual([g.members for g in groups], [[1, 2, 3]])

    def test_coincident_imports_are_not_joined(self):
        # the second import holds the middle block and a copy of block 1 exactly where block 1 is: every surface
        # sample of either copy lies on the other's surface, but their volumes are one
        objs = self.scene(box((10, 10, 10))) + [saved_obj(4, box((10, 10, 10)), 1.0, (700, 0, 0), (5, 5, 5), "raw")]
        groups, report = self.decode(objs)
        self.assertNotIn("shared_frame", report)

    def test_a_negative_volume_enclosed_in_the_other_import_keeps_them_apart(self):
        from p3d.assembly.saved import decode_saved_groups
        path = write_saved_assembly_3mf(temp_dir(self) / "cut.3mf", self.scene(box((10, 10, 10))))
        proj = BambuProject(str(path))
        meshes = {v.object_id: [(v.mesh, v.component_matrix)] for v in proj.volumes}
        m, c = meshes[1][0]
        lo, hi = m.bounds
        hidden = box((2, 2, 2), origin=(hi[0] + 4, (lo[1] + hi[1]) / 2 - 1, (lo[2] + hi[2]) / 2 - 1))
        groups, report = decode_saved_groups(proj, meshes, {1: [(hidden, c)]})    # inside the middle block
        self.assertNotIn("shared_frame", report)                          # one body would hollow the other import

    def test_a_joined_frame_whose_imports_come_apart_is_reported_for_judgment(self):
        from unittest import mock
        path = write_saved_assembly_3mf(temp_dir(self) / "apart.3mf", self.scene(box((10, 10, 10))))

        def lift(g, *a):                       # a cut-connector registration moving the middle block off its partners
            if 3 in g.members:
                g.poses[3] = T(t=(0, 0, 30)) @ g.poses[3]
        with mock.patch("p3d.assembly.grouped._register_cut_pieces", side_effect=lift):
            r = assemble_project(str(path), str(path.parent / "out"), log=lambda *a: None, effort="fast")
        # the placement reports it; the graph, which keeps the saved frame without that move, audits its own
        # poses (the imports touch there) and is kept
        self.assertEqual(r["placement"]["status"], "needs_judgment")
        self.assertTrue(any("do not touch" in j for j in r["placement"]["judgment_items"]))
        self.assertEqual((r["method"], r["status"]), ("assembly graph", "solved"))


class ImportPieceTests(unittest.TestCase):
    def test_pieces_of_one_import_moved_apart_in_the_assembly_view_share_its_frame(self):
        # pieces 1-3 of "Fixture.stl" key apart (piece 3 was moved in the assembly view) but their offsets are places
        # in one import frame; a turned piece, a piece with no offset and another import's piece stay apart
        from p3d.assembly.saved import _join_imports
        turned = np.eye(4)
        turned[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]

        def at(x, offset, T=np.eye(4)):
            M = T.copy()
            M[:3, 3] = (x, 0, 0)
            return M, np.array(offset, float)
        saved = {1: at(100, (0, 0, 0.5)), 2: at(110, (10, 0, 0.5)), 3: at(300, (5, 5, 5)), 4: at(400, (1, 1, 1), turned),
                 5: at(500, (0, 0, 0)), 6: at(600, (2, 2, 2)), 7: at(700, (3, 3, 3)), 8: at(800, (4, 4, 4))}
        names = {1: "Fixture.stl_1", 2: "Fixture.stl_2_A", 3: "Fixture.stl_3", 4: "Fixture.stl_4", 5: "Fixture.stl_5",
                 6: "Mug.stl_1", 7: "Bracket_1", 8: "Bracket_2"}      # no file name: not known to be one import
        report = {}
        got = _join_imports([[1, 2], [3], [4], [5], [6], [7], [8]], saved, names, report)
        self.assertEqual(sorted(got), [[1, 2, 3], [4], [5], [6], [7], [8]])
        self.assertEqual(report["import_joined"], [[1, 2, 3]])
        from p3d.assembly.saved import IMPORT_PIECE
        self.assertEqual([IMPORT_PIECE.match(n).group(1) for n in ("scene.glb_1", "Scene.GLTF_2_B", "a.obj_3")],
                         ["scene.glb", "Scene.GLTF", "a.obj"])
        # the split model imported twice: two piece sets share the file name, so neither is joined
        saved.update({9: at(900, (0, 0, 0.5)), 10: at(910, (10, 0, 0.5))})
        names.update({9: "Fixture.stl_1", 10: "Fixture.stl_2_A"})
        got = _join_imports([[1, 2], [3], [9], [10]], saved, names, {})
        self.assertEqual(sorted(got), [[1, 2], [3], [9], [10]])


class BridgeTests(unittest.TestCase):
    def test_unplaced_rod_joins_the_floating_piece_and_shares_no_group(self):
        objs = [
            # one saved frame, two pieces with a 21 mm gap between them (a body and a floating handle)
            saved_obj(1, box((20, 20, 10)), 1.0, (300, 0, 0), (0, 0, 5), "raw"),
            saved_obj(2, box((4, 4, 6)), 1.0, (300, 0, 0), (0, 0, 34), "raw"),
            # no saved place (zero offset), parked on the same spot: not a group of their own
            saved_obj(3, box((3, 3, 20.4)), 1.0, (500, 0, 0), (0, 0, 0), "raw"),
            saved_obj(4, box((8, 8, 8)), 1.0, (500, 0, 0), (0, 0, 0), "raw"),
        ]
        path = write_saved_assembly_3mf(temp_dir(self) / "bridge.3mf", objs)
        r = assemble_project(str(path), str(path.parent / "out"), log=lambda *a: None, effort="fast")
        self.assertNotIn([3, 4], [g["members"] for g in r["groups"]])
        poses = {int(k): np.array(v) for k, v in r["poses"].items()}
        world = {v.object_id: v.mesh.copy().apply_transform(poses[v.object_id] @ v.component_matrix)
                 for v in BambuProject(str(path)).volumes}
        lo, hi = world[3].bounds
        self.assertAlmostEqual(lo[2], 10.0, delta=0.5)               # stands on the body ...
        self.assertAlmostEqual(hi[2], 31.0, delta=0.5)               # ... and reaches the handle
        self.assertLess(float(np.abs((lo + hi)[:2] / 2).max()), 1.5)  # under it
        rod = next(g for g in r["groups"] if g["members"] == [3])
        self.assertEqual(rod.get("tie_break"), "bridge")

    def test_parallel_candidate_batches_build_each_piece_field_once(self):
        # the bridge search scores candidate batches on several threads; a piece's field (its build is the
        # search's peak memory on a large figure) must be built once, not once per thread at the same time
        import threading
        import time
        from unittest.mock import patch
        from p3d.assembly import rigid
        objs = [
            saved_obj(1, box((20, 20, 10)), 1.0, (300, 0, 0), (0, 0, 5), "raw"),
            saved_obj(2, box((4, 4, 6)), 1.0, (300, 0, 0), (0, 0, 34), "raw"),
            saved_obj(3, box((3, 3, 20.4)), 1.0, (500, 0, 0), (0, 0, 0), "raw"),
            saved_obj(4, box((8, 8, 8)), 1.0, (500, 0, 0), (0, 0, 0), "raw"),
        ]
        path = write_saved_assembly_3mf(temp_dir(self) / "bridge.3mf", objs)
        builds, lock, bridging = [], threading.Lock(), threading.local()

        class SlowSDF(SDF):
            def __init__(self, mesh, *a, **k):
                if getattr(bridging, "call", None) is not None:
                    time.sleep(0.05)                       # widen the window concurrent builds would share
                    with lock:
                        builds.append((bridging.call, np.round(mesh.vertices, 3).tobytes()))
                super().__init__(mesh, *a, **k)

        real, real_pmap, calls = rigid.RigidAssembler.place_bridging, rigid.pmap, iter(range(10 ** 6))

        def spy(self, mov, *budget):
            bridging.call = next(calls)
            try:
                return real(self, mov, *budget)
            finally:
                bridging.call = None

        def pmap(fn, items):                               # pool threads see the calling search's id
            call = getattr(bridging, "call", None)

            def run(x):
                bridging.call = call
                try:
                    return fn(x)
                finally:
                    bridging.call = None
            return real_pmap(run, items)
        with patch.object(rigid, "SDF", SlowSDF), patch.object(rigid.RigidAssembler, "place_bridging", spy), \
                patch.object(rigid, "pmap", pmap):
            r = assemble_project(str(path), str(path.parent / "out"), log=lambda *a: None, effort="fast")
        self.assertEqual(next(g for g in r["groups"] if g["members"] == [3]).get("tie_break"), "bridge")
        self.assertTrue(builds)
        self.assertEqual(len(builds), len(set(builds)))


class ConnectorTests(unittest.TestCase):
    def test_pin_is_rotated_into_a_matching_hole(self):
        hole = cylinder(5.0, 10.0, axis=1)                     # cutter along Y, centred at (10, 0, 0)
        hole.vertices = hole.vertices + [10, 0, 0]
        pin = cylinder(4.9, 9.8, axis=2)                      # same primitive lying along Z
        big = cylinder(6.0, 12.0, axis=1)
        holes = [{"centre": np.array([10.0, 0, 0]), "extents": hole.extents, "mesh": hole, "rotation": None}]
        out = seat_connectors(holes, {"pin": pin, "big": big})
        self.assertIn("pin", out)
        self.assertNotIn("big", out)
        seated = (pin.vertices - out["pin"]["centre"]) @ out["pin"]["rotation"].T + out["pin"]["hole_centre"]
        self.assertLess(np.abs(seated[:, 1]).max(), 4.95)       # now along Y, inside the 10 mm cutter length
        self.assertLessEqual(out["pin"]["max_protrusion_mm"], 0.1)


class BridgeContactTests(unittest.TestCase):
    def test_a_piece_on_a_cavity_wall_touches_its_owner(self):
        from p3d.assembly.rigid import _piece_touch, area_samples
        shell, hollow = box((200, 200, 40)), box((180, 180, 30), origin=(10, 10, 5))
        crumb = box((0.5, 0.5, 0.5), origin=(100, 100, 5))            # rests on the hollow's floor
        big = {"mesh": shell, "cavities": [hollow], "pose": np.eye(4), "pts": area_samples(shell, 60, seed=1)}
        small = {"mesh": crumb, "cavities": [], "pose": np.eye(4), "pts": area_samples(crumb, 60, seed=2)}
        self.assertTrue(_piece_touch(big, small))

    def test_a_thin_feature_of_the_smaller_piece_is_not_left_to_samples(self):
        from p3d.assembly.rigid import _piece_touch, area_samples
        from p3d.mesh.model import Mesh
        slab = box((300, 300, 20))
        plate = box((100, 100, 10), origin=(100, 100, 23))                         # 3 mm above the slab ...
        spike = box((0.1, 0.1, 2.5), origin=(150, 150, 20.8))                      # ... but its spike, 0.8 mm
        piece = Mesh.concatenate([plate, spike])
        big = {"mesh": slab, "cavities": [], "pose": np.eye(4), "pts": area_samples(slab, 20000, seed=3)}
        small = {"mesh": piece, "cavities": [], "pose": np.eye(4), "pts": area_samples(piece, 20000, seed=3)}
        self.assertTrue(_piece_touch(big, small))
        far = {**small, "mesh": plate, "pts": area_samples(plate, 20000, seed=3)}
        self.assertFalse(_piece_touch(big, far))

    def test_two_shells_in_one_volume_are_two_bridge_pieces(self):
        from p3d.assembly.rigid import Body, bridge_pieces
        from p3d.mesh.model import Mesh
        both = Mesh.concatenate([box((10, 10, 10)), box((10, 10, 10), origin=(30, 0, 0))])
        b = Body("b", both, None, solid_pieces=[both], piece_names=["object 1"])
        self.assertEqual([lab for lab, *_ in bridge_pieces(b)], ["object 1.0", "object 1.1"])

    def test_a_pair_is_dropped_only_on_a_proven_gap(self):
        from p3d.assembly.rigid import _gap_exceeds
        slab, stub = box((200, 200, 5)), box((1, 1, 1), origin=(100, 100, 7))   # 2 mm over the slab
        big = [{"mesh": slab, "pose": np.eye(4), "cavities": []}]
        small = [{"mesh": stub, "pose": np.eye(4), "cavities": []}]
        self.assertFalse(_gap_exceeds(small, big, 3.0))
        self.assertTrue(_gap_exceeds(small, big, 1.5))

    def test_a_bridge_end_in_a_socket_measures_the_socket_wall(self):
        from p3d.assembly.contact import material_distance
        host, socket = box((20, 20, 20)), box((6, 6, 8), origin=(7, 7, 13))     # open at the top
        d = material_distance(np.array([[10.0, 7.3, 16.0]]), host, [socket])      # 0.3 mm from a socket wall
        self.assertAlmostEqual(float(d[0]), 0.3, places=6)


    def test_a_removed_nearest_face_does_not_hide_the_one_beside_it(self):
        from p3d.assembly.contact import material_distance
        host, socket = box((20, 20, 20)), box((10, 10, 11), origin=(5, 5, 10))    # removes the top face's middle
        d = material_distance(np.array([[10.0, 5.3, 20.2]]), host, [socket], cap=0.5)
        self.assertAlmostEqual(float(d[0]), float(np.hypot(0.3, 0.2)), delta=0.5 / 24)  # the top face at y = 5

    def test_a_clipped_search_builds_its_candidates_in_bounded_chunks(self):
        from unittest.mock import patch
        from p3d.assembly import contact
        from p3d.mesh import distance
        from p3d.mesh.distance import surface_index
        idx = surface_index(cylinder(5.0, 10.0, n=400))                               # a dense tessellation
        keep = lambda x: (x[:, 0] < -1.0) & (x[:, 2] > 2.0)  # noqa: E731              # most of the surface clipped
        q = np.array([[0.0, 5.5, 5.5], [4.0, 4.0, 4.0], [-5.2, 0.3, 0.0]])
        real, sizes = distance.closest_on_triangles, []

        def spy(p, a, b, c):
            sizes.append(len(a))
            return real(p, a, b, c)
        with patch.object(distance, "closest_on_triangles", spy):
            got = [contact._clipped_nearest(p, idx, keep, 8.0) for p in q]
        self.assertLessEqual(max(sizes), contact.CLIP_FACES)
        self.assertGreater(len(sizes), len(q))                                          # more faces than one chunk
        with patch.object(contact, "CLIP_FACES", 10 ** 9):                              # all faces at once
            whole = [contact._clipped_nearest(p, idx, keep, 8.0) for p in q]
        self.assertEqual(got, whole)
        self.assertTrue(all(np.isfinite(got)))

    def test_a_gap_proof_covers_the_small_sides_cavity_walls(self):
        from p3d.assembly.rigid import _gap_exceeds
        host, void = box((10, 10, 10)), box((6, 6, 8), origin=(2, 2, 1))           # an enclosed cavity
        pin = box((1, 1, 1), origin=(2.5, 4.5, 4.5))                                # 0.5 mm from its wall
        small = [{"mesh": host, "pose": np.eye(4), "cavities": [void]}]
        big = [{"mesh": pin, "pose": np.eye(4), "cavities": []}]
        self.assertFalse(_gap_exceeds(small, big, 1.0))
        self.assertTrue(_gap_exceeds([{**small[0], "cavities": []}], big, 1.0))     # the shell alone is 2.5 mm off

    def test_a_hollow_ended_rods_contact_cloud_holds_its_socket_walls(self):
        from p3d.assembly.rigid import Body
        rod, socket = box((4, 4, 40)), box((2, 2, 6), origin=(1, 1, -1))           # open at the bottom end
        b = Body("b", rod, socket, solid_pieces=[rod], cutter_pieces=[socket])
        pts = b.boundary_samples(3000, seed=1)
        on_wall = (np.abs(pts[:, 0] - 1) < 1e-6) & (pts[:, 2] > 0.1) & (pts[:, 2] < 4.9)
        self.assertGreater(int(on_wall.sum()), 5)
        plain = Body("p", rod, None, solid_pieces=[rod])
        np.testing.assert_array_equal(plain.boundary_samples(500, seed=1), plain.samples(500, seed=1))

    def test_body_fields_keep_an_insert_seated_in_another_objects_socket(self):
        from p3d.assembly.grouped import ExactField
        from p3d.assembly.rigid import Body
        from p3d.mesh.model import Mesh
        host, socket = box((20, 20, 20)), box((6, 6, 8), origin=(7, 7, 12.5))
        insert = box((4, 4, 8), origin=(8, 8, 12.5))                                   # 1 mm clear of the walls
        a = Body("a", Mesh.concatenate([host, insert]), socket, solid_pieces=[host, insert], cutter_pieces=[socket],
                 piece_names=["object 1", "object 2"], piece_cutters=[[0], []])
        a.fields(0.25)
        centre = np.array([[10.0, 10, 16]])
        self.assertLess(float(a.sdf_local(centre)[0]), -1.0)                          # inside the insert
        self.assertGreater(float(a.sdf_local(np.array([[7.5, 10, 16]]))[0]), 0.0)     # the gap is still open
        pts = a.samples(4000, seed=3)
        on_insert = np.all((pts >= [8, 8, 12.5]) & (pts <= [12, 12, 20.5]), axis=1)
        self.assertGreater(int(on_insert.sum()), 20)                                  # its surface is kept
        self.assertLess(float(ExactField().signed(centre, a, 3.0)[0]), -1.0)
        self.assertEqual(a._shielded(), {(): [1]})
        # overlap-only callers: every point that can be negative (in the host, the insert or the socket) keeps the
        # full call's value, every other one is +band and never negative in the full call
        q = np.random.default_rng(5).random((3000, 3)) * 26 - 3
        full = ExactField().signed(q, a, 3.0)
        part = ExactField().signed(q, a, 3.0, inside_only=True)
        moved = part != full
        self.assertTrue((full < 0).any() and moved.any())
        np.testing.assert_array_equal(part[full < 0], full[full < 0])
        self.assertTrue(np.all(part[moved] == 3.0) and np.all(full[moved] >= 0))

    def test_cut_pieces_whose_connector_mouths_only_meet_are_not_shielded(self):
        from p3d.assembly.rigid import Body
        from p3d.mesh.model import Mesh
        lower, upper = box((20, 20, 10)), box((20, 20, 10), origin=(0, 0, 10))
        hole_b, hole_a = box((4, 4, 3), origin=(8, 8, 7)), box((4, 4, 3), origin=(8, 8, 10))   # flush on z = 10
        b = Body("b", Mesh.concatenate([lower, upper]), Mesh.concatenate([hole_b, hole_a]),
                 solid_pieces=[lower, upper], cutter_pieces=[hole_b, hole_a], piece_cutters=[[0], [1]])
        self.assertEqual(b._shielded(), {})       # the body-wide subtraction keeps deciding the shared cut face

    def test_a_twin_cutter_the_piece_already_has_does_not_shield_it(self):
        from p3d.assembly.rigid import Body
        from p3d.mesh.model import Mesh
        lower, upper = box((20, 20, 10)), box((20, 20, 10), origin=(0, 0, 10))
        plug = box((4, 4, 6), origin=(8, 8, 7))                                     # spans the cut, in each piece
        b = Body("b", Mesh.concatenate([lower, upper]), Mesh.concatenate([plug, plug]),
                 solid_pieces=[lower, upper], cutter_pieces=[plug, plug.copy()], piece_cutters=[[0], [1]])
        self.assertEqual(b._shielded(), {})       # each piece's own cutter removes what the other's would

    def test_a_bridge_may_not_swallow_a_third_piece_along_its_middle(self):
        from p3d.assembly.rigid import Body, RigidAssembler
        from p3d.mesh.model import Mesh
        post, slab = box((10, 10, 10)), box((60, 60, 10), origin=(-25, -25, 60))
        crumb = box((1, 1, 1), origin=(4.5, 4.5, 34.5))                              # in the gap, on the rod's line
        a = Body("a", post, None, solid_pieces=[post], piece_names=["object 1"])
        b = Body("b", Mesh.concatenate([slab, crumb]), None, solid_pieces=[slab, crumb],
                 piece_names=["object 2", "object 3"])                                # too few samples to repel it
        rod = box((10, 10, 50), origin=(50, 0, 0))
        r = Body("r", rod, None, solid_pieces=[rod], piece_names=["object 4"])
        asm = RigidAssembler([a, b, r], voxel=0.5, log=lambda *x: None)
        for x in (a, b, r):
            x.fields(0.5)
        a.placed = b.placed = True
        res = asm.place_bridging(r)
        if res is not None:
            self.assertGreater(float(r.sdf_local(np.array([[5.0, 5, 35]]) - r.position)[0]), 0.0)

    def test_two_shells_at_opposite_ends_are_not_a_bridge(self):
        from p3d.assembly.rigid import Body, RigidAssembler
        from p3d.mesh.model import Mesh
        a = Body("a", box((4, 4, 10)), None, solid_pieces=[box((4, 4, 10))], piece_names=["object 1"])
        top = box((4, 4, 10), origin=(0, 0, 40))
        b = Body("b", top, None, solid_pieces=[top], piece_names=["object 2"])
        ends = Mesh.concatenate([box((4, 4, 4), origin=(50, 0, 10)), box((4, 4, 4), origin=(50, 0, 36))])
        r = Body("r", ends, None, solid_pieces=[ends], piece_names=["object 3"])   # nothing between its ends
        asm = RigidAssembler([a, b, r], voxel=0.5, log=lambda *x: None)
        for x in (a, b, r):
            x.fields(0.5)
        a.placed = b.placed = True
        self.assertIsNone(asm.place_bridging(r))

    def test_a_cutter_does_not_cut_another_objects_insert(self):
        from p3d.assembly.rigid import Body, RigidAssembler, bridge_pieces
        host, socket = box((20, 20, 20)), box((6, 6, 8), origin=(7, 7, 12.5))
        insert = box((6, 6, 8), origin=(7, 7, 12.5))                                   # seated in the socket
        a = Body("a", host, socket, solid_pieces=[host, insert], cutter_pieces=[socket],
                 piece_names=["object 1", "object 2"], piece_cutters=[[0], []])
        self.assertEqual([len(c) for _, _, c in bridge_pieces(a)], [1, 0])
        asm = RigidAssembler([a], log=lambda *x: None)
        a.fields(0.5)
        a.placed = True
        comps = asm._components()
        self.assertEqual(sorted(p["body"] for c in comps for p in c["pieces"]), ["object 1", "object 2"])

    def test_a_rod_its_own_cutter_bisects_is_not_a_bridge(self):
        from p3d.assembly.rigid import Body, RigidAssembler
        a = Body("a", box((4, 4, 10)), None, solid_pieces=[box((4, 4, 10))], piece_names=["object 1"])
        top = box((4, 4, 10), origin=(0, 0, 40))
        b = Body("b", top, None, solid_pieces=[top], piece_names=["object 2"])
        rod, slab = box((4, 4, 30), origin=(50, 0, 10)), box((6, 6, 2), origin=(49, -1, 24))   # cut in two
        for cut in (None, slab):                                                   # the uncut rod bridges
            r = Body("r", rod, cut, solid_pieces=[rod], cutter_pieces=[] if cut is None else [cut],
                     piece_names=["object 3"])
            asm = RigidAssembler([a, b, r], voxel=0.5, log=lambda *x: None)
            for x in (a, b, r):
                x.fields(0.5)
            a.placed = b.placed = True
            self.assertEqual(asm.place_bridging(r) is None, cut is not None)

    def test_a_cutter_engulfing_a_thin_insert_reaches_it(self):
        from p3d.assembly.rigid import Body
        host, socket = box((20, 20, 20)), box((6, 6, 8), origin=(7, 7, 12.5))
        plate = box((4, 4, 0.5), origin=(8, 8, 15))                                   # thinner than 2 x depth
        a = Body("a", host, socket, solid_pieces=[host, plate], cutter_pieces=[socket],
                 piece_names=["object 1", "object 2"], piece_cutters=[[0], []])
        self.assertEqual(a._shielded(), {(): [1]})

    def test_an_inserts_own_cavity_walls_bound_material_inside_the_hosts_socket(self):
        from p3d.assembly.rigid import Body
        host, socket = box((20, 20, 20)), box((6, 6, 8), origin=(7, 7, 12.5))
        insert, cavity = box((6, 6, 8), origin=(7, 7, 12.5)), box((2, 2, 4), origin=(9, 9, 14.5))
        a = Body("a", host, socket, solid_pieces=[host, insert], cutter_pieces=[socket, cavity],
                 piece_names=["object 1", "object 2"], piece_cutters=[[0], [1]])
        pts = a.boundary_samples(2000)
        lo, hi = cavity.bounds
        inside = np.all((pts >= lo - 1e-6) & (pts <= hi + 1e-6), axis=1)
        self.assertTrue(inside.any())                    # the cavity's walls are sampled


    def test_long_diagonal_volumes_crossing_locally_reach_each_other(self):
        from p3d.assembly.rigid import _reaches

        def rod(angle, z=0.0):                     # 200 mm long, 1.5 mm thick, turned about z
            c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
            return box((200, 1.5, 1.5), origin=(-100, -0.75, z)).copy().apply_transform(
                np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]))
        # the overlap is a few mm^3 of a common box of 30,000: found by subdivision, not left to samples
        self.assertTrue(_reaches(rod(-45), rod(45), [], {}))
        self.assertFalse(_reaches(rod(-45, z=1.5), rod(45), [], {}))                 # stacked: a shared face
        self.assertFalse(_reaches(rod(-45, z=1.3), rod(45), [], {}))                 # a 0.2 mm sliver
        self.assertFalse(_reaches(rod(-45), rod(45), [rod(-45)], {}))                # its own twin cutter

    def test_a_slit_thinner_than_the_coarse_grid_still_cuts_a_rod(self):
        from p3d.assembly.rigid import _material_reach
        rod = box((10, 10, 100))                   # about 0.4 mm cells; the slit lies between two cell-centre planes
        slit = box((12, 12, 0.3), origin=(-1, -1, 50.05))
        reach = _material_reach([(rod, [slit])], np.array([0.0, 0, 1]))
        self.assertEqual(len(reach), 2)
        self.assertFalse(any(a <= 1 and b >= 99 for a, b in reach))
        self.assertTrue(all(b - a < 52 for a, b in reach))

    def test_a_rod_its_own_thin_slit_cuts_is_not_a_bridge(self):
        from p3d.assembly.rigid import Body, RigidAssembler
        a = Body("a", box((10, 10, 10)), None, solid_pieces=[box((10, 10, 10))], piece_names=["object 1"])
        top = box((10, 10, 10), origin=(0, 0, 110))
        b = Body("b", top, None, solid_pieces=[top], piece_names=["object 2"])
        rod, slit = box((10, 10, 100), origin=(50, 0, 10)), box((12, 12, 0.3), origin=(49, -1, 60.05))
        r = Body("r", rod, slit, solid_pieces=[rod], cutter_pieces=[slit], piece_names=["object 3"])
        asm = RigidAssembler([a, b, r], voxel=0.5, log=lambda *x: None)
        for x in (a, b, r):
            x.fields(0.5)
        a.placed = b.placed = True
        self.assertIsNone(asm.place_bridging(r))

    def test_a_rod_of_two_touching_volumes_bridges(self):
        from p3d.assembly.rigid import Body, RigidAssembler
        from p3d.mesh.model import Mesh
        a = Body("a", box((4, 4, 10)), None, solid_pieces=[box((4, 4, 10))], piece_names=["object 1"])
        top = box((4, 4, 10), origin=(0, 0, 40))
        b = Body("b", top, None, solid_pieces=[top], piece_names=["object 2"])
        lower, upper = box((4, 4, 15), origin=(50, 0, 10)), box((4, 4, 15), origin=(50, 0, 25))   # two colours
        r = Body("r", Mesh.concatenate([lower, upper]), None, solid_pieces=[lower, upper],
                 piece_names=["object 3", "object 3 (2)"])
        asm = RigidAssembler([a, b, r], voxel=0.5, log=lambda *x: None)
        for x in (a, b, r):
            x.fields(0.5)
        a.placed = b.placed = True
        res = asm.place_bridging(r)
        self.assertIsNotNone(res)
        self.assertEqual(res["bridge"]["pieces_met"], 2)

    def test_volumes_a_grid_cannot_tell_apart_are_not_joined(self):
        from unittest.mock import patch
        from p3d.assembly import rigid
        lower, upper = box((4, 4, 15), origin=(0, 0, 0)), box((4, 4, 15), origin=(0, 0, 16.5))   # 1.5 mm apart
        d = np.array([0.0, 0, 1])
        self.assertEqual(len(rigid._material_reach([(lower, []), (upper, [])], d)), 2)
        # a grid too coarse to resolve the gap (cells over BRIDGE_TOUCH) would merge them: no joint reach then
        with patch.object(rigid, "MATERIAL_MAX_CELLS", 200):
            self.assertEqual(rigid._material_reach([(lower, []), (upper, [])], d), [])

    def test_volumes_apart_across_a_cell_diagonal_are_not_joined(self):
        from unittest.mock import patch
        from p3d.assembly import rigid
        # 0.8 mm apart on each axis (1.39 mm across): 1 mm cells put them in diagonally neighbouring cells
        lower, upper = box((3.6, 3.6, 10.6)), box((3.6, 3.6, 10.6), origin=(4.4, 4.4, 11.4))
        with patch.object(rigid, "MATERIAL_CELLS", 100):
            self.assertEqual(len(rigid._material_reach([(lower, []), (upper, [])], np.array([0.0, 0, 1]))), 2)

    def test_a_refinement_that_swallows_a_small_piece_falls_back_to_its_seed(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from p3d.assembly import rigid
        from p3d.assembly.rigid import Body, RigidAssembler
        from p3d.mesh.model import Mesh
        floor, roof = box((30, 4, 10)), box((30, 4, 10), origin=(0, 0, 40))
        crumb = box((0.6, 0.6, 0.6), origin=(20.2, 1.7, 24.7))                     # in the gap, off the seeds
        a = Body("a", floor, None, solid_pieces=[floor], piece_names=["object 1"])
        b = Body("b", Mesh.concatenate([roof, crumb]), None, solid_pieces=[roof, crumb],
                 piece_names=["object 2", "object 3"])
        rod = box((4, 4, 30), origin=(50, 0, 10))
        r = Body("r", rod, None, solid_pieces=[rod], piece_names=["object 4"])
        asm = RigidAssembler([a, b, r], voxel=0.5, log=lambda *x: None)
        for x in (a, b, r):
            x.fields(0.5)
        a.placed = b.placed = True
        over = np.array([-31.5, 0.0, 0.0])        # the rod at x 18.5..22.5: meets both, the crumb inside it

        def slide(f, x0, **kw):                   # every refinement slides over the crumb
            return SimpleNamespace(x=over.copy(), fun=f(over))
        with patch.object(rigid, "minimize", slide):
            res = asm.place_bridging(r)
        self.assertIsNotNone(res)
        self.assertGreater(float(r.sdf_local(np.array([[20.5, 2.0, 25.0]]) - r.position)[0]), 0.0)


class ImportRegistrationTests(unittest.TestCase):
    """Joined imports seated against each other by translation (Studio centres every import on its own box)."""

    def notched(self):
        # a 30 mm block with a 10 mm cube cut from one corner (import "body"): one closed surface, the outer faces
        # of 26 voxels of 10 mm
        from p3d.mesh.model import Mesh
        filled = {(i, j, k) for i in range(3) for j in range(3) for k in range(3)} - {(2, 2, 2)}
        quads = []
        for v in filled:
            for axis in range(3):
                for side in (0, 1):
                    n = list(v)
                    n[axis] += 1 if side else -1
                    if tuple(n) in filled:
                        continue
                    u, w = [a for a in range(3) if a != axis]
                    c = [np.array(v, float) for _ in range(4)]
                    for q, (du, dw) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
                        c[q][axis] += side
                        c[q][u] += du
                        c[q][w] += dw
                    if (side == 1) != ((u, w, axis) in ((0, 1, 2), (1, 2, 0), (2, 0, 1))):
                        c = c[::-1]                                 # counter-clockwise seen from outside
                    quads.append(c)
        verts = np.array([p for q in quads for p in q]) * 10.0
        faces = np.array([[4 * n, 4 * n + 1, 4 * n + 2] for n in range(len(quads))]
                         + [[4 * n, 4 * n + 2, 4 * n + 3] for n in range(len(quads))])
        m = Mesh(verts, faces)
        self.assertGreater(float(m.volume), 0)
        return {1: m}

    def register(self, body, other, at):
        from p3d.assembly.saved import _register_imports
        cube = box((10, 10, 10), origin=at)
        posed = {**body, 9: cube}
        poses = {o: np.eye(4) for o in posed}
        moves = _register_imports([sorted(body), [9]], posed, {o: [] for o in posed}, poses)
        return moves, poses

    def test_an_import_off_by_a_translation_is_moved_into_its_place(self):
        moves, poses = self.register(self.notched(), 9, (25.0, 13.0, 23.0))      # (5, -7, 3) off its corner
        self.assertEqual([m["members"] for m in moves], [[9]])
        np.testing.assert_allclose(poses[9][:3, 3], [-5.0, 7.0, -3.0], atol=0.6)
        self.assertLessEqual(moves[0]["inside"], 0.005)
        np.testing.assert_allclose(poses[1], np.eye(4))                           # the body stays

    def test_an_import_already_in_place_is_left_alone(self):
        moves, poses = self.register(self.notched(), 9, (20.0, 20.0, 20.0))
        self.assertEqual(moves, [])
        np.testing.assert_allclose(poses[9], np.eye(4))

    def test_a_socket_made_by_a_negative_volume_is_open_to_the_import(self):
        # the body's notch is a negative volume, not missing faces: the cube seats in it all the same
        from p3d.assembly.saved import _register_imports
        posed = {1: box((30, 30, 30)), 9: box((10, 10, 10), origin=(25.0, 13.0, 23.0))}
        cav = {1: [box((10, 10, 10), origin=(20, 20, 20))], 9: []}
        poses = {o: np.eye(4) for o in posed}
        moves = _register_imports([[1], [9]], posed, cav, poses)
        self.assertEqual([m["members"] for m in moves], [[9]])
        np.testing.assert_allclose(poses[9][:3, 3], [-5.0, 7.0, -3.0], atol=0.6)

    def test_a_joined_import_moves_no_further_than_the_search_reach(self):
        from p3d.assembly import saved
        moves, poses = self.register(self.notched(), 9, (20.0 + saved.REG_RANGE + 3.0, 20.0, 20.0))
        self.assertTrue(all(np.abs(m["shift_mm"]).max() <= saved.REG_RANGE for m in moves))
        self.assertLessEqual(np.abs(poses[9][:3, 3]).max(), saved.REG_RANGE)

    def free(self, body, pieces, nested=None, zero=None):
        from p3d.assembly.saved import RigidGroup, _register_free
        posed = {**body, **pieces}
        main = RigidGroup(sorted(body), {o: np.eye(4) for o in body}, "raw", {"shared_frame": []})
        lights = RigidGroup(sorted(pieces), {o: np.eye(4) for o in pieces}, "raw",
                            dict({"shared_frame": nested} if nested else {}, **({"zero_joined": zero} if zero else {})))
        return _register_free([main, lights], posed, {o: [] for o in posed})

    def test_an_import_that_did_not_join_joins_where_it_fits_clearly(self):
        # two slabs filling the notch together, exported apart and 51 mm off (beyond the joined imports' reach)
        off = np.array([2.0, -50.0, 9.0])
        frames, tried = self.free(self.notched(), {8: box((10, 10, 5), origin=(20, 20, 20) + off),
                                                   9: box((10, 10, 5), origin=(20, 20, 25) + off)})
        self.assertEqual([f.members for f in frames], [[1, 8, 9]])
        np.testing.assert_allclose(frames[0].poses[8][:3, 3], -off, atol=0.6)
        self.assertEqual(frames[0].evidence["shared_frame"], [{"members": [8, 9], "registered": "free"}])
        self.assertTrue(tried[0]["joined"])

    def test_a_joined_frame_that_registers_keeps_its_import_boundaries(self):
        # the slabs were themselves joined from two imports: both stay entries, so they are still audited apart
        off = np.array([2.0, -50.0, 9.0])
        frames, tried = self.free(self.notched(), {8: box((10, 10, 5), origin=(20, 20, 20) + off),
                                                   9: box((10, 10, 5), origin=(20, 20, 25) + off)},
                                  nested=[{"members": [9], "knit": 2, "worst_overlap": 0.0}])
        self.assertEqual([f.members for f in frames], [[1, 8, 9]])
        self.assertEqual([j["members"] for j in frames[0].evidence["shared_frame"]], [[8], [9]])

    def test_a_part_joined_without_an_offset_stays_marked_when_its_frame_registers(self):
        # part 9 had no saved offset when it joined the slabs' frame: once that frame registers into the main one,
        # 9 is still a weak join, so a source scene posing it can still take it
        off = np.array([2.0, -50.0, 9.0])
        frames, _ = self.free(self.notched(), {8: box((10, 10, 5), origin=(20, 20, 20) + off),
                                               9: box((10, 10, 5), origin=(20, 20, 25) + off)},
                              nested=[{"members": [9], "knit": 2, "worst_overlap": 0.0}], zero=[9])
        self.assertEqual([f.members for f in frames], [[1, 8, 9]])
        self.assertEqual(frames[0].evidence["zero_joined"], [9])

    def test_a_frame_split_by_a_source_unit_drops_imports_that_joined_through_the_taken_part(self):
        # base 1, part 5 (no offset) joined touching 1, then import 6 joined touching only 5, import [7, 8] touching
        # 1 twice: once a source unit takes 5, import 6 no longer touches the frame and becomes a frame of its own
        from p3d.assembly.saved import RigidGroup, _split_frame
        meshes = {1: [(box((10, 10, 10)), np.eye(4))], 5: [(box((10, 10, 10), origin=(10, 0, 0)), np.eye(4))],
                  6: [(box((10, 10, 10), origin=(20, 0, 0)), np.eye(4))],
                  7: [(box((4, 4, 4), origin=(3, 10, 3)), np.eye(4))], 8: [(box((4, 4, 4), origin=(3, -4, 3)), np.eye(4))]}
        log = [{"members": [5], "knit": 1, "worst_overlap": 0.0}, {"members": [6], "knit": 1, "worst_overlap": 0.0},
               {"members": [7, 8], "knit": 2, "worst_overlap": 0.0}]
        g = RigidGroup([1, 5, 6, 7, 8], {o: np.eye(4) for o in meshes}, "raw", {"shared_frame": log, "zero_joined": [5]})
        out = sorted(_split_frame(g, [1, 6, 7, 8], meshes, None), key=lambda r: r.members)
        self.assertEqual([r.members for r in out], [[1, 7, 8], [6]])
        self.assertEqual([e["members"] for e in out[0].evidence["shared_frame"]], [[7, 8]])
        self.assertNotIn("zero_joined", out[0].evidence)
        self.assertEqual(out[1].evidence, {})

    def test_an_import_left_touching_a_split_frame_once_must_still_knit_it(self):
        # import [6, 9] joined base 1 and part 5 (no offset) with a knit of 2: 6 touches 1, 9 touches only 5. Once a
        # source unit takes 5, one touch is left, below SHARED_KNIT, so the import no longer joins the frame
        from p3d.assembly.saved import RigidGroup, _split_frame
        meshes = {1: [(box((10, 10, 10)), np.eye(4))], 5: [(box((10, 10, 10), origin=(10, 0, 0)), np.eye(4))],
                  6: [(box((4, 4, 4), origin=(3, 10, 3)), np.eye(4))], 9: [(box((4, 4, 4), origin=(13, 10, 3)), np.eye(4))]}
        log = [{"members": [5], "knit": 1, "worst_overlap": 0.0}, {"members": [6, 9], "knit": 2, "worst_overlap": 0.0}]
        g = RigidGroup([1, 5, 6, 9], {o: np.eye(4) for o in meshes}, "raw", {"shared_frame": log, "zero_joined": [5]})
        out = sorted(_split_frame(g, [1, 6, 9], meshes, None), key=lambda r: r.members)
        self.assertEqual([r.members for r in out], [[1], [6, 9]])

    def test_a_source_unit_competes_with_the_pieces_a_frame_falls_into_without_its_weak_join(self):
        # frame 1 + [6, 7] + [8, 9] holds five parts with offsets of their own, but [8, 9] joined through part 5 (no
        # offset), the only bridge: without 5 the frame is pieces of three and two, so the four-part source scene
        # of 5 and 20-22 is the larger and takes 5; the frame splits
        from types import SimpleNamespace
        from p3d.assembly.saved import RigidGroup, _source_unit
        cube = lambda origin=(0, 0, 0): [(box((10, 10, 10), origin=origin), np.eye(4))]
        small = lambda origin: [(box((4, 4, 4), origin=origin), np.eye(4))]
        meshes = {1: cube(), 5: cube((10, 0, 0)), 6: small((3, 10, 3)), 7: small((3, -4, 3)),
                  8: small((13, 10, 3)), 9: small((13, -4, 3)), 20: cube(), 21: cube(), 22: cube()}
        log = [{"members": [5], "knit": 1, "worst_overlap": 0.0}, {"members": [6, 7], "knit": 2, "worst_overlap": 0.0},
               {"members": [8, 9], "knit": 2, "worst_overlap": 0.0}]
        frame = RigidGroup([1, 5, 6, 7, 8, 9], {o: np.eye(4) for o in (1, 5, 6, 7, 8, 9)}, "raw",
                           {"shared_frame": log, "zero_joined": [5]})
        singles = [RigidGroup([o], {o: np.eye(4)}, "raw") for o in (20, 21, 22)]
        vol = lambda o, x: SimpleNamespace(is_model=True, object_id=o, source_offset=np.array([x, 0.0, 0.0]),
                                           volume_matrix=np.eye(4), component_matrix=np.eye(4))
        project = SimpleNamespace(volumes=[vol(5, 100.0), vol(20, 120.0), vol(21, 130.0), vol(22, 140.0)])
        report: dict = {}
        out = _source_unit(project, [frame] + singles, meshes, None, report)
        self.assertEqual((out[0].members, out[0].convention), ([5, 20, 21, 22], "source"))
        self.assertEqual(sorted(g.members for g in out[1:]), [[1, 6, 7], [8, 9]])

    def test_two_like_sockets_two_grid_steps_apart_are_two_places(self):
        # a bar with two like sockets 16 mm apart (a few steps of the free search's grid): the import fits both alike,
        # so it has no one place and stays apart
        from p3d.assembly.saved import RigidGroup, _register_free
        off = np.array([3.0, -45.0, 12.0])
        posed = {1: box((50, 20, 20)), 8: box((10, 10, 5), origin=np.array([10, 5, 10]) + off),
                 9: box((10, 10, 5), origin=np.array([10, 5, 15]) + off)}
        cav = {1: [box((10, 10, 11), origin=(10, 5, 10)), box((10, 10, 11), origin=(26, 5, 10))], 8: [], 9: []}
        main = RigidGroup([1], {1: np.eye(4)}, "raw", {"shared_frame": []})
        lights = RigidGroup([8, 9], {8: np.eye(4), 9: np.eye(4)}, "raw")
        frames, tried = _register_free([main, lights], posed, cav)
        self.assertFalse(tried[0]["joined"])
        self.assertGreater(tried[0]["runner_up"], 0.8)

    def free_cut(self, eight, cav8=(), other=None):
        # an import of two members 51 mm off: ``eight`` seated in the notch where it belongs, and ``other`` (by default
        # a 10 x 10 x 27.5 mm post, 1300 mm²) above it, touching nothing
        from p3d.assembly.saved import RigidGroup, _register_free
        off = np.array([2.0, -50.0, 9.0])
        other = box((10, 10, 27.5), origin=(20, 20, 35)) if other is None else other
        pieces = {8: eight.copy().apply_translation(off), 9: other.copy().apply_translation(off)}
        posed = {**self.notched(), **pieces}
        cav = {o: [] for o in posed}
        cav[8] = [c.copy().apply_translation(off) for c in cav8]
        main = RigidGroup([1], {1: np.eye(4)}, "raw", {"shared_frame": []})
        lights = RigidGroup([8, 9], {8: np.eye(4), 9: np.eye(4)}, "raw")
        return _register_free([main, lights], posed, cav)

    def test_a_free_import_is_sampled_by_the_surface_its_cavities_leave(self):
        # a cube and a pin of 600 mm² each: the cube, in the notch, keeps of its own cavities only the corner of its
        # three inner faces (147 mm², all seated); the pin, beside the block (and through it were the cube's corner
        # on the block's outer corner instead), keeps all its surface. By raw area each would be half the samples and
        # the import half seated; a fifth of what it keeps is seated, so it stays apart
        cut = [box((4, 11, 11), origin=(27, 19.5, 19.5)), box((11, 4, 11), origin=(19.5, 27, 19.5)),
               box((11, 11, 4), origin=(19.5, 19.5, 27))]
        frames, tried = self.free_cut(box((10, 10, 10), origin=(20, 20, 20)), cut,
                                      cylinder(4.0, 20.0, axis=0).apply_translation((46, 25, 25)))
        self.assertEqual(sorted(f.members for f in frames), [[1], [8, 9]])
        self.assertFalse(tried[0]["joined"])
        self.assertAlmostEqual(tried[0]["kept_mm2"], 750, delta=25)
        self.assertLess(tried[0].get("peak_snug", tried[0]["coarse_snug"]), 0.25)

    def test_a_free_import_of_overlapping_volumes_counts_their_union_once(self):
        # ten cubes 0.1 mm apart, flush on the notch's floor and side: 330 mm² seat there, not the 2000 mm² and more
        # the ten volumes' faces add up to
        from p3d.mesh.model import Mesh
        stack = Mesh.concatenate([box((10, 10, 10), origin=(20 + 0.1 * k, 20, 20)) for k in range(10)])
        frames, tried = self.free_cut(stack)
        self.assertEqual(sorted(f.members for f in frames), [[1], [8, 9]])
        self.assertFalse(tried[0]["joined"])
        self.assertLess(tried[0]["kept_mm2"], 2000)

    def test_an_import_with_no_one_place_stays_apart(self):
        # on a slab every spot of the plane fits alike: no clearly best place, so the search keeps it
        frames, tried = self.free({1: box((60, 60, 5))}, {8: box((10, 10, 5), origin=(20, 20, 30)),
                                                          9: box((10, 10, 5), origin=(20, 20, 35))})
        self.assertEqual(sorted(f.members for f in frames), [[1], [8, 9]])
        self.assertFalse(tried[0]["joined"])

    def loose(self, body, piece, turn=np.eye(3), more=(), cutters=None, first=()):
        from p3d.assembly.saved import RigidGroup, _register_loose
        main = RigidGroup(sorted(body), {o: np.eye(4) for o in body}, "raw", {"shared_frame": []})
        P = np.eye(4)
        P[:3, :3] = turn
        pieces = {9: piece, **{10 + k: m for k, m in enumerate(more)}}
        report = {}
        groups = _register_loose(list(first) + [main] + [RigidGroup([o], {o: P}, "unanchored") for o in pieces],
                                 {**{o: [(m, np.eye(4))] for o, m in {**body, **pieces}.items()}},
                                 {o: [(c, np.eye(4)) for c in cs] for o, cs in (cutters or {}).items()}, report)
        return groups, report

    def test_an_insert_in_a_socket_made_by_a_negative_volume_is_not_a_copy_of_the_solid(self):
        # the block's corner is a negative volume: the cube seated there lies in the block's solid but in none of
        # its material, so it is no copy laid over a part
        groups, report = self.loose({1: box((30, 30, 30))}, box((10, 10, 10), origin=(-5.0, -5.0, -5.0)),
                                    cutters={1: [box((10, 10, 10), origin=(20, 20, 20))]})
        self.assertEqual([g.members for g in groups], [[1, 9]])
        np.testing.assert_allclose(groups[0].poses[9][:3, 3], [25.0, 25.0, 25.0], atol=0.6)
        self.assertLessEqual(report["import_registration_loose"][0]["volume_within"], 0.1)

    def test_an_object_with_no_offset_is_searched_past_the_frames_far_faces(self):
        # a plug seated 8 mm deep in a socket under a 130 mm column: its centre is 67 mm below the column's, more
        # than half the column's height, as a base below a tall figure is
        groups, _ = self.loose({1: box((20, 20, 130))}, box((10, 10, 20), origin=(-5.0, -5.0, -10.0)),
                               cutters={1: [box((10, 10, 9), origin=(5, 5, -1))]})
        self.assertEqual([g.members for g in groups], [[1, 9]])
        np.testing.assert_allclose(groups[0].poses[9][:3, 3], [10.0, 10.0, -2.0], atol=0.6)

    def test_an_object_with_no_offset_is_searched_on_one_that_joined_beyond_the_frame(self):
        # a 40 mm plug seats 15 mm deep in the column's socket and hangs 25 mm below it: once it joins, the next
        # object is searched as far below the column as the plug reaches (plus half its own height), not only as
        # far as the column's own box
        from unittest import mock
        from p3d.assembly import saved
        calls = []
        real = saved._register_import

        def spy(members, rest, *a, **kw):
            calls.append((list(members), list(rest), kw.get("reach"), kw.get("centre")))
            return real(members, rest, *a, **kw)
        with mock.patch.object(saved, "_register_import", spy):
            groups, _ = self.loose({1: box((20, 20, 130))}, box((10, 10, 40), origin=(-5.0, -5.0, -20.0)),
                                   more=[box((16, 16, 20), origin=(-8.0, -8.0, -10.0))],
                                   cutters={1: [box((10, 10, 16), origin=(5, 5, -1))]})
        self.assertIn([1, 9], [g.members for g in groups])
        _, _, reach, centre = next(c for c in calls if c[0] == [10] and 9 in c[1])
        self.assertLessEqual(centre[2] - reach[2], -25.0 - 10.0)           # the plug's lower end, less half the cap

    def test_the_loose_search_spans_each_axis_of_the_frame_on_its_own(self):
        # a long thin frame: the search covers its length along its length only, not a cube of that size
        from unittest.mock import patch
        from p3d.assembly import saved
        seen = []
        real = saved._register_import

        def spy(*a, **k):
            seen.append(np.broadcast_to(np.asarray(k["reach"], float), (3,)))
            return real(*a, **k)
        with patch.object(saved, "_register_import", spy):
            self.loose({1: box((300, 20, 20))}, box((10, 10, 10), origin=(-5.0, -5.0, -5.0)))
        np.testing.assert_allclose(seen[0], [160.0, 20.0, 20.0])       # 155 and 15 mm, plus the band, in 4 mm steps

    def test_an_object_scaled_but_turned_like_the_scene_is_tried_and_keeps_its_scale(self):
        # stored at half size and shown at twice that: turned as the scene, so searched; its pose keeps the scale
        groups, _ = self.loose(self.notched(), box((5, 5, 5), origin=(-2.5, -2.5, -2.5)), turn=2.0 * np.eye(3))
        self.assertEqual([g.members for g in groups], [[1, 9]])
        np.testing.assert_allclose(groups[0].poses[9][:3, :3], 2.0 * np.eye(3))
        np.testing.assert_allclose(groups[0].poses[9][:3, 3], [25.0, 25.0, 25.0], atol=0.6)

    def test_the_object_that_fits_a_seat_best_takes_it_whatever_the_object_order(self):
        # a 6 mm slab comes first and fits the notch, but the cube fills it: the cube is searched before the seat
        # is given, and takes it
        groups, report = self.loose(self.notched(), box((10, 10, 6), origin=(-5.0, -5.0, -3.0)),
                                    more=[box((10, 10, 10), origin=(-5.0, -5.0, -5.0))])
        self.assertEqual(sorted(g.members for g in groups), [[1, 10], [9]])
        np.testing.assert_allclose(groups[0].poses[10][:3, 3], [25.0, 25.0, 25.0], atol=0.6)
        self.assertEqual([r["joined"] for r in report["import_registration_loose"]], [False, True])

    def test_an_open_copy_laid_over_a_part_stays_apart(self):
        # a copy of the cube already in the notch, its top face missing: its volume cannot be measured, and its
        # surface lies all on the cube's
        from p3d.mesh.model import Mesh
        cube = box((10, 10, 10), origin=(-5.0, -5.0, -5.0))
        keep = cube.face_normals[:, 2] < 0.5
        open_copy = Mesh(cube.vertices, cube.faces[keep])
        groups, report = self.loose({**self.notched(), 2: box((10, 10, 10), origin=(20, 20, 20))}, open_copy)
        self.assertEqual(sorted(g.members for g in groups), [[1, 2], [9]])
        tried = report["import_registration_loose"][0]
        self.assertIsNone(tried["volume_within"])
        self.assertGreater(tried["snug"], 0.5)

    def test_two_like_seats_two_coarse_steps_apart_are_two_places_for_an_object_with_no_offset(self):
        # a 1 mm fin fits either of two like slots 8 mm apart (the wall between them is deep: the 4 mm grid keeps
        # them as two peaks), so the second counts as another place and the fin has no one place
        groups, report = self.loose({1: box((30, 10, 10))}, box((1, 6, 6), origin=(-0.5, -3, -3)),
                                    cutters={1: [box((1, 6, 7), origin=(x - 0.5, 2, 4)) for x in (11, 19)]})
        self.assertEqual(sorted(g.members for g in groups), [[1], [9]])
        self.assertGreater(report["import_registration_loose"][0]["runner_up"], 0.8)

    def test_objects_with_no_offset_join_the_joined_frame_not_a_larger_source_unit(self):
        from p3d.assembly.saved import RigidGroup
        unit = RigidGroup([20, 21, 22, 23], {o: np.eye(4) for o in (20, 21, 22, 23)}, "source",
                          {"source_offset": "mesh+offset"})
        groups, _ = self.loose(self.notched(), box((10, 10, 10), origin=(-5.0, -5.0, -5.0)), first=[unit])
        self.assertIn([1, 9], [g.members for g in groups])

    def test_an_object_with_no_offset_already_in_its_seat_joins_where_it_is(self):
        # its start pose is arbitrary, so it need not move or improve on it to join
        groups, _ = self.loose(self.notched(), box((10, 10, 10), origin=(20.0, 20.0, 20.0)))
        self.assertEqual([g.members for g in groups], [[1, 9]])
        np.testing.assert_allclose(groups[0].poses[9][:3, 3], [0.0, 0.0, 0.0], atol=0.6)

    def test_an_object_with_no_offset_is_searched_around_the_frame_wherever_the_frame_is(self):
        body = self.notched()
        body[1] = body[1].copy()
        body[1].vertices = body[1].vertices + [300.0, 0.0, 0.0]                  # the frame far from the origin
        groups, _ = self.loose(body, box((10, 10, 10), origin=(-5.0, -5.0, -5.0)))
        self.assertEqual([g.members for g in groups], [[1, 9]])
        np.testing.assert_allclose(groups[0].poses[9][:3, 3], [325.0, 25.0, 25.0], atol=0.6)

    def test_a_seat_one_object_took_is_not_offered_to_the_next(self):
        cube = lambda: box((10, 10, 10), origin=(-5.0, -5.0, -5.0))
        groups, report = self.loose(self.notched(), cube(), more=[cube()])
        self.assertEqual(sorted(len(g.members) for g in groups), [1, 2])       # either copy, not both
        self.assertEqual(sorted(r["joined"] for r in report["import_registration_loose"]), [False, True])

    def test_an_object_with_no_offset_joins_the_scene_where_it_fits_clearly(self):
        # a stand-alone import (no offset, centred on its own origin) turned like the scene: it seats in the notch
        groups, report = self.loose(self.notched(), box((10, 10, 10), origin=(-5.0, -5.0, -5.0)))
        self.assertEqual([g.members for g in groups], [[1, 9]])
        np.testing.assert_allclose(groups[0].poses[9][:3, 3], [25.0, 25.0, 25.0], atol=0.6)
        self.assertEqual(groups[0].evidence["shared_frame"], [{"members": [9], "registered": "loose"}])
        self.assertTrue(report["import_registration_loose"][0]["joined"])

    def test_an_object_with_no_offset_turned_unlike_the_scene_or_with_no_one_place_stays_apart(self):
        turned = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
        groups, report = self.loose(self.notched(), box((10, 10, 10), origin=(-5.0, -5.0, -5.0)), turned)
        self.assertEqual(sorted(g.members for g in groups), [[1], [9]])
        self.assertNotIn("import_registration_loose", report)
        groups, report = self.loose({1: box((60, 60, 5))}, box((10, 10, 5), origin=(-5.0, -5.0, -2.5)))
        self.assertEqual(sorted(g.members for g in groups), [[1], [9]])
        self.assertFalse(report["import_registration_loose"][0]["joined"])

    def test_no_clear_place_no_move(self):
        # a slab offers a whole plane to rest on: the snuggest shift is one of many, so nothing moves
        moves, poses = self.register({1: box((60, 60, 5))}, 9, (25.0, 25.0, 9.0))
        self.assertEqual(moves, [])
        np.testing.assert_allclose(poses[9], np.eye(4))


if __name__ == "__main__":
    unittest.main()


class ReviewRoundTests(unittest.TestCase):
    """Rigid placement regressions in the default engine."""

    def test_co_centred_parts_that_fit_together_keep_their_frame(self):
        from p3d.mesh.model import Mesh
        outer, cavity = centred(box((12, 12, 12))), centred(box((6, 6, 6)))
        shell = Mesh.concatenate([outer, Mesh(cavity.vertices, cavity.faces[:, ::-1].copy())])   # hollow cube
        objs = [saved_obj(1, shell, 1.0, (500, 0, 0), (0, 0, 0), "raw"),
                saved_obj(2, centred(box((6, 6, 6))), 1.0, (500, 0, 0), (0, 0, 0), "raw")]  # its exact insert
        path = write_saved_assembly_3mf(temp_dir(self) / "nest.3mf", objs)
        from p3d.assembly.saved import decode_saved_groups
        proj = BambuProject(str(path))
        meshes = {v.object_id: [(v.mesh, v.component_matrix)] for v in proj.volumes}
        groups, report = decode_saved_groups(proj, meshes)
        self.assertIn([1, 2], [g.members for g in groups])
        self.assertNotIn("unplaced_members", report)

    def test_a_rod_with_a_saved_place_is_not_moved_by_the_bridge_rule(self):
        from unittest.mock import patch
        from p3d.assembly.rigid import RigidAssembler
        objs = [saved_obj(1, box((20, 20, 10)), 1.0, (300, 0, 0), (0, 0, 5), "raw"),
                saved_obj(2, box((4, 4, 6)), 1.0, (300, 0, 0), (0, 0, 34), "raw"),
                saved_obj(3, box((3, 3, 20.4)), 1.0, (700, 0, 0), (60, 0, 20.5), "raw")]   # its own saved frame
        path = write_saved_assembly_3mf(temp_dir(self) / "rod.3mf", objs)
        calls = []
        real = RigidAssembler.place_bridging

        def spy(self, mov, *budget):
            calls.append(mov.name)
            return real(self, mov, *budget)
        with patch.object(RigidAssembler, "place_bridging", spy):
            r = assemble_project(str(path), str(path.parent / "out"), log=lambda *a: None, effort="fast")
        # placement keeps the rod's saved-frame search (left ambiguous here); the assembly-graph stage that follows
        # may still attach it by its rod evidence, so the placement's own record is checked
        rod = next(g for g in r.get("placement", r)["groups"] if g["members"] == [3])
        self.assertNotEqual(rod.get("tie_break"), "bridge")
        self.assertEqual(calls, [])

    def test_fine_refinement_may_not_pull_a_bridge_off_one_end(self):
        from unittest.mock import patch
        import p3d.assembly.grouped as grouped
        objs = [saved_obj(1, box((20, 20, 10)), 1.0, (300, 0, 0), (0, 0, 5), "raw"),
                saved_obj(2, box((4, 4, 6)), 1.0, (300, 0, 0), (0, 0, 34), "raw"),
                saved_obj(3, box((3, 3, 20.4)), 1.0, (500, 0, 0), (0, 0, 0), "raw"),
                saved_obj(4, box((8, 8, 8)), 1.0, (500, 0, 0), (0, 0, 0), "raw")]
        path = write_saved_assembly_3mf(temp_dir(self) / "bridge.3mf", objs)
        real = grouped.refine_fine

        def drift(body, others, tol, exact, **kw):
            out = real(body, others, tol, exact, **kw)
            if body.solids.extents[2] > 15:                   # the rod: pretend the refinement slid it down 4 mm
                body.position = body.position - [0, 0, 4.0]
            return out
        with patch.object(grouped, "refine_fine", drift):
            r = assemble_project(str(path), str(path.parent / "out"), log=lambda *a: None, effort="fast")
        rod = next(g for g in r["groups"] if g["members"] == [3])
        self.assertIn("reverted", rod["fine_refinement"])
        world = {v.object_id: v.mesh.copy().apply_transform(np.array(r["poses"][str(v.object_id)]) @ v.component_matrix)
                 for v in BambuProject(str(path)).volumes}
        self.assertAlmostEqual(world[3].bounds[1][2], 31.0, delta=0.5)   # still reaches the handle

    def test_peak_memory_is_reported_in_megabytes_on_either_platform(self):
        from unittest.mock import patch
        from p3d.assembly import pipeline
        fake = type("U", (), {"ru_maxrss": 2 * 1024 ** 3})()                 # 2 GiB in bytes (Apple)
        with patch("resource.getrusage", return_value=fake), patch("platform.mac_ver", return_value=("14.0", "", "")):
            self.assertEqual(pipeline._peak_mb(), 2048.0)
        fake.ru_maxrss = 2 * 1024 ** 2                                         # 2 GiB in KiB (Linux)
        with patch("resource.getrusage", return_value=fake), patch("platform.mac_ver", return_value=("", "", "")):
            self.assertEqual(pipeline._peak_mb(), 2048.0)

    def test_a_rod_stored_lying_down_is_turned_to_bridge_the_gap(self):
        objs = [saved_obj(1, box((20, 20, 10)), 1.0, (300, 0, 0), (0, 0, 5), "raw"),
                saved_obj(2, box((4, 4, 6)), 1.0, (300, 0, 0), (0, 0, 34), "raw"),
                saved_obj(3, box((20.4, 3, 3)), 1.0, (500, 0, 0), (0, 0, 0), "raw"),    # on the plate, along x
                saved_obj(4, box((8, 8, 8)), 1.0, (500, 0, 0), (0, 0, 0), "raw")]
        path = write_saved_assembly_3mf(temp_dir(self) / "lying.3mf", objs)
        r = assemble_project(str(path), str(path.parent / "out"), log=lambda *a: None, effort="fast")
        rod = next(g for g in r["groups"] if g["members"] == [3])
        self.assertEqual(rod.get("tie_break"), "bridge")
        world = {v.object_id: v.mesh.copy().apply_transform(np.array(r["poses"][str(v.object_id)]) @ v.component_matrix)
                 for v in BambuProject(str(path)).volumes}
        lo, hi = world[3].bounds
        self.assertAlmostEqual(lo[2], 10.0, delta=0.5)
        self.assertAlmostEqual(hi[2], 31.0, delta=0.5)

    def test_overlap_depth_is_measured_to_the_surface_not_a_face_centre(self):
        from p3d.mesh.inside import penetration
        fixed = box((100, 100, 10))                            # 12 large triangles: centres are far apart
        moving = box((4, 4, 4), origin=(48, 48, 9.7))          # dips 0.3 mm into the top face, mid-face
        r = penetration(moving, fixed, samples=40000, contact_tol=0.05)
        self.assertGreater(r["inside_fraction"], 0)
        self.assertLess(r["depth_max_mm"], 0.35)

    def test_an_insert_in_a_negative_volume_socket_keeps_its_frame(self):
        host = (centred(box((12, 12, 12))), I, "normal_part")
        socket = (centred(box((6, 6, 6))), I, "negative_part")
        objs = [{"id": 1, "parts": [host, socket], "saved": T(1.0, (500, 0, 0)), "offset": np.zeros(3)},
                saved_obj(2, centred(box((6, 6, 6))), 1.0, (500, 0, 0), (0, 0, 0), "raw")]   # fills the socket
        path = write_saved_assembly_3mf(temp_dir(self) / "socket.3mf", objs)
        from p3d.assembly.saved import decode_saved_groups
        proj = BambuProject(str(path), include_modifiers=True)
        model, cut = {}, {}
        for v in proj.volumes:
            (model if v.is_model else cut).setdefault(v.object_id, []).append((v.mesh, v.component_matrix))
        groups, report = decode_saved_groups(proj, model, cut)
        self.assertIn([1, 2], [g.members for g in groups])
        self.assertNotIn("unplaced_members", report)

    def test_pieces_touching_only_through_a_cut_away_face_are_separate(self):
        from p3d.assembly.rigid import Body, RigidAssembler
        lower, cut = box((10, 10, 10)), box((12, 12, 2.5), origin=(-1, -1, 8))   # removes its top 2 mm and more
        upper = box((10, 10, 6), origin=(0, 0, 10))                               # sits on the removed face
        a = Body("a", lower, cut, solid_pieces=[lower], cutter_pieces=[cut], piece_names=["object 1"])
        b = Body("b", upper, None, solid_pieces=[upper], piece_names=["object 2"])
        asm = RigidAssembler([a, b], log=lambda *x: None)
        for x in (a, b):
            x.fields(0.5)
            x.placed = True
        self.assertEqual(len(asm._components()), 2)

    def test_a_crumb_on_a_large_slab_is_one_bridge_component(self):
        from p3d.assembly.rigid import Body, RigidAssembler
        slab, crumb = box((200, 200, 20)), box((0.5, 0.5, 0.5), origin=(100, 100, 20))
        a = Body("a", slab, None, solid_pieces=[slab], piece_names=["object 1"])
        b = Body("b", crumb, None, solid_pieces=[crumb], piece_names=["object 2"])
        asm = RigidAssembler([a, b], log=lambda *x: None)
        for x in (a, b):
            x.fields(1.0)
            x.placed = True
        self.assertEqual(len(asm._components()), 1)

    def test_a_rod_is_turned_to_bridge_a_diagonal_gap(self):
        c, sn = np.cos(np.pi / 4), np.sin(np.pi / 4)
        R = np.array([[1, 0, 0], [0, c, -sn], [0, sn, c]])                    # the whole scene tilted 45 degrees
        def tilted(m):
            m = centred(m)
            m.vertices = m.vertices @ R.T
            return m
        objs = [saved_obj(1, tilted(box((20, 20, 10))), 1.0, (300, 0, 0), R @ [0, 0, 5], "raw"),
                saved_obj(2, tilted(box((4, 4, 6))), 1.0, (300, 0, 0), R @ [0, 0, 34], "raw"),
                saved_obj(3, box((3, 3, 20.4)), 1.0, (500, 0, 0), (0, 0, 0), "raw"),     # stored upright
                saved_obj(4, box((8, 8, 8)), 1.0, (500, 0, 0), (0, 0, 0), "raw")]
        path = write_saved_assembly_3mf(temp_dir(self) / "diag.3mf", objs)
        r = assemble_project(str(path), str(path.parent / "out"), log=lambda *a: None, effort="fast")
        rod = next(g for g in r["groups"] if g["members"] == [3])
        self.assertEqual(rod.get("tie_break"), "bridge")
        self.assertIn("orientation", rod)                                      # turned off the coordinate axes


class SourceSceneTests(unittest.TestCase):
    """Parts whose recorded source offsets rebuild one modelling scene, in a saved view that is a default row."""

    def decode(self, centres, pair=True, pair_at=((0, 0, 3), (0, 0, 9))):
        from p3d.assembly.saved import decode_saved_groups
        objs = []
        for k, c in enumerate(centres):                      # each in its own spot of the row, no saved offset
            c, size = c if len(c) == 2 else (c, (10, 10, 10))
            o = saved_obj(k + 1, box(size), 1.0, (100 * k, 300, 0), (0, 0, 0), "raw")
            o["source"] = c
            objs.append(o)
        if pair:                                             # two pieces sharing one saved origin (split shoes)
            objs += [saved_obj(20, box((6, 6, 6)), 1.0, (900, 0, 0), pair_at[0], "raw"),
                     saved_obj(21, box((6, 6, 6)), 1.0, (900, 0, 0), pair_at[1], "raw")]
        self.path = path = write_saved_assembly_3mf(temp_dir(self) / "scene.3mf", objs)
        proj = BambuProject(str(path))
        return decode_saved_groups(proj, {v.object_id: [(v.mesh, v.component_matrix)] for v in proj.volumes})

    def test_joined_imports_meeting_at_a_spot_are_no_judgment_item(self):
        # A raised emblem meets the chest 0.51 mm deep on 0.056 % of the samples: a spot, as placed; a wider or a
        # deeper overlap is still judged
        from p3d.assembly.grouped import _joined_spot
        self.assertTrue(_joined_spot({"max_overlap_mm": 0.51, "overlap_beyond_line_width_fraction": 0.00056}, 0.42))
        self.assertFalse(_joined_spot({"max_overlap_mm": 0.51, "overlap_beyond_line_width_fraction": 0.004}, 0.42))
        self.assertFalse(_joined_spot({"max_overlap_mm": 1.5, "overlap_beyond_line_width_fraction": 0.0002}, 0.42))

    def test_overlaps_inside_a_source_unit_are_audited(self):
        # block 3 sinks 2 mm into block 2: under the overlap cutoff, so a unit, but its parts are still checked
        groups, report = self.decode([(5, 5, 5), (15, 5, 5), (23, 5, 5), (33, 5, 5)], pair=False)
        self.assertEqual(groups[0].convention, "source")
        r = assemble_project(str(self.path), str(self.path.parent / "out"), log=lambda *a: None, effort="fast")
        self.assertEqual(r["status"], "needs_judgment")
        self.assertTrue(any("imports joined into one frame" in j for j in r["judgment_items"]))

    def test_a_source_scene_that_knits_is_one_rigid_unit(self):
        groups, report = self.decode([(5, 5, 5), (15, 5, 5), (25, 5, 5), (35, 5, 5)])
        self.assertEqual(groups[0].members, [1, 2, 3, 4])
        self.assertEqual(groups[0].convention, "source")
        self.assertIn([20, 21], [g.members for g in groups])            # the saved pair stays its own unit
        # the matrix reading is always considered; with identity volume matrices it is the offset reading
        self.assertEqual(report["source_unit"][1], {"reading": "matrix", "same_as": "offset"})
        proj_centres = [groups[0].poses[o][:3, 3] for o in groups[0].members]
        np.testing.assert_allclose(proj_centres[1] - proj_centres[0], [10, 0, 0], atol=1e-6)

    def test_a_part_with_no_saved_offset_that_knits_a_saved_pair_still_joins_its_source_scene(self):
        # part 1 has no saved offset; posed at its own origin it touches the saved pair, so the shared-frame join
        # takes it in. Its recorded source offset puts it in the scene with 2-4: that unit is the stronger evidence
        groups, report = self.decode([(5, 5, 5), (15, 5, 5), (25, 5, 5), (35, 5, 5)],
                                     pair_at=((8, 0, 0), (0, 8, 0)))   # the pair apart; part 1 joins them
        self.assertEqual(report["shared_frame"][0]["joined"][0]["members"], [1])   # the join did take it
        self.assertEqual((groups[0].members, groups[0].convention), ([1, 2, 3, 4], "source"))
        self.assertIn([20, 21], [g.members for g in groups])            # the saved pair stays its own unit
        self.assertNotIn("shared_frame", next(g for g in groups if g.members == [20, 21]).evidence)

    def test_an_export_batch_that_falls_apart_is_no_unit(self):
        groups, report = self.decode([(0, 0, 0), (100, 0, 0), (200, 0, 0), (300, 0, 0)])
        self.assertFalse(any(g.convention == "source" for g in groups))
        self.assertEqual(report["source_unit"][0]["refused"], "too few parts in one piece")

    def test_parts_running_through_each_other_are_no_unit(self):
        groups, report = self.decode([(5, 5, 5), (15, 5, 5), ((15, 5, 8), (4, 4, 16)), (25, 5, 5)])  # a bar into 2
        self.assertFalse(any(g.convention == "source" for g in groups))
        self.assertEqual(report["source_unit"][0]["refused"], "parts run through each other")

    def test_a_scene_running_a_quarter_into_itself_is_no_unit(self):
        # Three kit plates, read as one source scene, run 27% of a plate's surface into another; a
        # bar sunk to that share is refused (SRC_OVERLAP 0.2), one sunk less is still a unit
        groups, report = self.decode([(5, 5, 5), (15, 5, 5), ((15, 5, 12), (4, 4, 8)), (25, 5, 5)], pair=False)
        self.assertGreater(report["source_unit"][0]["worst_overlap"], 0.2)
        self.assertEqual(report["source_unit"][0]["refused"], "parts run through each other")
        self.assertFalse(any(g.convention == "source" for g in groups))
        groups, report = self.decode([(5, 5, 5), (15, 5, 5), ((15, 5, 13), (4, 4, 8)), (25, 5, 5)], pair=False)
        self.assertEqual(groups[0].convention, "source")

    def test_coincident_parts_inside_a_source_unit_are_audited(self):
        # part 4 is a copy of part 2 in the same place: no surface sample of either is inside the other
        groups, report = self.decode([(5, 5, 5), (15, 5, 5), (25, 5, 5), (15, 5, 5)], pair=False)
        self.assertEqual(groups[0].convention, "source")
        r = assemble_project(str(self.path), str(self.path.parent / "out"), log=lambda *a: None, effort="fast")
        self.assertEqual(r["status"], "needs_judgment")
        self.assertTrue(any("volume" in j for j in r["judgment_items"]))

    def test_a_placement_the_whole_model_checks_flag_goes_on_to_the_graph(self):
        from unittest import mock
        self.decode([(5, 5, 5), (15, 5, 5), (25, 5, 5), (35, 5, 5)], pair=False)
        r = assemble_project(str(self.path), str(self.path.parent / "out"), log=lambda *a: None, effort="fast")
        self.assertEqual(r["status"], "solved")
        self.assertNotIn("graph_stage", r)                              # solved: the graph had nothing to do
        flagged = (["parts are likely misplaced"], {"stands": {}, "flat_faces": {}})
        with mock.patch("p3d.assembly.whole.whole_model_items", return_value=flagged):
            r = assemble_project(str(self.path), str(self.path.parent / "out2"), log=lambda *a: None, effort="fast")
        self.assertEqual(r["status"], "needs_judgment")
        self.assertIn("graph_stage", r)                                 # judged before the stage choice: graph ran

    def test_a_scene_smaller_than_the_saved_frame_is_not_adopted(self):
        groups, report = self.decode([(5, 5, 5), (15, 5, 5), (25, 5, 5)], pair=False)
        self.assertEqual(groups[0].members, [1, 2, 3])                  # three parts and no saved frame: adopted
        objs_big = [saved_obj(30 + k, box((6, 6, 6)), 1.0, (900, 0, 0), (0, 0, 3 + 6 * k), "raw") for k in range(4)]
        from p3d.assembly.saved import decode_saved_groups
        objs = []
        for k, c in enumerate([(5, 5, 5), (15, 5, 5), (25, 5, 5)]):
            o = saved_obj(k + 1, box((10, 10, 10)), 1.0, (100 * k, 300, 0), (0, 0, 0), "raw")
            o["source"] = c
            objs.append(o)
        path = write_saved_assembly_3mf(temp_dir(self) / "big.3mf", objs + objs_big)
        proj = BambuProject(str(path))
        groups, report = decode_saved_groups(proj, {v.object_id: [(v.mesh, v.component_matrix)] for v in proj.volumes})
        self.assertFalse(any(g.convention == "source" for g in groups))  # a saved frame of four relates more


def prism_apex_down(length=40.0, side=12.0):
    """A triangular prism along Y with one edge down: no face within 45 degrees of straight down."""
    from p3d.mesh.model import Mesh
    h = side * np.sqrt(3) / 2
    tri = [(0, 0), (-side / 2, h), (side / 2, h)]                       # (x, z): apex at the bottom
    v = [(x, y, z) for y in (0, length) for x, z in tri]
    f = [(0, 2, 1), (3, 4, 5), (0, 1, 4), (0, 4, 3), (1, 2, 5), (1, 5, 4), (2, 0, 3), (2, 3, 5)]
    m = Mesh(np.array(v, float), np.array(f))
    if m.volume < 0:
        m.faces = m.faces[:, ::-1]
    return m


class WholeModelTests(unittest.TestCase):
    def test_stands_upright_or_not(self):
        from p3d.assembly.whole import stands
        self.assertTrue(stands({1: box((10, 10, 30))})["stands"])
        self.assertFalse(stands({1: prism_apex_down()})["stands"])
        up = np.array([[1.0, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
        self.assertTrue(stands({1: prism_apex_down().apply_transform(up)})["stands"])

    def test_bare_flat_faces(self):
        from p3d.assembly.whole import bare_share
        flush = bare_share({1: box((10, 10, 10)), 2: box((10, 10, 10), origin=(10, 0, 0))})
        apart = bare_share({1: box((10, 10, 10)), 2: box((10, 10, 10), origin=(30, 0, 0))})
        self.assertAlmostEqual(apart["bare_share"], 1.0, places=2)
        self.assertAlmostEqual(flush["bare_share"], 0.74, delta=0.03)   # the touching faces and 1 mm beside them

    def test_negative_volumes_are_not_material(self):
        from p3d.assembly.whole import _cut_mass, stands
        cutter = box((5, 20, 20), origin=(0, -5, -5))
        V, c = _cut_mass(box((10, 10, 10)), [cutter], seed=0)
        self.assertAlmostEqual(V, 500, delta=25)                         # half the block is cut away
        np.testing.assert_allclose(c, [2.5, 5, 5], atol=0.3)
        V2, _ = _cut_mass(box((10, 10, 10)), [cutter, box((5, 20, 20), origin=(0, -5, -5))], seed=0)
        self.assertAlmostEqual(V2, V, delta=1e-6)                        # overlapping cutters remove it once
        # a block with a slab overhanging one side stands on its full base; with the base cut away to a 2 mm foot
        # on the other side, its weight is beyond the foot and it would tip far over
        block, slab = box((10, 10, 30)), box((20, 10, 2), origin=(0, 0, 30))
        self.assertTrue(stands({1: block, 2: slab})["stands"])
        self.assertFalse(stands({1: block, 2: slab}, {1: [box((9, 12, 10), origin=(2, -1, -1))]})["stands"])

    def test_a_face_a_cutter_makes_is_material_boundary(self):
        from p3d.assembly.whole import stands
        # the lower half cut away leaves no solid vertex below z = 15: the cut face is what it stands on
        st = stands({1: box((10, 10, 30))}, {1: [box((20, 20, 16), origin=(-5, -5, -1))]})
        self.assertTrue(st["stands"])
        self.assertAlmostEqual(st["offset"], 15.0, delta=0.05)

    def test_far_apart_cutters_each_get_their_samples(self):
        from p3d.assembly.whole import _cut_mass
        from p3d.mesh.model import Mesh
        # two blocks 200 mm apart in one part, each cut in half by its own cutter: 500 mm3 each
        solid = Mesh.concatenate([box((10, 10, 10)), box((10, 10, 10), origin=(200, 0, 0))])
        cuts = [box((5, 20, 20), origin=(0, -5, -5)), box((5, 20, 20), origin=(200, -5, -5))]
        V, c = _cut_mass(solid, cuts, seed=0)
        self.assertAlmostEqual(V, 1000, delta=40)
        np.testing.assert_allclose(c, [102.5, 5, 5], atol=1.0)

    def test_a_huge_through_cut_still_leaves_its_face(self):
        from p3d.assembly.whole import stands
        # the cutter is a 1 m slab: the face it cuts is a 100 mm2 sliver of its surface, sampled all the same
        st = stands({1: box((10, 10, 30))}, {1: [box((1000, 1000, 16), origin=(-495, -495, -1))]})
        self.assertTrue(st["stands"])
        self.assertAlmostEqual(st["offset"], 15.0, delta=0.05)

    def test_a_face_cut_by_a_negative_volume_covers_its_neighbour(self):
        from p3d.assembly.whole import bare_share
        from unittest import mock
        from p3d.assembly import whole
        # block 2 is cut flat at z = 12 and block 1 sits on that cut face: its bottom is covered by the cut face
        parts = {1: box((20, 20, 10), origin=(0, 0, 12)), 2: box((20, 20, 20), origin=(0, 0, 0))}
        cut = {2: [box((30, 30, 9), origin=(-5, -5, 12))]}
        with mock.patch.object(whole, "_cut_faces", lambda *a: np.zeros((0, 3))):
            without = bare_share(parts, cut)["bare_share"]              # the cut face left out of the covering
        self.assertLess(bare_share(parts, cut)["bare_share"], without - 0.05)

    def test_every_part_keeps_its_hull_vertices(self):
        from p3d.assembly import whole
        from p3d.mesh.model import Mesh
        # a fine part above a plain base: each part's hull vertices are kept, so the base's corners are never lost
        rng = np.random.default_rng(0)
        cloud = rng.normal(size=(20000, 3))
        cloud = 5 * cloud / np.linalg.norm(cloud, axis=1)[:, None] + [5, 5, 20]
        from scipy.spatial import ConvexHull
        h = ConvexHull(cloud)
        ball = Mesh(cloud, h.simplices)
        _, _, X = whole._material(box((10, 10, 2)), [], 0)
        self.assertEqual(len(X), 8)
        st = whole.stands({1: box((10, 10, 2)), 2: ball})
        self.assertTrue(st["stands"])
        self.assertAlmostEqual(st["offset"], 0.0, delta=1e-6)

    def test_surface_a_cutter_removed_covers_nothing(self):
        from p3d.assembly.whole import bare_share
        # block 2 sits on block 1, but its bottom 2 mm is a negative volume: block 1's top is 2 mm from material
        parts = {1: box((20, 20, 10)), 2: box((20, 20, 10), origin=(0, 0, 10))}
        cut = {2: [box((30, 30, 3), origin=(-5, -5, 9))]}
        self.assertGreater(bare_share(parts, cut)["bare_share"], bare_share(parts)["bare_share"] + 0.1)

    def test_a_split_objects_cutters_follow_each_piece(self):
        from types import SimpleNamespace
        from p3d.assembly.pipeline import _judge_whole
        # object 1 in two pieces placed apart, its negative volume cutting piece 2's lower half: under piece 2's
        # pose, the cut face is what that piece rests on
        piece = lambda k: SimpleNamespace(object_id=1, part_id=k, is_model=True, subtype="normal_part",
                                          mesh=box((10, 10, 30)), component_matrix=np.eye(4))
        cutter = SimpleNamespace(object_id=1, part_id=3, is_model=False, subtype="negative_part",
                                 mesh=box((20, 20, 16), origin=(-5, -5, -1)), component_matrix=np.eye(4))
        far = T(1.0, (40, 0, 0))
        report = {"status": "solved", "accepted": True}
        _judge_whole(report, SimpleNamespace(volumes=[piece(1), piece(2), cutter]),
                     {"poses": {}, "volume_poses": {(1, 1): I, (1, 2): far}})
        self.assertIn("whole_model", report)
        # both pieces lose their lower half (the cutter follows each piece): the whole stands on z = 15
        self.assertAlmostEqual(report["whole_model"]["stands"]["offset"], 15.0, delta=0.05)

    def test_a_graph_is_turnable_only_when_rooted_in_the_source_frame(self):
        from types import SimpleNamespace
        from p3d.assembly.pipeline import _rooted_in_source
        vol = lambda o, off: SimpleNamespace(object_id=o, is_model=True, source_offset=off,
                                             component_matrix=np.eye(4), volume_matrix=np.eye(4))
        proj = SimpleNamespace(volumes=[vol(1, np.array([5.0, 0, 0])), vol(2, np.array([0, 9.0, 0])), vol(3, None)])
        at = T(1.0, (5, 0, 0))
        self.assertTrue(_rooted_in_source(proj, {"root": [1]}, {"poses": {1: at, 2: I}}))
        self.assertFalse(_rooted_in_source(proj, {"root": [1]}, {"poses": {1: T(1.0, (6, 0, 0))}}))  # moved
        self.assertFalse(_rooted_in_source(proj, {"root": [3]}, {"poses": {3: I}}))                  # no offset
        self.assertFalse(_rooted_in_source(proj, {"root": [1, 2]}, {"poses": {1: at, 2: I}}))         # 2 is not at its offset

    def test_the_resting_face_is_the_one_excluded(self):
        from p3d.assembly.whole import bare_share
        parts = {1: box((10, 10, 10)), 2: box((10, 10, 10), origin=(30, 0, 0))}
        side = {"normal": [-1.0, 0, 0], "offset": 0.0}                  # resting on its x = 0 face
        self.assertEqual(bare_share(parts)["faces"], 10)                # both bottoms rest on z = 0
        self.assertEqual(bare_share(parts, rest=side)["faces"], 11)      # 12 faces less the one at x = 0

    def test_separately_placed_pieces_are_judged_apart(self):
        from types import SimpleNamespace
        from p3d.assembly.pipeline import _judge_whole
        vols = [SimpleNamespace(object_id=1, part_id=k, is_model=True, subtype="normal_part", mesh=box((10, 10, 10)),
                                component_matrix=np.eye(4)) for k in (1, 2)]
        far = T(1.0, (30, 0, 0))
        report = {"status": "solved", "accepted": True}
        _judge_whole(report, SimpleNamespace(volumes=vols), {"poses": {}, "volume_poses": {(1, 1): I, (1, 2): far}})
        self.assertGreater(report["whole_model"]["flat_faces"]["faces"], 0)

    def test_a_result_standing_only_tipped_is_turned_to_stand_level(self):
        # a display base square to Y (a sculpting tool's scene) under a tapering slab running off it at a slant:
        # Z-up its hull rests on the slanted underside, 14 deg tipped; turned so the base is down it stands level
        from types import SimpleNamespace
        from p3d.assembly.pipeline import _judge_whole
        from p3d.mesh.model import Mesh
        from scipy.spatial import ConvexHull
        slant = 60 * np.tan(np.radians(14))
        pts = np.array([(x, 0, z) for x in (0, 40) for z in (0, 40)]
                       + [(x, 60, z + slant) for x in (10, 30) for z in (0, 30)], float)
        hull, mid = ConvexHull(pts), pts.mean(0)
        faces = [f if np.dot(np.cross(pts[f[1]] - pts[f[0]], pts[f[2]] - pts[f[0]]), pts[f[0]] - mid) > 0 else f[::-1]
                 for f in hull.simplices]                                 # outward
        m = Mesh(pts, np.array(faces))
        proj = SimpleNamespace(volumes=[SimpleNamespace(object_id=1, part_id=1, is_model=True, subtype="normal_part",
                                                        mesh=m, component_matrix=np.eye(4))])
        report, shown = {"status": "solved", "accepted": True, "poses": {"1": I.tolist()}}, {"poses": {1: I}}
        _judge_whole(report, proj, shown)                                # not built on source offsets: still turned
        self.assertEqual(report["status"], "solved")
        self.assertLessEqual(report["whole_model"]["stands"]["tilt_deg"], 1.0)
        self.assertTrue(report["up_axis"]["axis"].startswith("+Y"), report["up_axis"]["axis"])
        # not rooted in the source scene: the report's other coordinates are the result's own, not the scene's
        self.assertIn("the result", report["up_axis"]["axis"])
        self.assertIn("the result's own frame", report["up_axis"]["source_frame"])
        np.testing.assert_allclose(shown["poses"][1][:3, 1], [0, 0, 1], atol=1e-9)

    def test_a_source_scene_lying_down_is_turned_y_up(self):
        from types import SimpleNamespace
        from p3d.assembly.pipeline import _judge_whole
        m = prism_apex_down()
        proj = SimpleNamespace(volumes=[SimpleNamespace(object_id=1, part_id=1, is_model=True, subtype="normal_part",
                                                        mesh=m, component_matrix=np.eye(4))])
        report, shown = {"status": "solved", "accepted": True, "poses": {"1": I.tolist()}}, {"poses": {1: I}}
        _judge_whole(report, proj, dict(shown))
        self.assertEqual(report["status"], "needs_judgment")            # not turnable: it does not stand
        self.assertTrue(any("does not stand upright" in j for j in report["judgment_items"]))
        report = {"status": "solved", "accepted": True, "poses": {"1": I.tolist()}}
        shown = {"poses": {1: I}}
        _judge_whole(report, proj, shown, turnable=True)
        self.assertEqual(report["status"], "solved")
        self.assertIn("up_axis", report)
        self.assertIn("the source scene's frame", report["up_axis"]["source_frame"])   # what was not turned
        np.testing.assert_allclose(np.array(report["poses"]["1"])[:3, 1], [0, 0, 1], atol=1e-9)   # +Y now up
        np.testing.assert_allclose(shown["poses"][1][:3, 1], [0, 0, 1], atol=1e-9)
