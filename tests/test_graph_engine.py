"""The assembly-graph stage: end to end on a synthetic socket and peg, its report and preview contract, and when
the single engine path runs it."""
import json
import tempfile
from types import SimpleNamespace
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from p3d.assembly import graph
from p3d.assembly import pipeline
from p3d.assembly.params import DEFAULT, using
from p3d.assembly.pipeline import assemble_project
from p3d.threemf.bambu_project import BambuProject
from p3d.mesh.model import Mesh
from p3d.mesh.sdf import SDF
from p3d.assembly.rigid import area_samples
from tests.helpers import (blocks, box, centred, cylinder, temp_dir, write_bambu_like_3mf,
                           write_saved_assembly_3mf)
from tests.test_rigid_assembly import I, saved_obj


def socket_project(root: Path) -> Path:
    """A base whose socket is a negative volume, a box saved in its frame but floating, and a loose peg."""
    base, hole = centred(box((20, 20, 10))), cylinder(3.0, 6.0, axis=2)
    hole.vertices = hole.vertices + [0, 0, 2.0]                              # opens on the top face (z = 5)
    first = {"id": 1, "parts": [(base, I, "normal_part"), (hole, I, "negative_part")],
             "saved": np.eye(4), "offset": np.array([0, 0, 5.0])}
    first["saved"][:3, 3] = [300, 0, 5]
    return write_saved_assembly_3mf(root / "socket.3mf", [
        first,
        saved_obj(2, box((6, 6, 6)), 1.0, (300, 0, 0), (40, 0, 3), "raw"),
        saved_obj(3, cylinder(2.85, 8.0, axis=2), 1.0, (500, 0, 0), (0, 0, 0), "raw")])


def graph_stage(src: Path, d: Path, graph_out=None, audit=True, diagnostic_preview=False, preview=True):
    """The graph stage on its own, as the engine runs it once placement leaves a result unaccepted."""
    full = BambuProject(str(src), include_modifiers=True)
    gdir = Path(graph_out) if graph_out else None
    r, shown = pipeline._graph_stage(full, str(src), lambda *a: None, time.time(), gdir, audit=audit)
    if preview:
        (d / "out").mkdir(parents=True, exist_ok=True)
        pipeline._write_preview(r, full, str(src), d / "out", diagnostic_preview, **shown)
    return r


class GraphEngineTests(unittest.TestCase):
    def test_peg_joins_a_socket_made_by_a_negative_volume_on_a_one_part_root(self):
        with tempfile.TemporaryDirectory() as d:
            src = socket_project(Path(d))
            r = graph_stage(src, Path(d), graph_out=str(Path(d) / "graph"))
            self.assertEqual(r["root"], [1])                  # the floating box is not trusted as root
            peg = next(e for e in r["tree"] if e["child"] == 3)
            self.assertEqual((peg["parent"], peg["source"]), (1, "joint"))
            self.assertTrue(peg["evidence"]["sites"][1].startswith("pocket"))   # the cutter's space is a pocket
            self.assertGreater(peg["evidence"]["fill_parent_pocket"], 0.5)
            self.assertEqual(r["collisions"], [])             # seated in the cavity, not inside the material
            self.assertTrue((Path(d) / "graph" / "graph.html").exists())

    def test_a_floating_piece_of_an_import_in_the_root_keeps_its_saved_place(self):
        # a statue's base saved apart from the figure (the cloud between them is another import): its offset from
        # the figure's pieces is the source file's own, so it stays in the root; another file's floating part does not
        def named(o, size, centre, name):
            obj = saved_obj(o, box(size), 1.0, (300, 0, 0), centre, "raw")
            obj["parts"] = [(*obj["parts"][0], "part")]       # the object, not its part, carries the file name
            obj["name"] = name
            return obj
        with tempfile.TemporaryDirectory() as d:
            src = write_saved_assembly_3mf(Path(d) / "statue.3mf", [
                named(1, (20, 20, 10), (0, 0, 5), "Statue.stl_1"), named(2, (10, 10, 10), (0, 0, 15), "Statue.stl_2"),
                named(3, (30, 30, 6), (0, 0, -40), "Statue.stl_3"), named(4, (6, 6, 6), (60, 0, 3), "Rock.stl_1")])
            r = graph_stage(src, Path(d), preview=False)
            self.assertEqual(sorted(r["root"]), [1, 2, 3])
            self.assertEqual(r["root_report"]["import_kept"], [[3]])
            self.assertEqual(r["root_report"]["floating"], [[4]])

    def test_floating_pieces_of_a_file_laid_out_for_printing_are_not_kept_by_its_name(self):
        # a tail file's sections laid apart on the plate: one touches the figure, three float. Most of the file
        # floats, so it is a print layout, not a scene: its floating sections are left to the graph
        def named(o, size, centre, name):
            obj = saved_obj(o, box(size), 1.0, (300, 0, 0), centre, "raw")
            obj["parts"] = [(*obj["parts"][0], "part")]
            obj["name"] = name
            return obj
        with tempfile.TemporaryDirectory() as d:
            src = write_saved_assembly_3mf(Path(d) / "tail.3mf", [
                named(1, (20, 20, 10), (0, 0, 5), "Body.stl_1"), named(2, (10, 10, 10), (0, 0, 15), "Tail.stl_1"),
                named(3, (8, 8, 8), (40, 0, 4), "Tail.stl_2"), named(4, (8, 8, 8), (60, 0, 4), "Tail.stl_3"),
                named(5, (8, 8, 8), (80, 0, 4), "Tail.stl_4")])
            r = graph_stage(src, Path(d), preview=False)
            self.assertEqual(sorted(r["root"]), [1, 2])
            self.assertEqual(r["root_report"]["import_kept"], [])
            self.assertEqual(sorted(r["root_report"]["floating"]), [[3], [4], [5]])

    def test_a_piece_turned_by_hand_does_not_make_its_file_a_print_layout(self):
        # the statue's base floats in its file's frame; another piece of the file was turned by hand and is left to
        # the graph. Only pieces that could keep the file's place count, so the base is still kept
        def named(o, size, centre, name):
            obj = saved_obj(o, box(size), 1.0, (300, 0, 0), centre, "raw")
            obj["parts"] = [(*obj["parts"][0], "part")]
            obj["name"] = name
            return obj
        turned = named(5, (8, 8, 8), (60, 0, 3), "Statue.stl_4")
        turned["saved"] = turned["saved"].copy()
        turned["saved"][:3, :3] = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
        with tempfile.TemporaryDirectory() as d:
            src = write_saved_assembly_3mf(Path(d) / "statue.3mf", [
                named(1, (20, 20, 10), (0, 0, 5), "Statue.stl_1"), named(2, (10, 10, 10), (0, 0, 15), "Statue.stl_2"),
                named(3, (30, 30, 6), (0, 0, -40), "Statue.stl_3"), turned])
            r = graph_stage(src, Path(d), preview=False)
            self.assertEqual(sorted(r["root"]), [1, 2, 3])
            self.assertEqual(r["root_report"]["import_kept"], [[3]])

    def test_a_floating_piece_re_centred_or_turned_by_hand_is_not_kept_by_its_name(self):
        # pieces of the statue's file, but one with no offset (a Boolean edit re-centred it: its mesh is where it is)
        # and one turned unlike the figure's pieces: neither place is the file's own, so both are left to the graph
        def named(o, size, centre, name):
            obj = saved_obj(o, box(size), 1.0, (300, 0, 0), centre, "raw")
            obj["parts"] = [(*obj["parts"][0], "part")]
            obj["name"] = name
            return obj
        recentred = named(3, (30, 30, 6), (0, 0, 0), "Statue.stl_3")
        recentred["parts"] = [(centred(box((30, 30, 6))).apply_translation((0, 0, -40)), I, "normal_part", "part")]
        turned = named(5, (8, 8, 8), (60, 0, 3), "Statue.stl_4")
        turned["saved"] = turned["saved"].copy()
        turned["saved"][:3, :3] = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
        with tempfile.TemporaryDirectory() as d:
            src = write_saved_assembly_3mf(Path(d) / "statue.3mf", [
                named(1, (20, 20, 10), (0, 0, 5), "Statue.stl_1"), named(2, (10, 10, 10), (0, 0, 15), "Statue.stl_2"),
                recentred, turned])
            r = graph_stage(src, Path(d), preview=False)
            self.assertEqual(sorted(r["root"]), [1, 2])
            self.assertEqual(r["root_report"]["import_kept"], [])
            self.assertEqual(sorted(r["root_report"]["floating"]), [[3], [5]])

    def test_a_sunk_piece_of_an_import_in_the_root_that_still_shows_is_kept_as_an_inlay(self):
        # a 6 mm light set 4 mm into the statue's top (61% of its surface inside: sunk) keeps its file's place when
        # it is another import of a joined frame (its overlap is then judged as the joined imports', not as a
        # collision); another file's piece set in the same way stays sunk, and a piece buried whole stays out
        from p3d.assembly import saved

        def named(o, size, centre, name):
            obj = saved_obj(o, box(size), 1.0, (300, 0, 0), centre, "raw")
            obj["parts"] = [(*obj["parts"][0], "part")]
            obj["name"] = name
            return obj
        decode = saved.decode_saved_groups

        def joined_light(*a, **k):
            groups, report = decode(*a, **k)
            for g in groups:
                if 3 in g.members:
                    g.evidence = {**g.evidence, "shared_frame": [{"members": [3]}]}
            return groups, report
        with tempfile.TemporaryDirectory() as d:
            src = write_saved_assembly_3mf(Path(d) / "statue.3mf", [
                named(1, (40, 40, 10), (0, 0, 5), "Statue.stl_1"), named(2, (10, 10, 10), (0, 0, 15), "Statue.stl_2"),
                named(3, (6, 6, 6), (12, 12, 9), "Statue.stl_3"), named(4, (4, 4, 4), (-12, 12, 4), "Statue.stl_4"),
                named(5, (6, 6, 6), (-12, -12, 9), "Rock.stl_1")])
            with patch.object(saved, "decode_saved_groups", joined_light):
                r = graph_stage(src, Path(d), preview=False)
            self.assertIn(3, r["root"])
            self.assertEqual(r["root_report"]["import_inlays"], [3])
            self.assertEqual(sorted(int(o) for o in r["root_report"]["sunk"]), [5])
            self.assertNotIn(4, r["root"])
            self.assertFalse(any("#3" in c["part"] or "#3" in c["other"] for c in r["collisions"]))
            # in an ordinary saved frame the same overlap would be a collision: the light stays sunk
            r = graph_stage(src, Path(d), preview=False)
            self.assertNotIn(3, r["root"])
            self.assertEqual(r["root_report"]["import_inlays"], [])

    def test_each_joint_search_reports_its_progress_and_stage_times(self):
        with tempfile.TemporaryDirectory() as d:
            src = socket_project(Path(d))
            seen = []
            graph.assemble_graph(BambuProject(str(src), include_modifiers=True), log=lambda *a: None,
                                 progress=lambda p: seen.append(json.loads(json.dumps(p))))
        # the peg (3) is searched against the free parts, then, held by nothing solid, against the root's box; each
        # pass is checkpointed before its searches start and after each one. Whether the box (2) shows a feature
        # depends on the platform's floating point (arm64 finds one peg on it): searched or not, it is reached
        runs = [[(x["part"], x["pass"]) for x in p["joint_searches"]] for p in seen]
        for before, after in zip(runs, runs[1:]):
            self.assertEqual(after[:len(before)], before)                 # searches are only ever appended
        self.assertLessEqual({(3, "first"), (3, "widened")}, set(runs[-1]))
        self.assertIn(3, seen[0]["remaining"])
        wide = runs[-1].index((3, "widened"))
        start = [p for p, r in zip(seen, runs) if len(r) == wide][-1]     # the widened pass, before its first search
        self.assertIn(3, start["remaining"])
        if all(part != 2 for part, _ in runs[-1]):
            self.assertEqual(runs[0], [])                                 # a featureless part reports progress too
        self.assertEqual(seen[-1]["remaining"], [])
        widened = seen[-1]["joint_searches"][wide]
        self.assertGreater(widened["candidates"], 0)
        self.assertGreater(widened["stages"]["coarse"]["tried"], 0)

    def cut_project(self, d: Path, holes: tuple = (), scale: float = 1.0) -> tuple:
        """A tapered prism of an irregular section cut across: the two pieces sit apart in a default row (no saved
        frame relates them) and the top piece is stored upside down, as it would print on its cut face. ``holes``:
        dowel holes (negative volumes) opening on the cut face, as (piece, x, y) in the prism's frame. ``scale``: the
        pieces scaled down (without holes), a small part cut in two."""
        lower, upper = cut_prism()
        if scale != 1.0:
            lower.vertices = lower.vertices * scale
            upper.vertices = upper.vertices * scale
        flip = np.diag([1.0, -1.0, -1.0, 1.0])
        parts = {"lower": [(centred(lower), I, "normal_part")],
                 "upper": [(centred(upper).apply_transform(flip), I, "normal_part")]}
        for piece, x, y in holes:
            hole = cylinder(2.5, 6.0, axis=2)                                      # 6 mm deep, its mouth on the cut
            if piece == "lower":
                hole.vertices = hole.vertices + (np.array([x, y, 9.0]) - lower.bounds.mean(0))
            else:
                hole.vertices = hole.vertices + (np.array([x, y, 15.0]) - upper.bounds.mean(0))
                hole.apply_transform(flip)
            parts[piece].append((hole, I, "negative_part"))
        src = write_saved_assembly_3mf(d / "cut.3mf", [
            {"id": 1, "parts": parts["lower"], "saved": shifted(100), "offset": np.zeros(3)},
            {"id": 2, "parts": parts["upper"], "saved": shifted(200), "offset": np.zeros(3)}])
        return src, lower, upper, flip

    def test_without_a_saved_frame_a_cut_is_put_back_together_by_its_faces(self):
        with tempfile.TemporaryDirectory() as d:
            src, lower, upper, flip = self.cut_project(Path(d), holes=(("lower", 2.0, 1.0), ("upper", 2.0, 1.0)))
            r = graph_stage(src, Path(d), graph_out=str(Path(d) / "graph"))
            self.assertEqual(r["root"], [1])                              # the larger piece
            edge = next(e for e in r["tree"] if e["child"] == 2)
            self.assertEqual((edge["parent"], edge["source"]), (1, "cut"))
            self.assertLess(edge["evidence"]["outline_distance"], graph.OUTLINE_MATCH)
            self.assertTrue(edge["evidence"]["connector"])                # the two dowel holes meet
            self.assertEqual(r["status"], "solved")
            # put back as cut: the upper piece's corners where they were relative to the lower piece's
            P = {int(k): np.array(v) for k, v in r["poses"].items()}
            got = centred(upper).apply_transform(flip).apply_transform(P[2]).vertices
            want = (upper.vertices - lower.bounds.mean(0)) @ P[1][:3, :3].T + P[1][:3, 3]
            self.assertLess(float(np.abs(got - want).max()), 0.3)

    def test_an_irregular_outline_matched_one_way_only_proves_its_cut(self):
        # no dowel, but a large irregular section fits its twin face closely, one way only, and no other face: a
        # fingerprint of the cut
        with tempfile.TemporaryDirectory() as d:
            src, *_ = self.cut_project(Path(d))
            r = graph_stage(src, Path(d), preview=False)
            edge = next(e for e in r["tree"] if e["child"] == 2)
            self.assertEqual((edge["parent"], edge["source"]), (1, "cut"))
            self.assertTrue(edge["evidence"]["fingerprint"])
            self.assertEqual(r["status"], "solved")

    def test_matching_flat_faces_alone_put_a_cut_back_but_need_judgment(self):
        # a dowel hole on one face with nothing across from it, or two holes the pose leaves apart, say the faces
        # meet otherwise however closely their outlines fit: the pieces are put together, and the verdict leaves
        # the call to a person
        for holes in [(("lower", 2.0, 1.0),), (("lower", 2.0, 1.0), ("upper", -4.0, -2.0))]:
            with self.subTest(holes=holes), tempfile.TemporaryDirectory() as d:
                src, *_ = self.cut_project(Path(d), holes=holes)
                r = graph_stage(src, Path(d), preview=False)
                edge = next(e for e in r["tree"] if e["child"] == 2)
                self.assertEqual((edge["parent"], edge["source"]), (1, "cut"))
                self.assertFalse(edge["evidence"]["connector"])
                self.assertGreater(graph.own_score(edge), graph.SOLID)      # a close fit, and still not proof
                self.assertEqual(r["status"], "needs_judgment")
                self.assertTrue(any("flat faces only" in j for j in r["judgment_items"]), r["judgment_items"])

    def test_a_small_part_cut_in_two_is_put_back_by_faces_under_the_size_floor(self):
        # a fly cut into body and thorax: faces of a few mm2, far under FLAT_MIN_MM2, are still compared on a part
        # that small, and the pieces are put together (by flat faces only, so still a judgment)
        with tempfile.TemporaryDirectory() as d:
            src, lower, upper, flip = self.cut_project(Path(d), scale=0.3)
            face = max(graph.flat_faces(lower, min_area=0.1), key=lambda f: f["normal"][2])
            self.assertLess(face["area"], graph.FLAT_MIN_MM2)
            self.assertGreaterEqual(face["area"], graph.cut_face_min(lower.area))
            r = graph_stage(src, Path(d), preview=False)
            edge = next(e for e in r["tree"] if e["child"] == 2)
            self.assertEqual((edge["parent"], edge["source"]), (1, "cut"))
            P = {int(k): np.array(v) for k, v in r["poses"].items()}
            got = centred(upper).apply_transform(flip).apply_transform(P[2]).vertices
            want = (upper.vertices - lower.bounds.mean(0)) @ P[1][:3, :3].T + P[1][:3, 3]
            self.assertLess(float(np.abs(got - want).max()), 0.2)

    def test_a_cut_turned_as_its_import_saved_it_is_borne_out(self):
        # a piece of an import that a cut re-centred (its offset says nothing) but that kept its turn: the cut pose
        # that keeps that turn is borne out, the one spun half round (its outline allows both) is not
        turn = lambda deg, axis=(0.0, 0, 1): graph._about(np.array(axis), np.radians(deg))
        M = lambda R: np.block([[R, np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]])
        saved = {1: (M(turn(30)), np.ones(3)), 2: (M(turn(30)), np.zeros(3))}
        pose = {1: M(turn(30)), 2: M(turn(30))}
        files = {1: "fly.stl", 2: "fly.stl"}
        names = {1: "fly.stl_11", 2: "fly.stl_12_A"}
        self.assertLess(graph.saved_turn(2, 1, turn(0.5), pose, saved, files, names), graph.SAVED_TURN_DEG)
        self.assertGreater(graph.saved_turn(2, 1, turn(180), pose, saved, files, names), 170)
        # other files, no saved pose, or a piece no edit re-centred (its offset places it; that every piece of a
        # file shares a turn proves nothing): nothing said
        self.assertIsNone(graph.saved_turn(2, 1, turn(0.5), pose, saved, {1: "fly.stl", 2: "mug.stl"}, names))
        self.assertIsNone(graph.saved_turn(2, 1, turn(0.5), pose, {1: saved[1]}, files, names))
        self.assertIsNone(graph.saved_turn(2, 1, turn(0.5), pose, saved, files, {1: "fly.stl_11", 2: "fly.stl_12"}))
        # a stretched pose is no rotation: its scale is stripped before the turns are compared
        S = np.diag([2.0, 1.0, 1.0, 1.0])
        stretched = {o: S @ M(np.eye(3)) for o in (1, 2)}
        flipped = turn(180, (1.0, 0, 0))
        self.assertGreater(graph.saved_turn(2, 1, flipped, stretched, {o: (stretched[o], np.zeros(3)) for o in (1, 2)},
                                            files, names), 170)
        bare = {"source": "cut", "evidence": {"connector": False, "faces_met": []}}
        self.assertTrue(graph.bare_cut(bare))
        self.assertFalse(graph.bare_cut({**bare, "evidence": {**bare["evidence"], "saved_turn": True}}))

    def test_a_part_held_in_a_seat_that_closes_round_it_is_seated(self):
        rng = np.random.default_rng(3)
        u = rng.normal(size=(4000, 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        cap = u[u[:, 2] > 0]                                  # a shell over the top half of a ball of radius 10:
        pts = np.vstack([10 * cap, 11.5 * cap])              # its inner face on the ball, its outer face 1.5 mm off
        w = np.ones(len(pts))
        ball = lambda q: np.linalg.norm(q, axis=1) - 10.0
        seat = graph.in_seat(pts, w, ball)
        self.assertIsNotNone(seat)
        self.assertAlmostEqual(seat["share"], 0.5, delta=0.01)
        self.assertGreater(seat["lock"], 0.25)
        # the same share of contact on a flat face can slide: not seated; nor is a part barely touching the ball
        flat = np.vstack([np.c_[pts[:, :2], np.zeros(len(pts))][: len(cap)], 10 * cap + [0, 0, 5]])
        self.assertIsNone(graph.in_seat(flat, w, lambda q: q[:, 2]))
        self.assertIsNone(graph.in_seat(pts + [0, 0, 0.6], w, ball))
        # the shell's own material lies outside the ball: still seated; a duplicate ball at the same pose shares its
        # volume (stepping into the ball from the contact steps into the duplicate): not seated
        shell = lambda q: np.abs(np.linalg.norm(q, axis=1) - 10.75) - 0.75
        self.assertIsNotNone(graph.in_seat(pts, w, ball, own=shell))
        dup = 10 * u
        self.assertIsNotNone(graph.in_seat(dup, np.ones(len(dup)), ball))
        self.assertIsNone(graph.in_seat(dup, np.ones(len(dup)), ball, own=ball))
        # a cut whose child is seated is not bare
        self.assertFalse(graph.bare_cut({"source": "cut", "evidence": {"seated": seat}}))
        self.assertTrue(graph.bare_cut({"source": "cut", "evidence": {}}))

    def test_a_saved_frame_two_members_evidence_moves_alike_hangs_whole(self):
        from p3d.assembly.saved import RigidGroup

        def cand(c, p, t, source="cut", score=1.0, turn=0.0):
            return graph.Candidate(c, p, graph._about(np.array([0.0, 0, 1]), np.radians(turn)), np.array(t, float),
                                   source, {"kind": source}, score)
        wisps = RigidGroup([4, 5, 6], {o: np.eye(4) for o in (4, 5, 6)}, "raw")
        centres = {4: np.array([10.0, 0, 0]), 5: np.array([-10.0, 0, 0]), 6: np.array([0.0, 10, 0])}
        cands = {4: [cand(4, 1, [0, 0, 5], score=1.5)], 5: [cand(5, 1, [0.2, 0, 5], score=1.0)],
                 6: [cand(6, 2, [30, 0, 0], "joint", 0.5)]}
        out = graph.borne_layouts([wisps], [1, 2], cands, centres)
        # every member, the one with no agreeing evidence of its own too, goes onto the root part at the agreed move
        self.assertEqual(sorted(x.child for x in out), [4, 5, 6])
        self.assertTrue(all(x.parent == 1 and x.source == "saved" and abs(x.score - 2.5) < 1e-9 for x in out))
        self.assertTrue(graph.proven({"child": 6, "parent": 1, "source": "saved", "score": out[0].score,
                                      "evidence": out[0].evidence}))
        # moves that disagree (2 mm apart, or turned 10 degrees about a member 10 mm off the axis) bear out nothing
        for other in (cand(5, 1, [2, 0, 5]), cand(5, 1, [0, 0, 5], turn=10)):
            self.assertEqual(graph.borne_layouts([wisps], [1, 2], {**cands, 5: [other]}, centres), [])
        # resting contact bears out nothing; a frame the root holds a member of, or a lone part, is not looked at
        self.assertEqual(graph.borne_layouts([wisps], [1, 2], {**cands, 5: [cand(5, 1, [0, 0, 5], "contact")]},
                                             centres), [])
        self.assertEqual(graph.borne_layouts([wisps], [1, 2, 6], cands, centres), [])
        # every member's edge takes both witnesses' sites, reserved once for the layout: its witnesses' own edges
        # are tagged with it
        sited = {4: [graph.Candidate(4, 1, np.eye(3), np.array([0.0, 0, 5]), "cut", {"sites": ["face0", "face3"]}, 1.5)],
                 5: [graph.Candidate(5, 1, np.eye(3), np.array([0.0, 0, 5]), "cut", {"sites": ["face1", "face4"]}, 1.0)],
                 6: []}
        by = {x.child: x for x in graph.borne_layouts([wisps], [1, 2], sited, centres)}
        both = {(4, "face0"), (1, "face3"), (5, "face1"), (1, "face4")}
        for o in (4, 5, 6):
            self.assertEqual(graph._sites_taken(o, 1, by[o].evidence), both)
        self.assertEqual(sited[4][0].evidence["layouts"], by[6].evidence["layouts"])
        self.assertEqual(sited[5][0].evidence["layouts"], by[6].evidence["layouts"])
        # two witnesses claiming one cut face of the root are no two interfaces
        shared = {4: [graph.Candidate(4, 1, np.eye(3), np.array([0.0, 0, 5]), "cut", {"sites": ["face0", "face3"]}, 1.5)],
                  5: [graph.Candidate(5, 1, np.eye(3), np.array([0.0, 0, 5]), "cut", {"sites": ["face1", "face3"]}, 1.0)],
                  6: []}
        self.assertEqual(graph.borne_layouts([wisps], [1, 2], shared, centres), [])
        # a peg that fills none of its pocket witnesses nothing
        empty = {"kind": "peg-pocket", "fill_parent_pocket": 0.05}
        hollow = {4: [graph.Candidate(4, 1, np.eye(3), np.array([0.0, 0, 5]), "joint", {**empty, "sites": ["a", "b"]}, 1.5)],
                  5: [graph.Candidate(5, 1, np.eye(3), np.array([0.0, 0, 5]), "joint", {**empty, "sites": ["c", "d"]}, 1.0)],
                  6: []}
        self.assertEqual(graph.borne_layouts([wisps], [1, 2], hollow, centres), [])
        # two moves at the same place but turned apart are both offered (only one may be collision-free)
        half = {4: [cand(4, 1, [0, 0, 5], score=1.5), cand(4, 1, [0, 0, 5], score=1.4, turn=180)],
                5: [cand(5, 1, [0, 0, 5]), cand(5, 1, [0, 0, 5], turn=180)], 6: []}
        out = graph.borne_layouts([wisps], [1, 2], half, {**centres, 4: np.zeros(3), 5: np.zeros(3)})
        self.assertEqual(len([x for x in out if x.child == 6]), 2)
        # the layout holds only while both witnesses sit where its move puts them
        edge = {"child": 6, "parent": 1, "source": "saved", "score": 2.5, "evidence": by[6].evidence}
        M = np.array(by[6].evidence["move"])
        at = lambda o: centres[o]
        self.assertTrue(graph.witnessed(edge, {4: M, 5: M, 6: M}, at))
        moved = M.copy()
        moved[:3, 3] += [3, 0, 0]
        self.assertFalse(graph.witnessed(edge, {4: M, 5: moved, 6: M}, at))
        self.assertFalse(graph.witnessed(edge, {4: M, 6: M}, at))
        self.assertFalse(graph.proven({**edge, "evidence": {**edge["evidence"], "witnessed": False}}))
        self.assertEqual(len(graph.weak_edges([{**edge, "evidence": {**edge["evidence"], "witnessed": False}}])), 1)
        self.assertEqual(graph.borne_layouts([RigidGroup([4, 5], wisps.poses, "unanchored")], [1, 2], cands,
                                             centres), [])
        # the pieces of a print layout are members of no frame: its witnesses bear out nothing for their siblings
        self.assertEqual(graph.borne_layouts([wisps], [1, 2], cands, centres, apart={4, 5, 6}), [])
        self.assertEqual(graph.borne_layouts([wisps], [1, 2], cands, centres, apart={5}), [])

    def test_the_spin_the_source_file_bears_out_is_kept_though_it_fits_no_better(self):
        # a square face fits at four quarter turns, of which only the best few are kept: the one the saved turn
        # bears out is kept first, scores more and says so
        from p3d.mesh.model import Mesh
        lower, upper = box((10, 10, 6)), box((10, 10, 4), origin=(0, 0, 6))
        M = {1: lower, 2: upper}
        fields = {o: graph._field(M[o], []) for o in M}
        samples = {o: graph.boundary_samples(M[o], [], 1500, seed=21) for o in M}
        shapes = graph.shape_descriptors(M, fields, {1: [], 2: []})
        faces = {1: [f for f in graph.flat_faces(lower) if f["normal"][2] > 0.99],      # the cut's two faces only
                 2: [f for f in graph.flat_faces(upper) if f["normal"][2] < -0.99]}
        plain = graph.cut_candidates(2, [1], faces, fields, samples, shapes)
        spins = lambda xs: {round(float(np.degrees(np.arctan2(x.R[1, 0], x.R[0, 0])))) % 360 for x in xs}
        kept = spins(plain)
        missing = sorted({0, 90, 180, 270} - kept)
        self.assertTrue(missing, kept)
        want = graph._about(np.array([0.0, 0, 1]), np.radians(missing[0]))
        turn = lambda p, R: float(np.degrees(np.arccos(np.clip((np.trace(R.T @ want) - 1) / 2, -1, 1))))
        borne = [x for x in graph.cut_candidates(2, [1], faces, fields, samples, shapes, turn=turn)
                 if x.evidence.get("saved_turn")]
        self.assertEqual(len(borne), 1)
        self.assertEqual(spins(borne), {missing[0]})
        self.assertGreater(borne[0].score, max(x.score for x in plain))

    def test_a_kept_layout_pass_offers_an_exact_cut_on_a_face_the_first_pass_did_not_see(self):
        # the widened pass offers loose fits keeping the layout's turn, and exact fits only on a parent face the
        # first pass did not have (``fresh``): those it would have offered there
        lower, upper = cut_prism()
        M = {1: lower, 2: upper}
        fields = {o: graph._field(M[o], []) for o in M}
        samples = {o: graph.boundary_samples(M[o], [], 1500, seed=21) for o in M}
        shapes = graph.shape_descriptors(M, fields, {1: [], 2: []})
        faces = {1: [f for f in graph.flat_faces(lower) if f["normal"][2] > 0.99],
                 2: [f for f in graph.flat_faces(upper) if f["normal"][2] < -0.99]}

        def kept(fresh):
            return graph.cut_candidates(2, [1], faces, fields, samples, shapes, kept_turn=graph.LAYOUT_TURN_DEG,
                                        fresh=fresh)
        self.assertFalse(kept(None))
        self.assertFalse(kept(lambda p, j: False))
        self.assertTrue(kept(lambda p, j: True))

    def test_small_faces_follow_a_parts_own_down_to_what_the_smallest_floor_meets(self):
        # each part's own faces first (their sites keep their names), then those under its floor, down to the
        # smallest face a face at the smallest floor is compared with; one plane of a bent face is offered on its
        # own, the bent face itself is not repeated
        bent = {"area": 60.0, "planes": frozenset({1, 2})}
        plane = {"area": 30.0, "planes": frozenset({1})}
        small = {"area": 12.0, "planes": frozenset({3})}
        tiny = {"area": 9.0, "planes": frozenset({4})}
        seen = []

        def flat(mesh, cutters, min_area, bent=False):
            seen.append(min_area)
            return [f for f in (bent_copy, plane, small, tiny) if f["area"] >= min_area]
        bent_copy = {"area": 60.0, "planes": frozenset({1, 2})}
        with patch.object(graph, "flat_faces", flat):
            wide = graph.small_faces({1: None, 2: None}, {1: [], 2: []}, {1: [bent], 2: []}, {1: 40.0, 2: 10.0},
                                     16.0)
        self.assertEqual(seen, [max(graph.CUT_FACE_MIN_MM2, (1 - graph.SEAT_AREA) * 16.0)])
        self.assertIs(wide[1][0], bent)
        self.assertEqual([f["area"] for f in wide[1][1:]], [30.0, 12.0])
        self.assertEqual(wide[2], [])          # its own floor is already under what is compared

    def test_an_irregular_cut_fits_at_one_spin_and_a_square_one_at_several(self):
        # a cut face of an irregular outline meets its partner one way only (``one_spin``: what proves the cut of a
        # part a kept layout turned to print); a square face fits alike at every quarter turn
        def one_spin(lower, upper):
            M = {1: lower, 2: upper}
            fields = {o: graph._field(M[o], []) for o in M}
            samples = {o: graph.boundary_samples(M[o], [], 1500, seed=21) for o in M}
            shapes = graph.shape_descriptors(M, fields, {1: [], 2: []})
            faces = {1: [f for f in graph.flat_faces(lower) if f["normal"][2] > 0.99],
                     2: [f for f in graph.flat_faces(upper) if f["normal"][2] < -0.99]}
            cands = graph.cut_candidates(2, [1], faces, fields, samples, shapes)
            self.assertTrue(cands)
            return [bool(x.evidence.get("one_spin")) for x in cands]
        self.assertEqual(one_spin(*cut_prism())[0], True)
        self.assertFalse(any(one_spin(box((10, 10, 6)), box((10, 10, 4), origin=(0, 0, 6)))))
        # a cut its layout bears out is not bare
        self.assertFalse(graph.bare_cut({"source": "cut", "evidence": {"layout_kept": True}}))

    def test_a_layout_that_kept_its_parts_order_up_the_figure_predicts_their_heights(self):
        # seven parts laid out 3 times as far apart up z as they stand assembled, one of them (the base, 1) left where
        # it was saved: the line through the parts the tree proves predicts a part's assembled height
        saved = {o: 30.0 * o for o in range(1, 8)}
        W = {o: box((4, 4, 4), origin=(0, 0, saved[o])) for o in saved}
        poses = {}
        for o in saved:
            poses[o] = np.eye(4)
            poses[o][2, 3] = (10.0 * o if o > 1 else saved[o]) - saved[o]
        edges = [{"child": o, "parent": o - 1, "source": "cut", "score": 2.0,
                  "evidence": {"layout_kept": True, "faces_met": []}} for o in range(2, 8)]
        predict, tol, _ = graph.layout_heights({"poses": poses, "edges": edges}, W)
        self.assertAlmostEqual(predict(saved[4] + 2), 42.0, delta=0.5)
        self.assertLess(tol, 10.0)
        # parts laid side by side on a plate keep no order up the figure; nor do too few proven parts
        flat = {o: box((4, 4, 4), origin=(10.0 * o, 0, 0)) for o in saved}
        self.assertIsNone(graph.layout_heights({"poses": poses, "edges": edges}, flat))
        self.assertIsNone(graph.layout_heights({"poses": {o: poses[o] for o in (1, 2, 3)}, "edges": edges[:2]}, W))
        # an edge joining a sub-assembly may point inward: the walk from the root goes either way round
        flipped = [edges[0]] + [{**e, "child": e["parent"], "parent": e["child"]} for e in edges[1:]]
        self.assertIsNotNone(graph.layout_heights({"poses": poses, "edges": flipped}, W, root=[1]))
        # a proven cut below an unproven rest is no surer than the rest: only proven paths from the root count
        rest = {**edges[0], "source": "contact", "evidence": {"rests_on_figure": True}}
        self.assertIsNone(graph.layout_heights({"poses": poses, "edges": [rest] + edges[1:]}, W))
        # the tolerance is a share of the whole figure's height, not only of the proven parts' span
        tall = {**poses, 9: np.eye(4)}
        _, wide, _ = graph.layout_heights({"poses": tall, "edges": edges}, {**W, 9: box((4, 4, 400))})
        self.assertGreater(wide, 30.0)
        # parts on two shelves: many parts, but two saved levels fix no line
        shelves = {o: box((4, 4, 4), origin=(0, 0, 30.0 if o < 4 else 120.0 + 0.01 * o)) for o in saved}
        self.assertIsNone(graph.layout_heights({"poses": poses, "edges": edges}, shelves))
        # many parts evenly spread, each step under the level gap, are still many levels
        dense = {o: box((4, 4, 4), origin=(0, 0, 30.0 + 2.0 * o)) for o in saved}
        moved = {o: np.eye(4) for o in saved}
        self.assertIsNotNone(graph.layout_heights({"poses": moved, "edges": edges}, dense))
        # the line covers only the parts the saved view posed
        self.assertNotIn(7, graph.layout_heights({"poses": poses, "edges": edges}, W, framed=set(range(1, 7)))[2])

    def test_the_cut_face_floor_shrinks_with_the_part_but_not_below_its_minimum(self):
        self.assertEqual(graph.cut_face_min(box((40, 40, 40)).area), graph.FLAT_MIN_MM2)
        self.assertEqual(graph.cut_face_min(box((3, 3, 3)).area), graph.CUT_FACE_MIN_MM2)      # 54 mm2 of surface
        self.assertAlmostEqual(graph.cut_face_min(box((10, 10, 5)).area), graph.CUT_FACE_SHARE * 400.0)
        # the floor is read from the material boundary: faces buried where a part's volumes overlap do not count
        from p3d.mesh.model import Mesh
        overlapped = Mesh.concatenate([box((10, 10, 5)), box((10, 10, 5), origin=(5, 0, 0))])   # one 15 x 10 x 5 solid
        _, w = graph.boundary_samples(overlapped, [], 4000, seed=1)
        self.assertLess(abs(float(w.sum()) - 550.0), 40.0)
        self.assertAlmostEqual(float(overlapped.area), 800.0)

    def test_small_cut_faces_left_apart_are_reported(self):
        # two small pieces of one cut, a dowel hole on one face, placed apart: the audit finds them with the same
        # per-part floor the cut candidates use, and not with the 40 mm2 default
        lower, upper = cut_prism()
        lower.vertices = lower.vertices * 0.3
        upper.vertices = upper.vertices * 0.3
        hole = cylinder(1.0, 2.0, axis=2)                                  # 2 mm deep, its mouth on the cut
        hole.vertices = hole.vertices + (np.array([0.0, 0.0, 3.6 - 1.0]) + [lower.bounds.mean(0)[0], lower.bounds.mean(0)[1], 0.0])
        M = {1: lower, 2: upper}
        fields = {o: graph._field(M[o], [hole] if o == 1 else []) for o in M}
        poses = {1: np.eye(4), 2: shifted(50)}
        shapes = graph.shape_descriptors(M, fields, {1: [hole], 2: []})
        node = lambda o: SimpleNamespace(ports=graph.ports(M[o], cutters=(hole,)) if o == 1 else [], pegs=[])
        floors = {o: graph.cut_face_min(M[o].area) for o in M}
        found = graph.parted_faces(M, poses, fields, shapes, node, cutters={1: [hole]}, floors=floors)
        self.assertEqual(len(found), 1, found)
        self.assertEqual(graph.parted_faces(M, poses, fields, shapes, node, cutters={1: [hole]}), [])

    def test_a_small_faces_outline_length_does_not_keep_it_from_its_cut(self):
        # a finely tessellated small face measures longer round the same shape: its outline fit decides alone
        small = lambda area, length: {"area": area, "length": length}
        self.assertFalse(graph._lengths_differ(small(7.2, 13.6), small(7.7, 11.0)))
        self.assertTrue(graph._lengths_differ(small(72.0, 136.0), small(77.0, 110.0)))
        self.assertFalse(graph._lengths_differ(small(72.0, 120.0), small(77.0, 110.0)))
        # nor in the looser seat pairing, however far the steps take it
        self.assertFalse(graph._lengths_differ(small(7.2, 20.0), small(7.7, 11.0), graph.SEAT_LENGTH))
        self.assertTrue(graph._lengths_differ(small(72.0, 200.0), small(77.0, 110.0), graph.SEAT_LENGTH))

    def test_feet_on_their_footprints_hold_a_part_where_one_loose_face_would_not(self):
        # two legs under a bar, each sole a little smaller than the raised footprint it stands on: one sole alone
        # fits too loosely to be a cut, but both meeting their footprints in one pose seat the part
        from p3d.mesh.model import Mesh
        foot = (RING - RING.mean(0)) * 0.4                     # an irregular sole, about 11 by 10 mm
        print_ = foot * 1.12                                   # its footprint a little larger all round
        base = Mesh.concatenate([box((70, 30, 5)), prism(print_ + [15, 15], 5, 8), prism(print_ + [50, 15], 5, 8)])
        legs = Mesh.concatenate([prism(foot + [15, 15], 8, 28), prism(foot + [50, 15], 8, 28),
                                 box((50, 8, 5), origin=(10, 11, 28))])
        flip = np.diag([1.0, -1.0, -1.0, 1.0])
        with tempfile.TemporaryDirectory() as d:
            src = write_saved_assembly_3mf(Path(d) / "seat.3mf", [
                {"id": 1, "parts": [(centred(base), I, "normal_part")], "saved": shifted(100), "offset": np.zeros(3)},
                {"id": 2, "parts": [(centred(legs).apply_transform(flip), I, "normal_part")], "saved": shifted(200),
                 "offset": np.zeros(3)}])
            r = graph_stage(src, Path(d), preview=False)
            edge = next(e for e in r["tree"] if e["child"] == 2)
            self.assertEqual((edge["parent"], edge["source"]), (1, "cut"))
            self.assertGreater(edge["evidence"]["outline_distance"], graph.CUT_MATCH)     # too loose for one face
            self.assertEqual(len(edge["evidence"]["faces_met"]), 1)                        # the other foot
            self.assertEqual(r["status"], "solved")
            # standing on its footprints
            P = {int(k): np.array(v) for k, v in r["poses"].items()}
            got = centred(legs).apply_transform(flip).apply_transform(P[2]).vertices
            want = (legs.vertices - base.bounds.mean(0)) @ P[1][:3, :3].T + P[1][:3, 3]
            self.assertLess(float(np.abs(got - want).max()), 1.0)

    def test_round_feet_find_the_spin_that_sets_both_down(self):
        # a round sole fits its footprint at any spin; the one that also sets the other sole on its footprint is
        # chosen, though the legs are stored turned
        from p3d.mesh.model import Mesh
        a = np.radians(np.arange(0, 360, 15))
        foot = np.c_[np.cos(a), np.sin(a)] * 5.0
        base = Mesh.concatenate([box((70, 30, 5)), prism(foot * 1.12 + [15, 15], 5, 8),
                                 prism(foot * 1.12 + [50, 15], 5, 8)])
        legs = Mesh.concatenate([prism(foot + [15, 15], 8, 28), prism(foot + [50, 15], 8, 28),
                                 box((50, 8, 5), origin=(10, 11, 28))])
        c, s_ = np.cos(np.radians(37)), np.sin(np.radians(37))
        turn = np.array([[c, -s_, 0, 0], [s_, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) @ np.diag([1.0, -1.0, -1.0, 1.0])
        with tempfile.TemporaryDirectory() as d:
            src = write_saved_assembly_3mf(Path(d) / "round.3mf", [
                {"id": 1, "parts": [(centred(base), I, "normal_part")], "saved": shifted(100), "offset": np.zeros(3)},
                {"id": 2, "parts": [(centred(legs).apply_transform(turn), I, "normal_part")], "saved": shifted(200),
                 "offset": np.zeros(3)}])
            r = graph_stage(src, Path(d), preview=False)
            edge = next(e for e in r["tree"] if e["child"] == 2)
            self.assertEqual((edge["parent"], edge["source"]), (1, "cut"))
            self.assertEqual(len(edge["evidence"]["faces_met"]), 1)
            P = {int(k): np.array(v) for k, v in r["poses"].items()}
            got = centred(legs).apply_transform(turn).apply_transform(P[2]).vertices
            want = (legs.vertices - base.bounds.mean(0)) @ P[1][:3, :3].T + P[1][:3, 3]
            self.assertLess(float(np.abs(got - want).max()), 1.0)

    def test_a_lone_saved_part_tied_to_nothing_rests_on_the_root(self):
        # no saved frame relates the two objects (each saved alone), and the small one has no joint, cut or rod:
        # it still gets resting-contact candidates, against every other part, and rests on the slab
        with tempfile.TemporaryDirectory() as d:
            src = write_saved_assembly_3mf(Path(d) / "lone.3mf", [
                {"id": 1, "parts": [(centred(box((60, 60, 10))), I, "normal_part")], "saved": shifted(100),
                 "offset": np.array([5.0, 0, 0])},
                {"id": 2, "parts": [(centred(box((6, 6, 6))), I, "normal_part")], "saved": shifted(200),
                 "offset": np.array([0, 7.0, 0])}])
            r = graph.assemble_graph(BambuProject(str(src), include_modifiers=True), log=lambda *a: None)
            self.assertEqual(r["unattached"], [])
            self.assertEqual([(e["child"], e["parent"], e["source"]) for e in r["edges"]], [(2, 1, "contact")])

    def test_a_part_with_no_saved_place_keeps_its_build_scale(self):
        # no saved view: the part is as printed (the build transform's scale and handedness), as on the loose path
        with tempfile.TemporaryDirectory() as d:
            src = write_bambu_like_3mf(Path(d) / "plain.3mf", parts=(("A", (10, 10, 10), (0, 0, 0)),))
            full = BambuProject(str(src), include_modifiers=True)
            full.saved_assembly = {}
            for v in full.volumes:
                v.build_matrix = v.build_matrix @ np.diag([2.0, 1.0, -1.0, 1.0])
            r = graph.assemble_graph(full, log=lambda *a: None)
            world = r["world"][101]
            self.assertTrue(np.allclose(np.abs(np.linalg.eigvalsh(world[:3, :3] @ world[:3, :3].T)), [1, 1, 4]))
            self.assertLess(np.linalg.det(world[:3, :3]), 0)                       # still mirrored

    def test_a_project_without_parts_is_unsolved_not_a_crash(self):
        with tempfile.TemporaryDirectory() as d:
            src = write_bambu_like_3mf(Path(d) / "plain.3mf", parts=(("A", (10, 10, 10), (0, 0, 0)),))
            full = BambuProject(str(src), include_modifiers=True)
            full.volumes = []
            r = graph.assemble_graph(full, log=lambda *a: None)
            self.assertEqual((r["unsolved"], r["root"]), ("no model parts", []))


def shifted(x: float) -> np.ndarray:
    M = np.eye(4)
    M[0, 3] = x
    return M


RING = np.array([[0, 0], [30, 2], [34, 16], [14, 26], [-3, 13]], float)


def tripod():
    """Three arms of different lengths from one corner, along x, y and z: a shape its mirror image is not."""
    from p3d.mesh.model import Mesh
    return Mesh.concatenate([box((20, 4, 4)), box((4, 12, 4), origin=(0, 4, 0)), box((4, 4, 6), origin=(0, 0, 4))])


def prism(ring: np.ndarray, z0: float, z1: float, taper=lambda z: 1.0):
    """A closed prism from z0 to z1 over a convex ``ring`` (x, y), scaled by ``taper(z)`` about the ring's mean."""
    from p3d.mesh.model import Mesh
    mid = ring.mean(0)

    def at(z):
        return np.c_[(ring - mid) * taper(z) + mid, np.full(len(ring), z)]
    v = np.vstack([at(z0), at(z1)])
    n = len(ring)
    f = [[0, j + 1, j] for j in range(1, n - 1)] + [[n, n + j, n + j + 1] for j in range(1, n - 1)]
    for j in range(n):
        a, b = j, (j + 1) % n
        f += [[a, b, n + b], [a, n + b, n + a]]
    m = Mesh(v, np.array(f))
    return m if m.volume > 0 else Mesh(v, np.array(f)[:, ::-1])


def cut_prism(cut_z: float = 12.0):
    """A prism of an irregular pentagonal section, tapering from z = 0 to z = 20, cut flat at ``cut_z``: (lower,
    upper) pieces in the prism's frame. Only the cut's two faces share an outline."""
    ring = RING - RING.mean(0)

    def taper(z):
        return 1.0 - 0.4 * z / 20.0
    return prism(ring, 0.0, cut_z, taper), prism(ring, cut_z, 20.0, taper)


def fake_graph(unattached=(), collisions=(), components=((101, 102),)):
    """The fixture's objects are 101 and 102."""
    return {"root": [101], "root_report": {}, "edges": [], "unattached": list(unattached),
            "components": [list(c) for c in components],
            "world": {o: np.eye(4) for o in (101, 102) if o not in unattached},
            "fallback_world": {o: np.eye(4) for o in unattached}, "collisions": list(collisions)}


class GraphPipelineTests(unittest.TestCase):
    def run_with(self, g, **kw):
        d = temp_dir(self)
        src = write_bambu_like_3mf(d / "p.3mf")
        with patch("p3d.assembly.graph.assemble_graph", return_value=g):
            return graph_stage(src, d, **kw)

    def test_the_graph_checkpoint_keeps_the_joined_import_overlap_rows(self):
        # a run killed after the graph's verdict keeps only its checkpoint: the overlap rows go in it, not only
        # the sentence made of them
        rows = [{"part": "a#101", "other": "b#102", "share": 0.075, "max_depth_mm": 1.52}]
        d = temp_dir(self)
        src = write_bambu_like_3mf(d / "p.3mf")
        full = BambuProject(str(src), include_modifiers=True)
        saved = []
        with patch("p3d.assembly.graph.assemble_graph", return_value={**fake_graph(), "joined_collisions": rows}):
            pipeline._graph_stage(full, str(src), lambda *a: None, time.time(), None,
                                  cp=lambda stage, **known: saved.append((stage, known)))
        stage = [k["graph_stage"] for s, k in saved if s == "assembly graph result"][-1]
        self.assertEqual(stage["joined_collisions"], rows)

    def test_the_graph_verdict_is_checkpointed_before_the_photos_are_judged(self):
        # judging photos is advisory and costly: a run killed during it keeps the verdict
        d = temp_dir(self)
        src = write_bambu_like_3mf(d / "p.3mf")
        full = BambuProject(str(src), include_modifiers=True)
        close = [{"parts": [102], "moved_mm": [9.0], "score": 4.0, "chosen_score": 4.2}]
        saved = []

        def killed(*a, **k):
            raise KeyboardInterrupt
        with patch("p3d.assembly.graph.assemble_graph", return_value={**fake_graph(), "close_alternatives": close,
                                                                     "close_moves": [{102: np.eye(4)}]}), \
                patch("p3d.assembly.pipeline._photo_judge", side_effect=killed), self.assertRaises(KeyboardInterrupt):
            pipeline._graph_stage(full, str(src), lambda *a: None, time.time(), None,
                                  cp=lambda stage, **known: saved.append((stage, known)))
        stage = [k["graph_stage"] for s, k in saved if s == "assembly graph result"][-1]
        self.assertEqual((stage["status"], stage["close_alternatives"]), ("needs_judgment", close))

    def test_no_photos_are_judged_when_no_close_tree_attaches_the_same_parts(self):
        d = temp_dir(self)
        src = write_bambu_like_3mf(d / "p.3mf")
        full = BambuProject(str(src), include_modifiers=True)
        close = [{"parts": [102], "moved_mm": [9.0], "score": 4.0, "chosen_score": 4.2}]
        with patch("p3d.assembly.graph.assemble_graph", return_value={**fake_graph(), "close_alternatives": close,
                                                                     "close_moves": [None]}), \
                patch("p3d.assembly.pipeline._photo_judge") as judged:
            r, _ = pipeline._graph_stage(full, str(src), lambda *a: None, time.time(), None)
        judged.assert_not_called()
        self.assertEqual(r["photos"]["usable"], 0)

    def test_unattached_parts_suppress_the_regular_preview(self):
        r = self.run_with(fake_graph(unattached=[102]))
        self.assertEqual(r["status"], "needs_judgment")
        self.assertNotIn("preview", r)
        self.assertIn("[102]", r["preview_unavailable_reason"])
        # the judgment names the missing part, not only the status
        self.assertTrue(any(i.startswith("parts not attached") and "102 (B)" in i for i in r["judgment_items"]))

    def test_diagnostic_preview_shows_unattached_parts_at_their_saved_pose(self):
        r = self.run_with(fake_graph(unattached=[102]), diagnostic_preview=True)
        self.assertEqual(r["preview"]["purpose"], "diagnostic_unaccepted")
        self.assertFalse(r["preview"]["build_item_printable"])
        self.assertEqual(r["preview"]["parts"], 2)                     # nothing silently left out
        self.assertEqual(r["preview"]["unattached_shown_at"]["parts"], [102])

    def test_a_placed_result_needing_judgment_keeps_its_printable_preview_under_the_diagnostic_flag(self):
        # every part is placed: the diagnostic flag adds nothing, so a person who accepts the result can slice the
        # regular preview as written (a non-printable copy would not slice)
        r = self.run_with(fake_graph(components=((101,), (102,))), diagnostic_preview=True)
        self.assertEqual(r["status"], "needs_judgment")
        self.assertTrue(r["preview"]["build_item_printable"])
        self.assertNotIn("purpose", r["preview"])
        self.assertNotIn("diagnostic_preview", r)

    def test_a_spare_variant_is_shown_only_in_a_diagnostic_preview(self):
        g = {**fake_graph(), "world": {101: np.eye(4)}, "fallback_world": {102: np.eye(4)},
             "spare_variants": [{"part": 102, "variant_of": 101}]}
        r = self.run_with(g)
        self.assertIn("spare variants", " ".join(r["judgment_items"]))
        self.assertEqual(r["preview"]["parts"], 1)                     # the assembly goes without it
        r = self.run_with(g, diagnostic_preview=True)
        self.assertEqual(r["preview"]["parts"], 1)                     # the regular preview is still written
        self.assertTrue(r["preview"]["build_item_printable"])
        self.assertEqual(r["diagnostic_preview"]["parts"], 2)          # nothing silently left out
        self.assertFalse(r["diagnostic_preview"]["build_item_printable"])
        self.assertEqual(r["diagnostic_preview"]["spare_variants_shown_at"]["parts"], [102])

    def test_a_spare_variant_from_a_file_of_its_own_is_not_a_judgment_item(self):
        g = {**fake_graph(), "world": {101: np.eye(4)}, "fallback_world": {102: np.eye(4)},
             "spare_variants": [{"part": 102, "variant_of": 101, "own_file": "Plain Mug.stl"}]}
        r = self.run_with(g)
        self.assertEqual(r["status"], "solved")
        self.assertEqual(r["spare_variants"][0]["own_file"], "Plain Mug.stl")
        self.assertEqual(r["preview"]["parts"], 1)                     # still left out of the assembly

    def test_the_graph_drawing_shows_a_spare_variant_in_its_tray(self):
        from p3d.assembly.graph_view import write_graph_html
        with tempfile.TemporaryDirectory() as d:
            meshes = {1: box((10, 10, 10)), 2: box((10, 10, 10))}
            page = Path(write_graph_html(str(Path(d) / "g.html"), "t", {1: "mug", 2: "plain mug"}, {}, meshes, [1],
                                         {1: np.eye(4)}, [], [], [], {}, spares={2: 1})).read_text()
            self.assertIn("spare variant of 1", page)
            self.assertIn("1 left out as spare variants", page)

    def test_collisions_among_placed_parts_fail_the_result(self):
        hit = {"part": "a#1", "other": "b#2", "share": 0.2, "max_depth_mm": 3.0}
        r = self.run_with(fake_graph(collisions=[hit]))
        self.assertEqual((r["status"], r["accepted"]), ("failed", False))
        self.assertIn("a#1 inside b#2", r["failures"][0])
        self.assertNotIn("preview", r)                                 # a failed result gets no regular preview

    def test_audit_false_skips_the_collision_audit_and_its_verdict(self):
        hit = {"part": "a#1", "other": "b#2", "share": 0.2, "max_depth_mm": 3.0}
        d = temp_dir(self)
        src = write_bambu_like_3mf(d / "p.3mf")
        with patch("p3d.assembly.graph.assemble_graph", return_value=fake_graph(collisions=[hit])) as run:
            r = graph_stage(src, d, audit=False)
        self.assertFalse(run.call_args.kwargs["audit"])
        self.assertEqual((r["status"], r["collisions"], r["failures"]), ("solved", "not_audited", []))

    def test_placed_parts_in_separate_pieces_need_judgment(self):
        r = self.run_with(fake_graph(components=((101,), (102,))))
        self.assertEqual((r["status"], r["accepted"]), ("needs_judgment", False))
        self.assertIn("2 separate pieces", r["judgment_items"][0])

    def test_open_meshes_make_the_result_a_judgment(self):
        g = fake_graph()
        g["open_meshes"] = ["cape#102"]
        r = self.run_with(g)
        self.assertEqual(r["status"], "needs_judgment")
        self.assertIn("cape#102", r["judgment_items"][0])


    def test_a_tree_holding_a_part_by_less_than_a_solid_joint_needs_judgment(self):
        g = fake_graph()
        edge = {"child": 102, "parent": 101, "evidence": {}}
        g["edges"] = [{**edge, "source": "joint", "score": 0.4}]            # above the 0.3 candidate floor
        r = self.run_with(g)
        self.assertEqual((r["status"], r["accepted"]), ("needs_judgment", False))
        self.assertIn("102 on 101 (joint 0.40)", r["judgment_items"][0])
        # a structure bonus does not make a weak joint solid; a strong joint, or a rod's meeting, stands
        g["edges"] = [{**edge, "source": "joint", "score": 1.4, "evidence": {"structure": "twin"}}]
        r = self.run_with(g)
        self.assertEqual(r["status"], "needs_judgment")
        self.assertIn("102 on 101 (joint 0.40)", r["judgment_items"][0])     # the score that made it weak
        for e in ({**edge, "source": "joint", "score": 2.2}, {**edge, "source": "bridge", "score": 0.5}):
            g["edges"] = [e]
            self.assertEqual(self.run_with(g)["status"], "solved")

    def test_cut_faces_left_apart_need_judgment(self):
        g = fake_graph()
        g["parted_faces"] = [{"part": "leg#101", "face_mm2": 381.2, "other": "body#102", "other_face_mm2": 373.2,
                              "outline_distance": 0.011}]
        r = self.run_with(g)
        self.assertEqual((r["status"], r["accepted"]), ("needs_judgment", False))
        self.assertIn("leg#101 381 mm2 and body#102 373 mm2", r["judgment_items"][0])
        self.assertEqual(r["parted_faces"], g["parted_faces"])


def fake_placement(status, method="saved assembly groups + rigid placement"):
    """A placement-stage result for the socket fixture (objects 1, 2 and 3)."""
    return {"method": method, "decode": {}, "groups": [], "holes": [], "validation": {"components": 1},
            "ambiguous_groups": ["group1"] if status == "needs_judgment" else [], "judgment_items": [],
            "failures": ["x inside y"] if status == "failed" else [], "status": status,
            "poses": {o: np.eye(4) for o in (1, 2, 3)}, "volume_poses": {}, "seconds": 0.0}


class SingleEngineTests(unittest.TestCase):
    """``p3d assemble`` is one engine: placement first, the assembly graph only for what placement left open."""

    def run_with(self, placement, g=None, **kw):
        d = temp_dir(self)
        src = socket_project(d)
        with patch("p3d.assembly.grouped.assemble_grouped", return_value=placement), \
                patch("p3d.assembly.graph.assemble_graph", return_value=g) as run:
            r = assemble_project(str(src), str(d / "out"), log=lambda *a: None, **kw)
        return r, run, d

    def test_a_solved_placement_never_runs_the_graph(self):
        with tempfile.TemporaryDirectory() as g:
            r, run, d = self.run_with(fake_placement("solved"), graph_out=g)
            run.assert_not_called()
        self.assertEqual((r["status"], r["method"]), ("solved", "saved assembly groups + rigid placement"))
        self.assertNotIn("graph_stage", r)

    def test_graph_out_says_why_when_the_graph_did_not_run(self):
        with tempfile.TemporaryDirectory() as g:
            (Path(g) / "graph.html").write_text("an earlier run's graph")
            self.run_with(fake_placement("solved"), graph_out=g)
            self.assertIn("placement solved every part", (Path(g) / "graph.json").read_text())
            self.assertFalse((Path(g) / "graph.html").exists())          # no stale drawing left beside it

    def test_a_better_graph_verdict_replaces_an_unaccepted_placement(self):
        g = {**fake_graph(), "root": [1], "world": {o: np.eye(4) for o in (1, 2, 3)}, "components": [[1, 2, 3]]}
        r, run, d = self.run_with(fake_placement("needs_judgment"), g)
        run.assert_called_once()
        self.assertEqual((r["status"], r["method"], r["accepted"]), ("solved", "assembly graph", True))
        self.assertEqual(r["placement"]["status"], "needs_judgment")       # the placement verdict stays on record
        self.assertEqual(r["placement"]["ambiguous_groups"], ["group1"])
        self.assertIn("preview", r)                                        # the graph's poses are written

    def test_a_graph_verdict_no_better_keeps_the_placement(self):
        g = {**fake_graph(unattached=[3]), "root": [1], "world": {1: np.eye(4), 2: np.eye(4)},
             "fallback_world": {3: np.eye(4)}}
        r, run, d = self.run_with(fake_placement("needs_judgment"), g)
        run.assert_called_once()
        self.assertEqual((r["status"], r["method"]), ("needs_judgment", "saved assembly groups + rigid placement"))
        self.assertEqual((r["graph_stage"]["status"], r["graph_stage"]["unattached"]), ("needs_judgment", [3]))
        self.assertIn("close_alternatives", r["graph_stage"])            # the graph's evidence stays on record

    def test_unresolved_cut_connectors_keep_their_judgment_under_the_graph(self):
        g = {**fake_graph(), "root": [1], "world": {o: np.eye(4) for o in (1, 2, 3)}, "components": [[1, 2, 3]]}
        placement = fake_placement("failed")
        cut = "object 1: its cut connector pairs cannot all be met by one rigid move"
        placement["unresolved_cuts"] = [cut]
        r, run, d = self.run_with(placement, g)
        self.assertEqual((r["status"], r["method"], r["accepted"]), ("needs_judgment", "assembly graph", False))
        self.assertIn(cut, r["judgment_items"])

    def test_overlaps_between_joined_imports_are_judged_on_the_graphs_own_poses(self):
        # the graph decodes the project again: the placement's audit of the joined imports (its own poses, after
        # its cut registration) is not carried; the graph's audit of them on the poses it keeps is
        g = {**fake_graph(), "root": [1], "world": {o: np.eye(4) for o in (1, 2, 3)}, "components": [[1, 2, 3]],
             "joined_collisions": [{"part": "a#1", "other": "c#3", "share": 0.075, "max_depth_mm": 1.52}]}
        placement = fake_placement("needs_judgment")
        stale = "object 1 / object 3 (imports joined into one frame): overlap up to 0.6 mm"
        placement["joined_overlaps"] = [stale]
        placement["judgment_items"] = [stale]
        r, run, d = self.run_with(placement, g)
        self.assertEqual((r["status"], r["accepted"]), ("needs_judgment", False))      # not replaced by "solved"
        stage = r["graph_stage"]                     # no better than the placement's: the placement is kept
        self.assertEqual(stage["status"], "needs_judgment")
        self.assertNotIn(stale, stage["judgment_items"])
        self.assertTrue(any("a#1 in c#3 7.5% up to 1.52 mm" in i for i in stage["judgment_items"]))
        self.assertEqual(stage["failures"], [])
        self.assertEqual(stage["joined_collisions"], g["joined_collisions"])     # the rows, not only the sentence

    def test_an_unaccepted_loose_part_placement_goes_on_to_the_graph(self):
        g = {**fake_graph(), "root": [1], "world": {o: np.eye(4) for o in (1, 2, 3)}, "components": [[1, 2, 3]]}
        r, run, d = self.run_with(fake_placement("needs_judgment", method="loose parts + rigid placement"), g)
        run.assert_called_once()
        self.assertEqual((r["status"], r["method"]), ("solved", "assembly graph"))
        self.assertEqual(r["placement"]["method"], "loose parts + rigid placement")

    def test_a_loose_placement_that_split_an_object_keeps_the_graph_out(self):
        # the graph's nodes are objects: an object of separate prints would be one rigid node, never checked
        placement = {**fake_placement("failed", method="loose parts + rigid placement"),
                     "decode": {"split_objects": {2: [[0], [1]]}}}
        with tempfile.TemporaryDirectory() as g:
            r, run, d = self.run_with(placement, fake_graph(), graph_out=g)
            run.assert_not_called()
            self.assertIn("separate prints", (Path(g) / "graph.json").read_text())
        self.assertEqual((r["status"], r["method"]), ("failed", "loose parts + rigid placement"))
        self.assertEqual(r["graph_stage"]["status"], "not run")

    def test_a_failed_authoring_frame_recovery_goes_on_to_the_graph(self):
        from types import SimpleNamespace
        d = temp_dir(self)
        src = write_bambu_like_3mf(d / "plain.3mf")
        project = BambuProject(str(src))
        for v in project.volumes:
            v.source_offset = np.array([1.0, 2.0, 3.0])
        sol = SimpleNamespace(graph={"after": {"components": 2}}, frame_evidence={}, outliers={},
                              poses={v.object_id: v.build_matrix.copy() for v in project.volumes},
                              validation={"edges": []})
        g = {**fake_graph(), "world": {o: np.eye(4) for o in (101, 102)}}
        with patch("p3d.assembly.grouped.assemble_grouped", return_value=None), \
                patch("p3d.assembly.pipeline.BambuProject", side_effect=lambda *a, **k: project), \
                patch("p3d.assembly.pipeline.AssemblySolver") as cls, \
                patch("p3d.assembly.graph.assemble_graph", return_value=g) as run:
            cls.return_value.solve.return_value = sol
            r = assemble_project(str(src), str(d / "out"), audit=False, log=lambda *a: None)
        run.assert_called_once()
        self.assertEqual((r["status"], r["method"]), ("solved", "assembly graph"))
        self.assertEqual(r["placement"]["method"], "authoring-frame recovery")
        self.assertEqual(r["placement"]["status"], "failed")              # the recovery verdict stays on record
        self.assertIn("2 components", r["placement"]["failures"][0])

    def test_the_engine_option_is_gone(self):
        from p3d.cli import build_parser
        with self.assertRaises(SystemExit):
            build_parser().parse_args(["assemble", "x.3mf", "--out", "o", "--engine", "graph"])


class RootTests(unittest.TestCase):
    def test_a_connector_in_a_socket_made_by_a_negative_volume_is_not_sunk(self):
        host, socket = box((20, 20, 10)), box((6, 6, 6), origin=(7, 7, 4))   # open at the top
        pin = box((5.8, 5.8, 8), origin=(7.1, 7.1, 4.0))                      # seated, standing 2 mm proud
        root, rep = graph.validated_root({1: host, 2: pin}, {1: [socket], 2: []})
        self.assertEqual(sorted(root), [1, 2])
        self.assertEqual(rep["sunk"], {})

    def test_a_small_contact_patch_on_a_large_cavity_wall_is_connected(self):
        shell, hollow = box((200, 200, 40)), box((180, 180, 30), origin=(10, 10, 5))
        crumb = box((0.5, 0.5, 0.5), origin=(100, 100, 5))            # rests on the hollow's floor
        self.assertEqual(len(graph._components({1: shell, 2: crumb}, n=60, cutters={1: [hollow], 2: []})), 1)

    def test_a_peg_touching_only_a_socket_wall_is_connected(self):
        host, socket = box((20, 20, 10)), box((6, 6, 6), origin=(7, 7, 4))
        peg = box((6, 6, 5), origin=(7, 7, 5))                   # flush with the walls, below the top face
        comps = graph._components({1: host, 2: peg}, cutters={1: [socket], 2: []})
        self.assertEqual(len(comps), 1)

    def test_contact_is_found_from_the_small_part_too(self):
        big, tiny = box((200, 200, 20)), box((0.5, 0.5, 0.5), origin=(100, 100, 20))   # a crumb on a slab
        self.assertEqual(len(graph._components({1: big, 2: tiny}, n=60)), 1)

    def test_an_open_mesh_has_no_pegs_rather_than_a_crash(self):
        from p3d.mesh.model import Mesh
        m = box((4, 4, 20))
        open_mesh = Mesh(m.vertices, m.faces[2:].copy())                       # a face pair missing
        self.assertEqual(graph.pegs(open_mesh), [])

    def test_a_thin_plate_is_not_a_whole_part_peg(self):
        plate = box((30, 30, 1.5))
        self.assertFalse(any(g.length > 20 for g in graph.pegs(plate)))

    def test_a_whole_part_pin_offers_both_ends(self):
        pin = box((2, 2, 12))
        whole = [g for g in graph.pegs(pin) if g.length > 10]
        self.assertTrue(any(g.axis[2] > 0.9 for g in whole) and any(g.axis[2] < -0.9 for g in whole))

    def test_a_small_pin_on_a_far_piece_of_a_large_object_is_found(self):
        from p3d.mesh.model import Mesh
        body = box((10, 10, 10))
        pin = box((2, 2, 8), origin=(300, 0, 0))                              # 300 mm away: one object, two pieces
        found = graph._piece_pegs(Mesh.concatenate([body, pin]), [])
        self.assertTrue(any(abs(g.centre[0] - 301) < 2 for g in found))

    def test_coincident_solids_share_their_volume_though_no_surface_sinks(self):
        # two joined imports with one solid each, the same solid: no surface sample is deep inside the other, but
        # all of one's volume is inside the other; one beside it shares none
        a, b, c = box((10, 10, 10)), box((10, 10, 10)), box((10, 10, 10), origin=(10, 0, 0))
        fa, fb, fc = graph._field(a), graph._field(b), graph._field(c)
        I4 = np.eye(4)
        self.assertGreater(graph.shared_volume(a, fa, I4, fb, I4), 0.95)
        self.assertEqual(graph.shared_volume(a, fa, I4, fc, I4), 0.0)
        moved = np.eye(4)
        moved[:3, 3] = [-10, 0, 0]                          # c posed back onto a
        self.assertGreater(graph.shared_volume(c, fc, moved, fa, I4), 0.95)

    def test_a_long_blade_is_not_a_whole_part_peg(self):
        blade = box((30, 10, 1.0))
        self.assertFalse(any(g.length > 20 for g in graph.pegs(blade)))

    def test_twins_are_judged_on_material_not_on_the_uncut_solid(self):
        a, b = box((10, 10, 30)), box((10, 10, 30), origin=(40, 0, 0))     # identical solids ...
        notch = box((12, 12, 12), origin=(39, -1, 20))                        # ... but b loses its top third
        fields = {1: graph._field(a), 2: graph._field(b, [notch])}
        self.assertEqual(graph.twins({1: a, 2: b}), {1: 2, 2: 1})            # uncut: they look alike
        self.assertEqual(graph.twins({1: a, 2: b}, fields, {1: [], 2: [notch]}), {})

    def test_the_gap_between_an_objects_separate_solids_is_not_a_port(self):
        from p3d.mesh.model import Mesh
        a, b = box((10, 10, 10)), box((10, 10, 10), origin=(14, 0, 0))     # one object, two solids 4 mm apart
        self.assertEqual(graph.ports(Mesh.concatenate([a, b])), [])

    def test_a_socket_cutter_on_one_of_several_solids_is_a_port(self):
        from p3d.mesh.model import Mesh
        part, far = box((20, 20, 20)), box((10, 10, 10), origin=(60, 0, 0))   # one object, two solids
        socket = box((6, 6, 8), origin=(7, 7, 13))
        found = graph.ports(Mesh.concatenate([part, far]), cutters=(socket,))
        self.assertTrue(any(np.linalg.norm(p.centre[:2] - 10) < 1 for p in found))

    def test_a_hole_into_a_hollow_is_a_port_as_wide_as_the_hole(self):
        # a hammer head: a closed hollow with 3 mm walls, entered through a 10 mm hole in its top; the pocket the
        # closing finds is the whole hollow, far deeper than any socket, and is read as the bore under the hole
        g = np.ones((24, 24, 40), bool)
        g[3:21, 3:21, 3:37] = False
        g[7:17, 7:17, 37:] = False
        found = [p for p in graph.ports(blocks(g)) if np.linalg.norm(p.mouth[:2] - 12) < 1.5 and p.axis[2] > 0.9]
        self.assertTrue(found)
        self.assertTrue(all(5.0 <= p.radius <= 7.5 and p.depth > 8 for p in found))

    def test_a_tube_post_is_as_wide_as_its_outside(self):
        yy, xx = np.mgrid[0:30, 0:30] + 0.5
        r = np.hypot(xx - 15, yy - 15)
        g = np.zeros((30, 30, 18), bool)
        g[:, :, :5] = True
        g[:, :, 5:] = ((r <= 6.5) & (r >= 4.5))[:, :, None]      # a tube 13 mm tall on a slab, walls 2 mm thick
        post = [p for p in graph.pegs(blocks(g)) if p.axis[2] > 0.9 and p.length > 10]
        self.assertTrue(post)
        self.assertGreater(post[0].radius, 6.0)                   # its walls alone would make it 4.7 mm
        g[:, :, 7:] = False                                       # cut down to a rim 2 mm tall: a lip, not a post
        rim = [p for p in graph.pegs(blocks(g)) if p.axis[2] > 0.9 and p.centre[2] > 5]
        self.assertTrue(rim)
        self.assertTrue(all(p.radius < 6.0 for p in rim))         # read by its volume, not as a tube's outside
        self.assertTrue(post[0].tube and not any(p.tube for p in rim))

    def test_a_tube_peg_is_gated_against_its_pockets_opening(self):
        # a cut's dowel read as a tube (5.3 mm outside) and its socket read part full under the other half's lid
        # (equivalent width 3.8 mm, opening 5.6 mm): paired by the opening, as a solid peg of that width is not
        socket = graph.Port(np.zeros(3), np.zeros(3), np.array([0, 0, 1.0]), 5.55, 3.09, 137.9, np.zeros((1, 3)))
        dowel = graph.Peg(np.zeros(3), np.array([0, 0, -1.0]), np.zeros(3), 5.3, 5.34, 46.0, np.zeros((1, 3)), True)
        solid = graph.Peg(np.zeros(3), np.array([0, 0, -1.0]), np.zeros(3), 5.3, 5.34, 470.0, np.zeros((1, 3)))
        node = lambda ports, pegs: graph.Node(1, "x", None, np.eye(4), False, 0, cutters=(), ports=ports, pegs=pegs)
        with patch.object(graph, "_features", lambda n: (n.ports, n.pegs)):
            self.assertEqual([p[0] for p in graph._joint_pairs(node([], [dowel]), node([socket], []))], ["peg-pocket"])
            self.assertEqual([p[0] for p in graph._joint_pairs(node([socket], []), node([], [dowel]))], ["pocket-peg"])
            self.assertEqual(graph._joint_pairs(node([], [solid]), node([socket], [])), [])

    def test_a_see_through_hole_is_a_ring_a_shaft_passes_through(self):
        # a fist: a block 16 mm long with a round hole 7 mm across through it along x
        zz, yy = np.mgrid[0:14, 0:14] + 0.5
        g = np.ones((16, 14, 14), bool)
        g[:, :, :] &= (np.hypot(yy - 7, zz - 7) > 3.5)[None]
        rs = graph.rings(blocks(g))
        self.assertTrue(rs)
        r = rs[0]
        self.assertGreater(abs(r.axis[0]), 0.9)
        self.assertLess(np.hypot(r.centre[1] - 7, r.centre[2] - 7), 1.0)
        self.assertTrue(2.5 < r.radius < 4.5)
        self.assertEqual(len(rs), 1)                                         # one hole, however many views see it
        self.assertFalse(graph.rings(blocks(np.ones((16, 14, 14), bool))))     # a solid block has none

    def test_a_round_handle_has_shafts_and_a_flat_blade_has_none(self):
        rod = cylinder(radius=3.5, height=60.0, n=64)
        sh = graph.shafts(rod)
        self.assertTrue(sh)
        self.assertTrue(all(abs(p.axis[2]) > 0.99 and abs(p.radius - 3.5) < 0.5 for p in sh))
        self.assertFalse(graph.shafts(box((60.0, 20.0, 2.0))))

    def test_a_handle_cut_down_to_a_knob_has_no_shafts(self):
        rod = cylinder(radius=3.0, height=60.0, n=64)             # 60 mm long, centred on the origin along z
        cut = box((20.0, 20.0, 60.0), origin=(-10.0, -10.0, -20.0))    # leaves the bottom 10 mm
        self.assertTrue(graph.shafts(rod))
        self.assertFalse(graph.shafts(rod, [cut]))
        gone = box((20.0, 20.0, 80.0), origin=(-10.0, -10.0, -40.0))  # a piece the cutters take whole
        self.assertFalse(graph.shafts(Mesh.concatenate([rod, box((4.0, 4.0, 4.0), origin=(50.0, 0, 0))]), [gone]))

    def test_a_tube_posts_bore_is_not_a_ring(self):
        # a tube post on a slab, its bore open through the slab: seen through, but what plugs into it is a tube
        yy, xx = np.mgrid[0:30, 0:30] + 0.5
        r = np.hypot(xx - 15, yy - 15)
        g = np.zeros((30, 30, 18), bool)
        g[:, :, :5] = r[:, :, None] > 4.5
        g[:, :, 5:] = ((r <= 6.5) & (r >= 4.5))[:, :, None]
        m = blocks(g)
        self.assertTrue(graph._piece_pegs(m, []))                   # the post is a peg ...
        self.assertFalse([x for x in graph.rings(m) if abs(x.axis[2]) > 0.9])    # ... its bore no ring

    def test_a_far_coaxial_pin_does_not_hide_a_ring(self):
        yy, xx = np.mgrid[0:20, 0:20] + 0.5
        g = np.ones((20, 20, 4), bool)
        g &= (np.hypot(xx - 10, yy - 10) > 3.0)[:, :, None]     # a plate with a hole 6 mm across
        pin = cylinder(radius=4.0, height=20.0, n=64).apply_transform(_turn((0, 0, 1), 0, (10.0, 10.0, 300.0)))
        both = Mesh.concatenate([blocks(g), pin])               # a pin of another piece on the hole's axis
        self.assertTrue([r for r in graph.rings(both) if abs(r.axis[2]) > 0.9 and r.centre[2] < 10])

    def test_a_handle_is_gripped_through_a_fist(self):
        zz, yy = np.mgrid[0:14, 0:14] + 0.5
        g = np.ones((16, 14, 14), bool)
        g &= (np.hypot(yy - 7, zz - 7) > 3.5)[None]
        fist = blocks(g)
        rod = cylinder(radius=3.0, height=60.0, n=64).apply_transform(_turn((0, 1, 0), 90, (30.0, 30.0, 30.0)))
        child = graph.Node(1, "handle", rod, np.eye(4), False, 0, cutters=())
        parent = graph.Node(2, "fist", fist, np.eye(4), False, 0, cutters=())
        for n, m in ((child, rod), (parent, fist)):
            n.ports, n.pegs = graph.ports(m), graph._piece_pegs(m, [])
            n.rings, n.shafts = graph.rings(m), graph.shafts(m)
        self.assertTrue(child.shafts and parent.rings)
        cands = graph.mate(child, parent, graph._field(rod, []), graph._field(fist, []))
        grips = [x for x in cands if x.evidence.get("kind") == "shaft-ring"]
        self.assertTrue(grips)
        best = max(grips, key=lambda x: x.score)
        a = best.R @ graph._long_axis(rod)[0]
        self.assertGreater(abs(a[0]), 0.95)                         # the handle runs through the hole
        c = best.R @ rod.vertices.mean(0) + best.t
        self.assertLess(np.hypot(c[1] - 7, c[2] - 7), 1.0)
        self.assertGreater(best.score, 1.0)                          # held, not scored on its small contact
        grip = best.evidence["grip"]                                # what the hold check read
        self.assertTrue(grip["through"] and grip["held_as_pin"])
        self.assertGreater(grip["wall_samples"], 0)
        self.assertLessEqual(grip["wall_bite"], graph.GRIP_BITE)

    def test_a_ring_is_found_on_a_far_apart_piece_and_through_a_cutter(self):
        zz, yy = np.mgrid[0:14, 0:14] + 0.5
        g = np.ones((16, 14, 14), bool)
        g &= (np.hypot(yy - 7, zz - 7) > 3.5)[None]
        far = box((10, 10, 10), origin=(1000.0, 0, 0))        # a grid sized by the whole object would lose the hole
        both = Mesh.concatenate([blocks(g), far])
        self.assertTrue([r for r in graph.rings(both) if r.centre[0] < 100])
        solid = blocks(np.ones((16, 14, 14), bool))            # the same fist, its hole a negative volume
        bore = cylinder(radius=3.5, height=30.0, n=64).apply_transform(_turn((0, 1, 0), 90, (8.0, 7.0, 7.0)))
        self.assertFalse(graph.rings(solid))
        self.assertTrue(graph.rings(solid, [bore]))

    def test_a_shallow_hole_seen_from_many_sides_is_one_ring(self):
        yy, xx = np.mgrid[0:20, 0:20] + 0.5
        g = np.ones((20, 20, 2), bool)
        g &= (np.hypot(xx - 10, yy - 10) > 3.0)[:, :, None]     # a plate 2 mm thick with a hole 6 mm across
        self.assertEqual(len(graph.rings(blocks(g))), 1)

    def test_a_handle_is_one_stretch_a_ring_can_hold_anywhere_along(self):
        rod = cylinder(radius=3.0, height=60.0, n=64)
        sh = graph.shafts(rod)
        self.assertEqual(len(sh), 2)                             # one stretch, either way along it
        self.assertGreater(sh[0].length, 50)
        slides = graph._grip_slide(sh[0])
        self.assertGreater(slides[-1], 25)                       # its far ends are offered too

    def test_a_handle_drawn_out_of_the_fist_is_not_held(self):
        ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        wall = np.array([(x, 3.2 * np.cos(a), 3.2 * np.sin(a)) for x in np.arange(-4.0, 4.1, 1.0) for a in ang])
        ring = graph.Port(np.zeros(3), np.zeros(3), np.array([1.0, 0, 0]), 3.0, 8.0, 1.0, np.zeros((1, 3)), wall)

        def held(r, R, t):
            shaft = graph.Peg(np.zeros(3), np.array([-1.0, 0, 0]), np.array([15.0, 0, 0]), 30.0, r, 1.0,
                              np.zeros((1, 3)))
            pair = ("shaft-ring", shaft.centre, shaft.axis, ring.centre, ring.axis, np.zeros(1), None, ring, shaft,
                    ring)

            def field(q):                                # the handle, a rod along x, posed into the fist's frame
                p = (q - t) @ R
                return np.hypot(p[:, 1], p[:, 2]) - r
            return graph._through(pair, R, t, field)
        I, z = np.eye(3), np.zeros(3)
        self.assertTrue(held(3.0, I, z))
        self.assertTrue(held(3.0, I, np.array([0, 0.3, 0])))                 # within the clearance
        self.assertTrue(held(3.6, I, z))                                     # a little tight: the walls bite 0.4 mm
        self.assertFalse(held(3.0, I, np.array([0, 5.0, 0])))                # beside the hole
        self.assertFalse(held(3.0, I, np.array([0, 1.5, 0])))                # into the fingers
        self.assertFalse(held(3.0, I, np.array([20.0, 0, 0])))               # slid off its end
        self.assertFalse(held(3.0, I, np.array([-13.0, 0, 0])))              # ends inside the channel
        self.assertFalse(held(3.8, I, z))                                    # wider than the opening
        tilt = np.array([[np.cos(0.5), -np.sin(0.5), 0], [np.sin(0.5), np.cos(0.5), 0], [0, 0, 1.0]])
        self.assertFalse(held(3.0, tilt, z))                                 # across the channel
        pair = ("shaft-ring", np.zeros(3), np.array([-1.0, 0, 0]), ring.centre, ring.axis, np.zeros(1), None, ring,
                graph.Peg(np.zeros(3), np.array([-1.0, 0, 0]), np.array([15.0, 0, 0]), 30.0, 3.8, 1.0, np.zeros((1, 3))),
                ring)
        wide = graph._grip_check(pair, I, z, lambda q: np.hypot(q[:, 1], q[:, 2]) - 3.8)
        self.assertEqual((wide["through"], wide["failed"]), (False, "wall_bite"))
        self.assertGreater(wide["wall_bite"], graph.GRIP_BITE)
        off = graph._grip_check(pair, I, np.array([20.0, 0, 0]), lambda q: np.hypot(q[:, 1], q[:, 2]) - 3.8)
        self.assertEqual((off["failed"], off["wall_bite"]), ("outside", None))

    def test_a_short_wide_hollow_boss_is_as_wide_as_its_outside(self):
        # shorter than its outside radius, but long enough to plug in: a tube 5 mm tall, 13 mm across, walls 2 mm
        yy, xx = np.mgrid[0:30, 0:30] + 0.5
        r = np.hypot(xx - 15, yy - 15)
        g = np.zeros((30, 30, 10), bool)
        g[:, :, :5] = True
        g[:, :, 5:] = ((r <= 6.5) & (r >= 4.5))[:, :, None]
        boss = [p for p in graph.pegs(blocks(g)) if p.axis[2] > 0.9 and p.centre[2] > 5]
        self.assertTrue(boss)
        self.assertGreater(max(p.radius for p in boss), 6.0)

    def test_a_post_through_a_hole_into_a_hollow_is_held_like_a_pin(self):
        # a hollow head lowered onto a tube post: the post touches little inside the hollow, far less than a
        # part this large is asked to bear on, yet the joint is solid
        # a long hollow head, 1 mm thick at its top, entered through a round hole 11 mm across
        g = np.ones((24, 24, 80), bool)
        g[3:21, 3:21, 3:79] = False
        hy, hx = np.mgrid[0:24, 0:24] + 0.5
        g[:, :, 79:] &= (np.hypot(hx - 12, hy - 12) > 5.5)[:, :, None]
        head = blocks(g)
        yy, xx = np.mgrid[0:30, 0:30] + 0.5
        r = np.hypot(xx - 15, yy - 15)
        b = np.zeros((30, 30, 18), bool)
        b[:, :, :5] = True
        b[:, :, 5:] = ((r <= 5.0) & (r >= 3.0))[:, :, None]
        post = blocks(b)
        child = graph.Node(1, "head", head, np.eye(4), False, 0, cutters=())
        parent = graph.Node(2, "post", post, np.eye(4), False, 0, cutters=())
        for n, m in ((child, head), (parent, post)):
            n.ports, n.pegs = graph.ports(m), graph._piece_pegs(m, [])
        neck = [p for p in child.ports if p.neck]
        self.assertTrue(neck)
        cands = graph.mate(child, parent, graph._field(head, []), graph._field(post, []))
        through = [x for x in cands if x.evidence.get("kind") == "pocket-peg" and x.R[2, 2] < -0.9]
        self.assertTrue(through)
        best = max(through, key=lambda x: x.score)
        self.assertGreater(best.evidence["lined_child_pocket"], 0.5)
        self.assertGreater(best.score, 1.0)            # held fully, not by its 500 mm² of contact (0.4)
        # the evidence says which branch lined it: the sheath, the post held as a pin
        neck = best.evidence["neck"]
        self.assertTrue(neck["held_as_pin"])
        self.assertGreaterEqual(neck["sheathed"], graph.SHEATHED)
        self.assertLess(neck["surface_lined"][0], best.evidence["lined_child_pocket"])
        # a thin rod rattling in the same hole is not held by it
        b[:, :, 5:] = (r <= 2.5)[:, :, None]
        rod = blocks(b)
        parent = graph.Node(3, "rod", rod, np.eye(4), False, 0, cutters=())
        parent.ports, parent.pegs = graph.ports(rod), graph._piece_pegs(rod, [])
        loose = [x for x in graph.mate(child, parent, graph._field(head, []), graph._field(rod, []))
                 if x.evidence.get("kind") == "pocket-peg" and x.R[2, 2] < -0.9]
        self.assertTrue(all(x.score < 0.3 for x in loose))
        self.assertTrue(all(not x.evidence.get("neck", {}).get("held_as_pin") for x in loose))

    def test_two_pieces_of_a_handle_meet_end_to_end_on_their_key(self):
        # an 8 mm square handle cut in two: a 2 mm square key on the lower piece's top end, its socket in the long
        # upper piece's bottom end. The end faces are all the two bear on, far less than the long piece's share
        low = np.zeros((16, 16, 84), bool)
        low[:, :, :80] = True
        low[6:10, 6:10, 80:84] = True
        up = np.ones((16, 16, 300), bool)
        up[6:10, 6:10, :5] = False
        low_m, up_m = blocks(low, 0.5), blocks(up, 0.5)
        child = graph.Node(1, "upper", up_m, np.eye(4), False, 0, cutters=())
        parent = graph.Node(2, "lower", low_m, np.eye(4), False, 0, cutters=())
        for n, m in ((child, up_m), (parent, low_m)):
            n.ports, n.pegs = graph.ports(m), graph._piece_pegs(m, [])
        best = max(graph.mate(child, parent, graph._field(up_m, []), graph._field(low_m, [])), key=lambda x: x.score)
        self.assertEqual(best.evidence["kind"], "pocket-peg")
        self.assertAlmostEqual(float(best.t[2]), 40.0, delta=0.6)     # upper piece's bottom on the lower's top
        self.assertGreater(best.score, 2.0)
        # the evidence says what the support check read: the end-face contact, and the contact it then asked for
        self.assertGreaterEqual(best.evidence["tip"]["end_face_mm2"], graph.TIP_SUPPORT_MM2)
        self.assertEqual(best.evidence["tip"]["support_need_mm2"], graph.TIP_SUPPORT_MM2)

    def test_a_tip_is_where_a_connector_opens_at_the_parts_end(self):
        rod = box((4, 4, 100))
        def port(mouth, centre):
            return graph.Port(np.array(centre, float), np.array(mouth, float), np.array([0.0, 0.0, -1.0]), 1.0, 12.0,
                              40.0, np.zeros((1, 3)))
        self.assertTrue(graph._at_tip(rod, port((2, 2, 0), (2, 2, 6))))
        self.assertFalse(graph._at_tip(rod, port((2, 2, 9), (2, 2, 15))))      # a deep pocket opening 9 mm in
        whole = graph.Peg(np.array([2.0, 2, 50]), np.array([0.0, 0, 1]), np.array([2.0, 2, 0]), 100.0, 2.0, 1.0,
                          np.zeros((1, 3)))
        self.assertFalse(graph._at_tip(rod, whole))                             # the part itself, not its key

    def test_the_long_axis_ignores_vertices_no_face_uses(self):
        from p3d.mesh.model import Mesh
        rod = box((4, 4, 100))
        stray = Mesh(np.vstack([rod.vertices, [[500.0, 0, 0]]]), rod.faces)
        axis, lo, hi = graph._long_axis(stray)
        self.assertGreater(abs(axis[2]), 0.99)
        self.assertAlmostEqual(hi - lo, 100.0, places=3)

    def test_the_long_axis_is_not_tilted_by_a_finely_tessellated_end(self):
        from p3d.mesh.model import Mesh
        rod = box((4, 4, 100))                                      # eight vertices
        g = np.zeros((20, 20, 20), bool)
        g[5:15, 5:15, 5:15] = True
        nub = blocks(g, 0.1)                                         # a 1 mm cube of thousands of vertices ...
        nub.apply_translation((9.5, 1.5, -0.5))                      # ... to one side of the rod's end
        axis = graph._long_axis(Mesh.concatenate([rod, nub]))[0]
        self.assertGreater(abs(axis[2]), 0.99)

    def test_the_long_axis_is_the_same_for_any_tessellation_of_a_surface(self):
        shear = np.array([[1.0, 0.0, 0.0], [0.6, 1.0, 0.0], [0.0, 0.0, 1.0]])
        coarse = box((10, 6, 3))                                     # two triangles a face
        fine = blocks(np.ones((10, 6, 3), bool), 1.0)                # two triangles a square millimetre
        for m in (coarse, fine):
            m.vertices = m.vertices @ shear.T
        a, b = graph._long_axis(coarse)[0], graph._long_axis(fine)[0]
        self.assertGreater(abs(float(a @ b)), 1 - 1e-9)

    def test_only_the_end_face_around_a_key_counts_as_where_two_pieces_bear(self):
        # a square key 4 mm across standing 6 mm out of an end face at z = 0: its corners reach 2.8 mm
        key = graph.Peg(np.array([0.0, 0, 3]), np.array([0.0, 0, 1]), np.array([0.0, 0, 0]), 6.0, 2.26, 96.0,
                        np.mgrid[-1.75:1.76:0.5, -1.75:1.76:0.5, 0.25:5.76:0.5].reshape(3, -1).T)   # 0.5 mm voxels
        walls = np.array([[2.0, 2.0, z] for z in np.linspace(1.5, 6, 20)] + [[2.0, -1.0, 3.0]] * 20)
        face = np.array([[r * np.cos(a), r * np.sin(a), 0.0] for r in (4.0, 5.0) for a in np.linspace(0, 6, 10)])
        w = np.ones(len(walls) + len(face))
        pts = np.vstack([walls, face])
        on_walls = np.arange(len(pts)) < len(walls)
        self.assertEqual(graph._end_faces(key, pts, w, on_walls), 0.0)    # corners lie past its mean radius
        self.assertAlmostEqual(graph._end_faces(key, pts, w, ~on_walls), len(face) / len(pts))
        # read on a 2 mm grid, its voxel centres lie 1 mm inside its walls: the walls still do not count
        coarse = graph.Peg(key.centre, key.axis, key.base, 6.0, 2.26, 96.0,
                           np.array([[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (1.0, 3.0, 5.0)]))
        self.assertEqual(graph._end_faces(coarse, pts, w, on_walls), 0.0)

    def test_keys_at_both_parts_tips_are_paired_though_surface_detail_matches_more_closely(self):
        def port(at, axis, r):
            return graph.Port(np.array(at, float), np.array(at, float), np.array(axis, float), r, 2.0,
                              np.pi * r * r * 2.0, np.zeros((1, 3)))
        def peg(at, axis, r):
            return graph.Peg(np.array(at, float), np.array(axis, float), np.array(at, float), 2.0, r,
                             np.pi * r * r * 2.0, np.zeros((1, 3)))
        child = graph.Node(1, "upper", box((4, 4, 100)), np.eye(4), False, 0, cutters=())
        parent = graph.Node(2, "lower", box((4, 4, 100)), np.eye(4), False, 0, cutters=())
        child.ports = [port((4, 2, z), (1, 0, 0), 1.0) for z in range(10, 90, 4)] + [port((2, 2, 1), (0, 0, -1), 1.0)]
        child.pegs = []
        parent.ports = []
        parent.pegs = [peg((4, 2, z), (1, 0, 0), 1.0) for z in range(10, 90, 4)] + [peg((2, 2, 99), (0, 0, 1), 1.2)]
        pairs = graph._joint_pairs(child, parent)
        self.assertTrue(any(p[8].centre[2] == 1 and p[9].centre[2] == 99 for p in pairs))

    def test_a_large_connector_is_paired_though_small_recesses_match_more_closely(self):
        def port(r, depth):
            return graph.Port(np.zeros(3), np.zeros(3), np.array([0.0, 0.0, 1.0]), r, depth,
                              np.pi * r * r * depth, np.zeros((1, 3)))
        def peg(r, length, at):
            return graph.Peg(np.array(at, float), np.array([0.0, 0.0, 1.0]), np.array(at, float), length, r,
                             np.pi * r * r * length, np.zeros((1, 3)))
        child = graph.Node(1, "head", box((1, 1, 1)), np.eye(4), False, 0, cutters=())
        parent = graph.Node(2, "post", box((1, 1, 1)), np.eye(4), False, 0, cutters=())
        child.ports = [port(1.0, 2.0) for _ in range(20)] + [port(7.0, 12.0)]
        child.pegs = []
        parent.ports = []
        parent.pegs = [peg(1.0, 2.0, (200.0 + k, 0, 0)) for k in range(20)] + [peg(6.5, 13.0, (300.0, 0, 0))]
        pairs = graph._joint_pairs(child, parent)
        self.assertTrue(any(p[8].radius == 7.0 and p[9].radius == 6.5 for p in pairs))

    def test_a_port_lining_holds_no_wall_hidden_in_another_cutter(self):
        part = box((20, 20, 20))
        socket, inner = box((6, 6, 8), origin=(7, 7, 13)), box((2, 2, 2), origin=(9, 9, 15))   # inner: open space
        found = graph.ports(part, cutters=(socket, inner))
        self.assertTrue(found)
        for p in found:
            self.assertFalse(np.all((p.wall > [8.9, 8.9, 14.9]) & (p.wall < [11.1, 11.1, 17.1]), axis=1).any())

    def test_a_cutter_inside_another_adds_no_wall_to_the_twin_descriptor(self):
        part = box((20, 20, 20))
        notch, inner = box((12, 12, 12), origin=(-1, -1, 10)), box((4, 4, 4), origin=(2, 2, 14))
        one = graph.material_descriptor(part, graph._field(part, [notch]), [notch])
        both = graph.material_descriptor(part, graph._field(part, [notch, inner]), [notch, inner])
        np.testing.assert_allclose(both, one, rtol=0.01)                    # inner lies wholly in open space

    def test_a_tiny_hole_barely_moves_the_twin_descriptor(self):
        part, pin = box((40, 10, 10)), box((0.5, 0.5, 0.5), origin=(2, 2, 2))   # an enclosed pinhole by one end
        whole = graph.descriptor(part)
        holed = graph.material_descriptor(part, graph._field(part, [pin]), [pin])
        np.testing.assert_allclose(holed[2:], whole[2:], rtol=0.02)

    def test_feature_cache_keys_follow_the_cutters_placement(self):
        part = box((20, 20, 10))
        a = graph._field(part, [box((4, 4, 4), origin=(2, 2, 6))])
        b = graph._field(part, [box((4, 4, 4), origin=(14, 14, 6))])
        self.assertNotEqual(a.cut_key, b.cut_key)

    def test_a_peg_lining_a_childs_socket_is_contact(self):
        host, sock = box((20, 20, 20)), box((6, 6, 8), origin=(7, 7, 12.01))      # open at the top
        peg = box((6, 6, 8), origin=(7, 7, 12))                                    # fills it exactly
        child = graph.Node(1, "host", host, np.eye(4), True, cutters=(sock,))
        parent = graph.Node(2, "peg", peg, np.eye(4), True)
        sample = graph.boundary_samples(host, (sock,), 3000, seed=21)
        ev = graph.evidence(child, parent, np.eye(3), np.zeros(3), graph._field(host, [sock]), graph._field(peg),
                            sample)
        # the socket's walls and floor inside the host (4 x 6 x 8 + 36 mm2) line the peg; the top face around
        # the mouth touches nothing
        self.assertGreater(ev["contact_mm2"], 0.8 * (4 * 6 * 8 + 36))

    def test_saved_contact_is_scaled_by_the_material_left(self):
        part, cut = box((20, 20, 20)), box((22, 22, 20), origin=(-1, -1, 1))       # leaves a 1 mm floor
        pts, w = graph.boundary_samples(part, (cut,), 3000, seed=21)
        floor = 2 * 20 * 20 + 4 * 20 * 1                                            # both faces, the rim edges
        self.assertAlmostEqual(float(w.sum()), floor, delta=0.1 * floor)        # not the uncut 2,400 mm2

    def test_faces_buried_in_another_volume_are_not_boundary(self):
        from p3d.mesh.model import Mesh
        a, b = box((10, 10, 10)), box((10, 10, 10), origin=(5, 0, 0))              # overlap by half
        pts, w = graph.boundary_samples(Mesh.concatenate([a, b]), (), 4000, seed=21)
        union = 2 * 15 * 10 + 2 * 15 * 10 + 2 * 10 * 10                           # a 15 x 10 x 10 block
        self.assertAlmostEqual(float(w.sum()), union, delta=0.05 * union)
        self.assertFalse(np.any((pts[:, 0] > 5.01) & (pts[:, 0] < 9.99) & (pts[:, 1] > 0.01) & (pts[:, 1] < 9.99)
                                & (pts[:, 2] > 0.01) & (pts[:, 2] < 9.99)))

    def test_collision_shares_are_weighted_by_material_area(self):
        pts = np.array([[0.0, 0, 0], [10.0, 0, 0]])
        deep_at_origin = lambda q: np.where(np.linalg.norm(q, axis=1) < 1, -5.0, 5.0)
        hit, share = graph._collides((pts, np.array([1.0, 9.0])), [(deep_at_origin, np.eye(4))])
        self.assertAlmostEqual(share, 0.1)                   # one sample standing for a tenth of the area
        self.assertFalse(graph._collides((pts, np.array([1.0, 99.0])), [(deep_at_origin, np.eye(4))])[0])

    def test_a_shallow_broad_seat_is_not_a_collision_where_two_chains_meet(self):
        # the field reads a sample's x as its depth: 50 samples pressed 0.5 mm in, 150 on the surface, 800 away
        x = np.concatenate([np.full(50, -0.5), np.zeros(150), np.full(800, 5.0)])
        pts = np.column_stack([x, np.zeros((len(x), 2))])
        depth = lambda q: q[:, 0]
        self.assertTrue(graph._collides(pts, [(depth, np.eye(4))])[0])           # 5% deeper than 0.3 mm
        self.assertFalse(graph._collides(pts, [(depth, np.eye(4))], seats=True)[0])
        # the same share pressed deeper than the audit allows, or with little contact around it, still collides
        deep = pts.copy()
        deep[:50, 0] = -2.0
        self.assertTrue(graph._collides(deep, [(depth, np.eye(4))], seats=True)[0])
        bare = pts.copy()
        bare[50:200, 0] = 5.0
        self.assertTrue(graph._collides(bare, [(depth, np.eye(4))], seats=True)[0])

    def test_a_layout_keeping_orientations_is_read_from_its_best_cut_faces(self):
        turned = graph._about(np.array([0.0, 0, 1]), np.radians(90.0))

        def cut(c, p, R, score=2.0):
            return graph.Candidate(c, p, R, np.zeros(3), "cut", {"faces_met": [[1, 2]]}, score)
        cands = {2: [cut(2, 1, np.eye(3))], 3: [cut(3, 1, np.eye(3)), cut(3, 2, turned, 1.0)],
                 4: [cut(4, 3, np.eye(3))]}
        framed = lambda c, p: True
        self.assertEqual(graph.orientation_kept(cands, framed), [2, 3, 4])
        cands[4] = [cut(4, 3, turned)]                          # one best cut turned: two are too few to tell
        self.assertEqual(graph.orientation_kept(cands, framed), [])
        cands[4] = [cut(4, 3, np.eye(3))]
        self.assertEqual(graph.orientation_kept(cands, lambda c, p: c != 4), [])   # a part the view did not pose
        cands[5] = [graph.Candidate(5, 1, turned, np.zeros(3), "cut", {"faces_met": []}, 2.0)]
        self.assertEqual(graph.orientation_kept(cands, framed), [2, 3, 4])         # a bare cut proves nothing

    def test_a_root_laid_turned_is_read_from_its_best_proven_cut_with_a_part_that_kept_its_turn(self):
        # with no saved frame the root is the largest part, laid as the file stores it: a cape laid flat to print
        # meets the parts that kept their turn (2, 3) by cuts turned as it was laid
        laid = graph._about(np.array([1.0, 0, 0]), np.radians(93.0))

        def cut(c, p, R, score=2.0, faces=([1, 2],)):
            return graph.Candidate(c, p, R, np.zeros(3), "cut", {"faces_met": list(faces)}, score)
        onto = cut(2, 1, laid)
        cands = {2: [cut(2, 3, np.eye(3)), onto, cut(2, 1, np.eye(3), 1.5, faces=())],   # a bare cut proves nothing
                 3: [cut(3, 2, np.eye(3)), cut(3, 1, laid, 0.5)],                          # nor does a weak one
                 4: [cut(4, 1, np.eye(3), 3.0)]}                                           # 4 did not keep its turn
        self.assertIs(graph.root_laid_with(cands, [2, 3], 1), onto)
        self.assertIsNone(graph.root_laid_with(cands, [], 1))
        cands[2][1] = cut(2, 1, laid, 0.9)                     # one face pair that merely matches turns nothing
        self.assertIsNone(graph.root_laid_with(cands, [2, 3], 1))
        cands[2][1] = cut(2, 1, graph._about(np.array([1.0, 0, 0]), np.radians(10.0)))
        self.assertIsNone(graph.root_laid_with(cands, [2, 3], 1))                          # laid as it is assembled

    def test_a_face_bent_by_a_few_degrees_is_also_offered_whole(self):
        def prism(rise):
            # a 20 x 10 block whose top rises to a ridge along its middle (x = 10), extruded along y
            prof = np.array([[0, 0], [20, 0], [20, 4], [10, 4 + rise], [0, 4]], float)
            v = np.vstack([np.column_stack([prof[:, 0], np.zeros(5), prof[:, 1]]),
                           np.column_stack([prof[:, 0], np.full(5, 10.0), prof[:, 1]])])
            f = [[0, 1 + k, 2 + k] for k in range(3)] + [[5, 7 + k, 6 + k] for k in range(3)]
            for k in range(5):
                a, b = k, (k + 1) % 5
                f += [[a, b + 5, b], [a, a + 5, b + 5]]
            return Mesh(v, np.array(f))
        tops = lambda faces: sorted(round(f["area"]) for f in faces if f["normal"][2] > 0.5)
        self.assertEqual(tops(graph.flat_faces(prism(10 * np.tan(np.radians(1.5))), bent=True)), [100, 100, 200])
        self.assertEqual(tops(graph.flat_faces(prism(10 * np.tan(np.radians(1.5))))), [100, 100])        # only when asked
        self.assertEqual(tops(graph.flat_faces(prism(10 * np.tan(np.radians(10.0))), bent=True)), [102, 102])
        # the bent face is made of its two planes: one surface, never a second face met, and taking one takes all
        faces = graph.flat_faces(prism(10 * np.tan(np.radians(1.5))), bent=True)
        whole = next(f for f in faces if len(f["planes"]) == 2)
        halves = [f for f in faces if f is not whole and graph._overlap(f, whole)]
        self.assertEqual(len(halves), 2)
        self.assertFalse(graph._overlap(*halves))
        taken = graph._sites_taken(1, 2, {"sites": ["face0", "face1"], "shared_sites": [["face4", None], [None, "face5"]]})
        self.assertEqual(taken, {(1, "face0"), (2, "face1"), (1, "face4"), (2, "face5")})

    def test_a_curved_surface_is_no_bent_face(self):
        # a finely tessellated cylinder: each facet within 2 degrees of the next, the whole surface far from a plane
        tube = cylinder(radius=20.0, height=100.0, n=180, axis=2)
        self.assertFalse(any(len(f["planes"]) > 1 for f in graph.flat_faces(tube, bent=True)))

    def test_a_flat_face_broken_by_flipped_triangles_is_one_face(self):
        # a 10 mm square cap in a 4x4 grid, turned and moved off the axes; the triangles of its diagonal cells are
        # wound the other way (a sculpt's wrist), so no piece in one direction reaches 60 mm2 on its own
        g = np.linspace(0.0, 10.0, 5)
        v = np.array([[x, y, 0.0] for y in g for x in g])
        tris = []
        for j in range(4):
            for i in range(4):
                a, b, c, d = j * 5 + i, j * 5 + i + 1, (j + 1) * 5 + i + 1, (j + 1) * 5 + i
                cell = [[a, c, b], [a, d, c]]                    # facing -z
                tris += [t[::-1] for t in cell] if i == j else cell
        t = np.radians(20)
        R = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
        cap = Mesh(v @ R.T + [72.0, -0.8, 5.0], np.array(tris))
        (f,) = graph.flat_faces(cap, min_area=60.0)
        self.assertAlmostEqual(f["area"], 100.0, places=3)
        self.assertGreater(len(f["planes"]), 1)
        np.testing.assert_allclose(f["normal"], R @ [0, 0, -1.0], atol=1e-6)
        # a tube's narrow facets, each under 60 mm2, lie off one another's planes: none joined
        tube = cylinder(radius=20.0, height=50.0, n=180, axis=2)
        self.assertFalse(any(len(f["planes"]) > 1 for f in graph.flat_faces(tube, min_area=60.0)))

    def test_a_face_half_of_whose_triangles_are_flipped_keeps_its_largest_pieces_side(self):
        # every cell of a 10 mm square has one triangle wound each way: the areas cancel, the face still faces -z
        g = np.linspace(0.0, 10.0, 5)
        v = np.array([[x, y, 0.0] for y in g for x in g])
        tris = []
        for j in range(4):
            for i in range(4):
                a, b, c, d = j * 5 + i, j * 5 + i + 1, (j + 1) * 5 + i + 1, (j + 1) * 5 + i
                tris += [[a, c, b], [a, c, d]]
        (f,) = graph.flat_faces(Mesh(v, np.array(tris)), min_area=60.0)
        self.assertAlmostEqual(f["area"], 100.0, places=3)
        np.testing.assert_allclose(f["normal"], [0, 0, -1.0], atol=1e-9)

    def test_two_halves_of_a_cap_wound_opposite_ways_are_one_face(self):
        g = np.linspace(0.0, 10.0, 5)
        v = np.array([[x, y, 0.0] for y in g for x in g])
        tris = []
        for j in range(4):
            for i in range(4):
                a, b, c, d = j * 5 + i, j * 5 + i + 1, (j + 1) * 5 + i + 1, (j + 1) * 5 + i
                cell = [[a, c, b], [a, d, c]]
                tris += cell if j < 2 else [t[::-1] for t in cell]
        faces = graph.flat_faces(Mesh(v, np.array(tris)), min_area=60.0)
        self.assertEqual([round(f["area"], 3) for f in faces], [100.0])
        self.assertAlmostEqual(abs(faces[0]["normal"][2]), 1.0)

    def test_two_shattered_caps_near_one_plane_but_apart_are_two_faces(self):
        # two such caps 20 mm apart, the second 0.02 mm higher: no one plane fits both, each is a face
        g = np.linspace(0.0, 10.0, 5)
        v, tris = [], []
        for k, (dx, dz) in enumerate(((0.0, 0.0), (20.0, 0.02))):
            v += [[x + dx, y, dz] for y in g for x in g]
            for j in range(4):
                for i in range(4):
                    a, b, c, d = (np.array([j * 5 + i, j * 5 + i + 1, (j + 1) * 5 + i + 1, (j + 1) * 5 + i]) + 25 * k)
                    cell = [[a, c, b], [a, d, c]]
                    tris += cell if j < 2 else [t[::-1] for t in cell]
        faces = graph.flat_faces(Mesh(np.array(v), np.array(tris)), min_area=60.0)
        self.assertEqual(sorted(round(f["area"], 3) for f in faces), [100.0, 100.0])

    def test_shattered_caps_on_one_plane_split_it_once(self):
        # separate caps on one plane each read their piece of a plane split once, not one split per cap
        import scipy.sparse.csgraph as csgraph
        g = np.linspace(0.0, 10.0, 5)

        def caps(n):
            v, tris = [], []
            for k in range(n):
                v += [[x + 20.0 * k, y, 0.0] for y in g for x in g]
                for j in range(4):
                    for i in range(4):
                        a, b, c, d = (np.array([j * 5 + i, j * 5 + i + 1, (j + 1) * 5 + i + 1, (j + 1) * 5 + i])
                                      + 25 * k)
                        cell = [[a, c, b], [a, d, c]]
                        tris += cell if j < 2 else [t[::-1] for t in cell]
            return Mesh(np.array(v), np.array(tris))
        calls = []
        real = csgraph.connected_components
        with patch.object(csgraph, "connected_components", lambda *a, **k: calls.append(1) or real(*a, **k)):
            counts = []
            for n in (2, 6):
                calls.clear()
                faces = graph.flat_faces(caps(n), min_area=60.0)
                self.assertEqual([round(f["area"], 3) for f in faces], [100.0] * n)
                counts.append(len(calls))
        self.assertEqual(counts[0], counts[1])

    def test_flipped_specks_in_a_whole_face_add_no_second_face(self):
        # a 10 mm square, one triangle of each bottom-row cell wound the other way: the upper rows stay one face of 75 mm2
        g = np.linspace(0.0, 10.0, 5)
        v = np.array([[x, y, 0.0] for y in g for x in g])
        tris = []
        for j in range(4):
            for i in range(4):
                a, b, c, d = j * 5 + i, j * 5 + i + 1, (j + 1) * 5 + i + 1, (j + 1) * 5 + i
                tris += [[a, c, b], [a, c, d] if j == 0 else [a, d, c]]
        faces = graph.flat_faces(Mesh(v, np.array(tris)), min_area=25.0)
        self.assertEqual([round(f["area"], 3) for f in faces], [75.0])

    def test_a_sunk_link_leaves_the_largest_touching_rest_as_root(self):
        a, b = box((10, 10, 10)), box((10, 10, 10), origin=(14, 0, 0))     # 4 mm apart
        link = box((12, 4, 4), origin=(6, 3, 3))                           # spans the gap, 2/3 inside a and b
        root, rep = graph.validated_root({1: a, 2: b, 3: link})
        self.assertIn(3, rep["sunk"])
        self.assertEqual(len(root), 1)                                     # a and b no longer touch
        self.assertEqual(sum(len(c) for c in rep["floating"]), 1)


class SelectionTests(unittest.TestCase):
    def test_a_part_that_would_enclose_a_placed_one_is_rejected(self):
        small, anchor = centred(box((4, 4, 4))), box((4, 4, 4), origin=(30, 0, 0))
        shell = centred(box((20, 20, 20)))                    # its surface stays outside the small part ...
        meshes = {1: small, 4: anchor, 2: shell}
        fields = {o: SDF(m, voxel=0.5) for o, m in meshes.items()}
        samples = {o: area_samples(m, 800, seed=o) for o, m in meshes.items()}
        # a joint to the far part (its own pair is exempt) would put the shell around the small root part
        cand = graph.Candidate(2, 4, np.eye(3), np.zeros(3), "joint", {"sites": None}, 1.0)
        best = graph.select_tree([1, 4], [2], {2: [cand]}, fields, samples, log=lambda *a: None)[0]
        self.assertNotIn(2, best["poses"])                    # ... but the small part would be inside it
        self.assertTrue(any("part 1 would be" in r["why"] for rows in best["rejected"].values() for r in rows))

    def test_the_tree_search_logs_each_step_and_a_long_step_as_it_goes(self):
        # a run stopped by its time limit in the tree search shows how far it got
        a, b = centred(box((4, 4, 4))), centred(box((4, 4, 4)))
        fields = {1: SDF(a, voxel=0.5), 2: SDF(b, voxel=0.5)}
        samples = {1: area_samples(a, 400, seed=1), 2: area_samples(b, 400, seed=2)}
        cand = graph.Candidate(2, 1, np.eye(3), np.array([10.0, 0, 0]), "saved", {"sites": None}, 1.0)
        lines = []
        best = graph.select_tree([1], [2], {2: [cand]}, fields, samples, log=lines.append)[0]
        self.assertIn(2, best["poses"])
        self.assertEqual([x.split(":")[1] for x in lines], [" tree step 1"])
        self.assertIn("1 moves tried, 1 grown, 1 kept, best attaches 1 of 1", lines[0])
        with patch.object(graph, "PROGRESS_SECONDS", 0.0):
            lines.clear()
            graph.select_tree([1], [2], {2: [cand]}, fields, samples, log=lines.append)
        self.assertTrue(lines[0].startswith("graph: tree step 1: state 1 of 1, 1 moves tried, 0 grown"), lines)

    def test_a_sub_assembly_the_tree_left_out_adds_nothing_to_its_score(self):
        # part 2 hangs on the root; parts 3 and 4 join each other but nothing joins them to the root: trees with and
        # without that left-out pair are the same tree and rank equal
        boxes = {o: centred(box((4, 4, 4))) for o in (1, 2, 3, 4)}
        fields = {o: SDF(m, voxel=0.5) for o, m in boxes.items()}
        samples = {o: area_samples(m, 400, seed=o) for o, m in boxes.items()}
        cands = {2: [graph.Candidate(2, 1, np.eye(3), np.array([10.0, 0, 0]), "saved", {"sites": None}, 1.0)],
                 3: [graph.Candidate(3, 4, np.eye(3), np.array([10.0, 0, 0]), "saved", {"sites": None}, 1.5)]}
        out = graph.select_tree([1], [2, 3, 4], cands, fields, samples, log=lambda *a: None)
        same = [s for s in out if set(s["poses"]) == {1, 2}]
        self.assertTrue(any(s["unit_links"] for s in same))
        self.assertTrue(all(abs(s["score"] - 1.0) < 1e-9 for s in same), [s["score"] for s in same])

    def test_a_part_that_would_enclose_its_own_joint_partner_is_rejected(self):
        small, shell = centred(box((4, 4, 4))), centred(box((20, 20, 20)))
        fields = {1: SDF(small, voxel=0.5), 2: SDF(shell, voxel=0.5)}
        samples = {1: area_samples(small, 800, seed=1), 2: area_samples(shell, 800, seed=2)}
        cand = graph.Candidate(2, 1, np.eye(3), np.zeros(3), "saved", {"sites": None}, 1.0)
        best = graph.select_tree([1], [2], {2: [cand]}, fields, samples, log=lambda *a: None)[0]
        self.assertNotIn(2, best["poses"])
        # and the final audit does not exempt jointed pairs either
        hits = graph.audit_collisions({1: np.eye(4), 2: np.eye(4)}, fields, samples, {1: "pin", 2: "sleeve"})
        self.assertEqual(hits[0]["part"], "pin#1")
        # a pair audited elsewhere (two imports of one joined saved frame, both where it put them) is skipped
        self.assertEqual(graph.audit_collisions({1: np.eye(4), 2: np.eye(4)}, fields, samples, {1: "pin", 2: "sleeve"},
                                                lambda a, b: True), [])

    def test_two_identical_parts_placed_one_on_the_other_collide_though_their_surfaces_coincide(self):
        # two identical dowels a tenth of a millimetre apart: no surface point is deeper than the audit depth inside
        # the other, but they share their volume
        a, b = centred(box((5, 5, 13))), centred(box((5, 5, 13)))
        fields = {1: SDF(a, voxel=0.25), 2: SDF(b, voxel=0.25)}
        samples = {1: area_samples(a, 800, seed=1), 2: area_samples(b, 800, seed=2)}
        near = np.array([0.1, 0.1, 0.1])
        self.assertFalse(graph._collides(_posed_at(samples[2], near), [(fields[1], np.eye(4))],
                                         depth=graph.EVID.audit_depth)[0])
        cand = graph.Candidate(2, 1, np.eye(3), near, "saved", {"sites": None}, 1.0)
        best = graph.select_tree([1], [2], {2: [cand]}, fields, samples, log=lambda *a: None)[0]
        self.assertNotIn(2, best["poses"])
        M = np.eye(4)
        M[:3, 3] = near
        hits = graph.audit_collisions({1: np.eye(4), 2: M}, fields, samples, {1: "dowel", 2: "dowel"})
        self.assertEqual(len(hits), 2)
        self.assertTrue(all(h["volume"] > 0.9 for h in hits))
        # set side by side, face to face, they share no volume
        M[:3, 3] = [5.0, 0, 0]
        self.assertEqual(graph.audit_collisions({1: np.eye(4), 2: M}, fields, samples, {1: "dowel", 2: "dowel"}), [])
        # nor does a part thinner than twice the audit depth have a volume to read
        self.assertIsNone(graph.inner_samples(SDF(centred(box((5, 5, 1))), voxel=0.25),
                                              area_samples(centred(box((5, 5, 1))), 200, seed=3)))
        # a volume-only hit is reported by its volume, not as 0% of its surface
        M[:3, 3] = near
        hit = graph.audit_collisions({1: np.eye(4), 2: M}, fields, samples, {1: "dowel", 2: "dowel"})[0]
        self.assertIn("% of its volume", pipeline._overlap(hit))
        self.assertIn("% of its surface", pipeline._overlap({"share": 0.05, "max_depth_mm": 1.0}))

    def test_the_volume_check_lets_a_pair_go_as_deep_as_its_caller_does(self):
        # two blocks overlapping by 1.5 mm (a cut's seam pressed that far): over 2% of one's volume is 0.3 mm inside
        # the other, none of it 0.9 mm (AUDIT_DEPTH, the depth a cut's own pair is allowed)
        a = centred(box((10, 10, 10)))
        fields, samples = {1: SDF(a, voxel=0.25), 2: SDF(a, voxel=0.25)}, {1: area_samples(a, 800, seed=1),
                                                                          2: area_samples(a, 800, seed=2)}
        M = np.eye(4)
        M[:3, 3] = [8.5, 0, 0]
        inner = graph.inner_samples(fields[1], samples[1], seed=1)
        self.assertGreater(graph._inner_share(inner, np.eye(4), fields[2], M), graph.TREE.collide_share)
        self.assertEqual(graph._inner_share(inner, np.eye(4), fields[2], M, depth=graph.EVID.audit_depth), 0.0)
        cache = {}
        self.assertTrue(graph._sinks(1, np.eye(4), [(2, M)], fields, samples, cache))
        self.assertFalse(graph._sinks(1, np.eye(4), [(2, M)], fields, samples, cache, depth=graph.EVID.audit_depth))
        # a part too thin for interior points is drawn once, its None kept
        thin = centred(box((5, 5, 1)))
        fields[3], samples[3] = SDF(thin, voxel=0.25), area_samples(thin, 200, seed=3)
        with patch.object(graph, "inner_samples", wraps=graph.inner_samples) as drawn:
            for _ in range(3):
                self.assertFalse(graph._sinks(3, np.eye(4), [(2, M)], fields, samples, cache))
        self.assertEqual(drawn.call_count, 1)

    def test_a_small_part_inside_a_large_moving_one_clashes_by_its_own_volume(self):
        # a 4 mm cube inside a 20 mm one is under 1% of the large one's volume: only its own share shows it
        big, small = centred(box((20, 20, 20))), centred(box((4, 4, 4)))
        fields = {1: SDF(big, voxel=0.5), 2: SDF(small, voxel=0.25)}
        samples = {1: area_samples(big, 1500, seed=1), 2: area_samples(small, 400, seed=2)}
        poses = {1: np.eye(4), 2: np.eye(4)}
        self.assertFalse(graph._sinks(1, np.eye(4), [(2, np.eye(4))], fields, samples, {}))
        with patch.object(graph, "_collides", lambda *a, **k: (False, 0.0)):   # surfaces passing, as when they coincide
            self.assertTrue(graph._clash([1], {1: graph._posed(samples[1], np.eye(4))}, [2], poses, fields, samples))

    def test_a_thin_diagonal_rod_is_sampled_until_enough_of_its_volume_is_found(self):
        # a rod 5 mm thick laid along its box's diagonal: under 1% of that box is deep inside it, so one draw finds too few
        t = np.radians(45)
        R = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
        S = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
        rod = centred(box((5, 5, 80)))
        rod = graph.Mesh(rod.vertices @ (R @ S).T, rod.faces)
        field, sample = SDF(rod, voxel=0.25), area_samples(rod, 800, seed=4)
        pts = graph.inner_samples(field, sample, seed=4)
        self.assertGreaterEqual(len(pts), graph.TREE.inner_min)
        self.assertTrue(np.all(field(pts) < -graph.EVID.audit_depth))
        # too few points after every draw: no share is read from them
        with using(DEFAULT.with_changes(tree={"inner_min": 10 ** 6})):
            self.assertIsNone(graph.inner_samples(field, sample, seed=4))

    def test_a_long_outline_matched_closely_by_one_face_alone_is_a_fingerprint(self):
        def cut(c, p, sites, d, area=3000.0):
            return graph.Candidate(c, p, np.eye(3), np.zeros(3), "cut", {
                "kind": "cut faces", "sites": sites, "outline_distance": d, "face_mm2": area,
                "parent_face_mm2": area, "faces_met": [], "connector": False}, 1.5)
        cape = cut(6, 24, ["face0", "face4"], 0.003)
        back = cut(24, 6, ["face4", "face0"], 0.0028)                   # the same pair the other way: no rival
        small = cut(8, 2, ["face1", "face2"], 0.001, area=60.0)         # a short outline fits many faces closely
        loose = cut(9, 2, ["face1", "face3"], 0.006)
        rivalled = cut(10, 12, ["face0", "face1"], 0.002)
        rival = cut(10, 14, ["face0", "face2"], 0.005)                  # the same face nearly as close elsewhere
        edge_d = cut(11, 2, ["face0", "face5"], 0.004)                  # at the limits once rounded: maybe over
        edge_a = cut(12, 2, ["face0", "face6"], 0.002, area=200.0)
        cands = {6: [cape], 24: [back], 8: [small], 9: [loose], 10: [rivalled, rival], 11: [edge_d], 12: [edge_a]}
        self.assertEqual(graph.fingerprint_cuts(cands), [(6, 24), (24, 6)])
        edge = lambda x: {"source": "cut", "evidence": x.evidence}
        self.assertFalse(graph.bare_cut(edge(cape)))
        self.assertTrue(all(graph.bare_cut(edge(x)) for x in (small, loose, rivalled, rival)))
        rival.evidence["outline_distance"] = 0.007                       # three times worse: the closer one stands
        self.assertIn((10, 12), graph.fingerprint_cuts(cands))
        self.assertFalse(graph.bare_cut(edge(rivalled)))
        cands[6].append(cut(6, 30, ["face0", "face1"], 0.0035))          # a later rival takes the mark away
        self.assertNotIn((6, 24), graph.fingerprint_cuts(cands))
        self.assertTrue(graph.bare_cut(edge(cape)))
        cands[6].pop()
        cape.evidence["shared_sites"] = [["face9", None]]                # face0 is one plane of a bent face 9 ...
        cands[6].append(cut(6, 30, ["face9", "face1"], 0.0035))          # ... which another pairing takes
        self.assertNotIn((6, 24), graph.fingerprint_cuts(cands))
        cands[6].pop()
        del cape.evidence["shared_sites"]
        spun = cut(6, 24, ["face0", "face4"], 0.0031)                   # the same pair half a turn round: a rectangle
        spun.R = graph._about(np.array([0.0, 0, 1]), np.pi)
        cands[6].append(spun)
        self.assertNotIn((6, 24), graph.fingerprint_cuts(cands))
        cands[6].pop()
        cape.evidence["face_connectors"] = [True, False]                  # a dowel hole across from nothing
        self.assertNotIn((6, 24), graph.fingerprint_cuts(cands))
        cape.evidence["connector"] = True                                 # ... unless the pose meets it
        self.assertIn((6, 24), graph.fingerprint_cuts(cands))

    def test_a_solid_joint_wins_over_a_closer_fitting_bare_cut(self):
        # the same part offered two ways: a flat-face match with no pocket or peg scores higher than the joint, but
        # proves nothing; the tree that needs no judgment is chosen
        host, part = box((10, 10, 10)), box((10, 10, 4))
        fields = {1: SDF(host, voxel=0.5), 2: SDF(part, voxel=0.5)}
        samples = {1: area_samples(host, 800, seed=1), 2: area_samples(part, 800, seed=2)}
        on_top, beside = np.array([0, 0, 10.0]), np.array([10.0, 0, 0])
        cut = graph.Candidate(2, 1, np.eye(3), on_top, "cut", {"sites": ["face0", "face1"], "connector": False}, 1.6)
        joint = graph.Candidate(2, 1, np.eye(3), beside, "joint", {"sites": ["peg0", "pocket0"]}, 0.9)
        best = graph.select_tree([1], [2], {2: [cut, joint]}, fields, samples, log=lambda *a: None)[0]
        self.assertEqual([e["source"] for e in best["edges"]], ["joint"])
        self.assertTrue(np.allclose(best["poses"][2][:3, 3], beside))

    def test_solid_evidence_the_tree_did_not_use_but_bears_out_tips_a_close_choice(self):
        # part 2 fits on top of host 1 a little better than between hosts 1 and 3, but between them its joints to
        # both hosts hold at once: the arrangement the second interface confirms is chosen, and the pair reported
        host, other, part = box((10, 10, 10)), box((10, 10, 10), origin=(14, 0, 0)), box((4, 10, 10))
        fields = {1: SDF(host, voxel=0.5), 3: SDF(other, voxel=0.5), 2: SDF(part, voxel=0.5)}
        samples = {1: area_samples(host, 800, seed=1), 3: area_samples(other, 800, seed=3),
                   2: area_samples(part, 800, seed=2)}
        between, on_top = np.array([10.0, 0, 0]), np.array([3.0, 0, 10.0])
        cands = [graph.Candidate(2, 1, np.eye(3), on_top, "joint", {"sites": ["peg0", "pocket0"]}, 1.05),
                 graph.Candidate(2, 1, np.eye(3), between, "joint", {"sites": ["peg1", "pocket1"]}, 1.0),
                 graph.Candidate(2, 3, np.eye(3), between, "joint", {"sites": ["peg2", "pocket2"]}, 0.9)]
        best = graph.select_tree([1, 3], [2], {2: cands}, fields, samples, log=lambda *a: None)[0]
        self.assertTrue(np.allclose(best["poses"][2][:3, 3], between))
        self.assertEqual(len(best["agreeing"]), 1)
        # without the second interface the better fit on top wins as before
        best = graph.select_tree([1, 3], [2], {2: cands[:2]}, fields, samples, log=lambda *a: None)[0]
        self.assertTrue(np.allclose(best["poses"][2][:3, 3], on_top))
        self.assertEqual(best["agreeing"], [])

    def test_part_names_break_a_near_tie_and_nothing_more(self):
        # a left hand fits the right arm a little better than the left arm: the names tip it onto the left arm,
        # but a clearly better fit still wins over them
        from p3d.assembly.names import relation
        host, other, part = box((10, 10, 10)), box((10, 10, 10), origin=(14, 0, 0)), box((4, 10, 10))
        fields = {1: SDF(host, voxel=0.5), 3: SDF(other, voxel=0.5), 2: SDF(part, voxel=0.5)}
        samples = {1: area_samples(host, 800, seed=1), 3: area_samples(other, 800, seed=3),
                   2: area_samples(part, 800, seed=2)}
        names = {1: "Left Arm", 3: "R_Arm", 2: "hand_L"}
        kin = lambda c, p: relation(names[c], names[p])
        on_left, on_right = np.array([3.0, 0, 10.0]), np.array([17.0, 0, 10.0])
        def cands(right_score):
            return [graph.Candidate(2, 1, np.eye(3), on_left, "joint", {"sites": ["peg0", "pocket0"]}, 1.0),
                    graph.Candidate(2, 3, np.eye(3), on_right, "joint", {"sites": ["peg1", "pocket1"]}, right_score)]
        quiet = lambda *a: None
        best = graph.select_tree([1, 3], [2], {2: cands(1.05)}, fields, samples, log=quiet)[0]
        self.assertTrue(np.allclose(best["poses"][2][:3, 3], on_right))           # names unread: the better fit
        best = graph.select_tree([1, 3], [2], {2: cands(1.05)}, fields, samples, log=quiet, kin=kin)[0]
        self.assertTrue(np.allclose(best["poses"][2][:3, 3], on_left))
        self.assertEqual((best["named"], best["edges"][0]["names"]), (1, 1))
        best = graph.select_tree([1, 3], [2], {2: cands(1.5)}, fields, samples, log=quiet, kin=kin)[0]
        self.assertTrue(np.allclose(best["poses"][2][:3, 3], on_right))
        self.assertEqual(best["named"], -1)
        # however many edges agree with their names, a tree gains at most NAME_CAP of them
        self.assertEqual(graph._named(10), graph._named(graph.NAME_CAP))
        self.assertEqual(graph._named(-10), -graph._named(graph.NAME_CAP))
        self.assertLess(graph._named(graph.NAME_CAP) - graph._named(-graph.NAME_CAP), graph.AMBIGUOUS_MARGIN)

    def test_a_saved_layout_scores_its_witnesses_once_however_many_members_it_hangs(self):
        # three pieces of one saved frame, each hung by the layout's own edge: the two witnesses' evidence counts
        # once, not once per member
        host = box((40, 10, 10))
        parts = {o: box((4, 4, 4)) for o in (2, 3, 4)}
        fields = {1: SDF(host, voxel=0.5), **{o: SDF(m, voxel=0.5) for o, m in parts.items()}}
        samples = {1: area_samples(host, 800, seed=1), **{o: area_samples(m, 400, seed=o) for o, m in parts.items()}}
        ev = {"kind": "saved layout", "layouts": ["layout1:[2, 3, 4]"], "taken": [], "borne_out_by": [],
              "move": np.eye(4).tolist()}
        cands = {o: [graph.Candidate(o, 1, np.eye(3), np.array([-14.0 + 12 * i, 0, 10.0]), "saved", dict(ev), 2.0)]
                 for i, o in enumerate((2, 3, 4))}
        best = graph.select_tree([1], [2, 3, 4], cands, fields, samples, log=lambda *a: None)[0]
        self.assertEqual(len(best["edges"]), 3)
        self.assertAlmostEqual(best["score"], 2.0)
        # whatever order the witnesses' own edges and the layout's edges come in, the pair counts once
        key = ["layout1:[2, 3, 4]"]
        lay = graph.Candidate(4, 1, np.eye(3), np.zeros(3), "saved", {**ev, "layouts": key}, 2.0)
        wx = graph.Candidate(2, 1, np.eye(3), np.zeros(3), "cut", {"kind": "cut", "layouts": key}, 1.2)
        wy = graph.Candidate(3, 1, np.eye(3), np.zeros(3), "cut", {"kind": "cut", "layouts": key}, 0.8)
        for order in ([wx, wy, lay], [wx, lay, wy], [lay, wx, wy], [lay, lay, wx]):
            total, paid = 0.0, {}
            for x in order:
                g, paid = graph._layout_gain(x, x.evidence["layouts"], paid)
                total += g
            self.assertAlmostEqual(total, 2.0)

    def test_names_count_only_on_edges_of_the_tree_as_chosen(self):
        # 4 and 5 join each other (their names agree) but nothing ties them to the root: their edge is not part
        # of the tree, so it adds nothing to the names the tree is chosen and reported by
        host, part = box((10, 10, 10)), box((4, 10, 10))
        a, b = box((4, 4, 4), origin=(40, 0, 0)), box((4, 4, 4), origin=(40, 0, 4))
        fields = {1: SDF(host, voxel=0.5), 2: SDF(part, voxel=0.5), 4: SDF(a, voxel=0.5), 5: SDF(b, voxel=0.5)}
        samples = {1: area_samples(host, 800, seed=1), 2: area_samples(part, 800, seed=2),
                   4: area_samples(a, 800, seed=4), 5: area_samples(b, 800, seed=5)}
        cands = {2: [graph.Candidate(2, 1, np.eye(3), np.array([3.0, 0, 10.0]), "joint", {"sites": ["peg0", "pocket0"]}, 1.0)],
                 5: [graph.Candidate(5, 4, np.eye(3), np.zeros(3), "joint", {"sites": ["peg1", "pocket1"]}, 1.0)],
                 4: []}
        kin = lambda c, p: 1 if {c, p} == {4, 5} else 0
        best = graph.select_tree([1], [2, 4, 5], cands, fields, samples, log=lambda *a: None, kin=kin)[0]
        self.assertIn([4, 5], best["units"])
        self.assertEqual(best["named"], 0)

    def test_many_better_raw_poses_do_not_crowd_out_one_the_evidence_bears_out(self):
        # more close-fitting poses on top than the beam holds: the pose between the hosts, borne out by its
        # second interface, must survive the pruning to win the final choice
        host, other, part = box((10, 10, 10)), box((10, 10, 10), origin=(14, 0, 0)), box((4, 10, 10))
        fields = {1: SDF(host, voxel=0.5), 3: SDF(other, voxel=0.5), 2: SDF(part, voxel=0.5)}
        samples = {1: area_samples(host, 800, seed=1), 3: area_samples(other, 800, seed=3),
                   2: area_samples(part, 800, seed=2)}
        between = np.array([10.0, 0, 0])
        n = graph.FOREST_BEAM + graph.PROOF_BEAM + 1
        cands = [graph.Candidate(2, 1, np.eye(3), np.array([0.3 * k, 0, 10.0]), "joint",
                                 {"sites": [f"peg{k}", f"pocket{k}"]}, 1.05) for k in range(n)]
        cands += [graph.Candidate(2, 1, np.eye(3), between, "joint", {"sites": ["pegB", "pocketB"]}, 1.0),
                  graph.Candidate(2, 3, np.eye(3), between, "joint", {"sites": ["pegC", "pocketC"]}, 0.9)]
        best = graph.select_tree([1, 3], [2], {2: cands}, fields, samples, log=lambda *a: None)[0]
        self.assertTrue(np.allclose(best["poses"][2][:3, 3], between))
        self.assertEqual(len(best["agreeing"]), 1)

    def test_a_unit_not_yet_attached_bears_out_its_own_loop(self):
        # 2 beside 4 and 5 on top of 4, off the root: 2's peg also seated in 5 already holds, and still will once
        # the unit attaches, so the beam's reserve counts it; a unit holding a chain does not count
        def at(x, z):
            M = np.eye(4)
            M[:3, 3] = (x, 0, z)
            return M
        joint = lambda c, p, t, k: graph.Candidate(c, p, np.eye(3), np.array(t, float), "joint",
                                                   {"sites": [f"peg{k}", f"pocket{k}"]}, 1.0)
        solid = [joint(2, 4, (4, 0, 0), "A"), joint(5, 4, (0, 0, 10), "B"), joint(2, 5, (4, 0, -10), "L")]
        st = {"units": {-1: {1: np.eye(4)}, 4: {4: at(0, 0), 2: at(4, 0), 5: at(0, 10)}},
              "owner": {1: -1, 4: 4, 2: 4, 5: 4}, "used": frozenset(),
              "edges": [{"child": 2, "parent": 4}, {"child": 5, "parent": 4}]}
        self.assertEqual(graph.borne_out(st, solid), 1)
        self.assertEqual(graph.borne_out(st, solid, root=[1], flex={5}), 0)
        apart = {**st, "units": {-1: {1: np.eye(4)}, 4: {4: at(0, 0), 2: at(4, 0)}, 5: {5: np.eye(4)}},
                 "owner": {1: -1, 4: 4, 2: 4, 5: 5}, "edges": [{"child": 2, "parent": 4}]}
        self.assertEqual(graph.borne_out(apart, solid), 0)                  # 5 not in the unit yet
        # the bound counts the unjoined solid pairs within a unit without posing them: (2, 5) here, none apart
        for state in (st, apart):
            self.assertGreaterEqual(graph.borne_bound(state, graph._solid_pairs(solid)), graph.borne_out(state, solid))
        self.assertEqual(graph.borne_bound(st, graph._solid_pairs(solid)), 1)
        self.assertEqual(graph.borne_bound(apart, graph._solid_pairs(solid)), 0)

    def test_the_bounded_bonus_order_is_the_full_sort(self):
        # read lazily against an upper bound, the states come out exactly as sorting them all by rank plus bonus does
        # (ties in input order, zero bonuses left out), and only as many bonuses are read as the consumer needs
        rng = np.random.default_rng(7)
        for trial in range(200):
            n = int(rng.integers(0, 30))
            states = [{"i": i, "rank": float(rng.integers(0, 5)) * 0.5, "n": int(rng.integers(0, 4))} for i in range(n)]
            for s_ in states:
                s_["bound"] = s_["n"] + int(rng.integers(0, 3)) * (trial % 2)
            rank, value = (lambda s_: s_["rank"]), (lambda s_: 0.25 * s_["n"])
            want = [s_["i"] for s_ in sorted((s_ for s_ in states if value(s_)), key=lambda s_: -(rank(s_) + value(s_)))]
            got = [s_["i"] for s_ in graph.by_bonus(states, rank, lambda s_: 0.25 * s_["bound"], value)]
            self.assertEqual(got, want)
        read = []
        states = [{"rank": float(k), "n": 1} for k in range(100)]
        first = next(graph.by_bonus(states, lambda s_: s_["rank"], lambda s_: 0.25, lambda s_: read.append(s_) or 0.25))
        self.assertEqual(first["rank"], 99.0)
        self.assertLess(len(read), 3)

    def test_evidence_on_a_site_the_tree_fills_or_beyond_an_unhung_chain_is_not_borne_out(self):
        here = np.eye(4)
        here[:3, 3] = (10.0, 0, 0)
        poses = {1: np.eye(4), 3: np.eye(4), 2: here}
        edges = [{"child": 2, "parent": 1}]
        solid = [graph.Candidate(2, 3, np.eye(3), np.array([10.0, 0, 0]), "joint", {"sites": ["peg2", "pocket2"]}, 0.9)]
        self.assertEqual(graph.agreeing(poses, edges, solid), [(2, 3)])
        # the peg the tree already seats elsewhere is no second interface
        self.assertEqual(graph.agreeing(poses, edges, solid, used={(2, "peg2")}), [])
        # a part hanging on a chain (or beyond one) is not where it ends up until the chain hangs
        self.assertEqual(graph.agreeing(poses, edges, solid, root=[1, 3], flex={2}), [])
        self.assertEqual(graph.agreeing(poses, edges, solid, root=[1, 3], flex={5}), [(2, 3)])

    def test_the_face_a_part_lies_on_in_the_plate_layout_is_its_print_face(self):
        part = box((10, 10, 4))
        faces = graph.flat_faces(part)
        down = [i for i, f in enumerate(faces) if f["normal"][2] < -0.99]
        self.assertEqual(graph.print_faces(part, faces, np.eye(4)), down)       # laid as stored: its bottom
        flip = np.diag([1.0, -1.0, -1.0, 1.0])                                     # laid upside down on the plate
        up = [i for i, f in enumerate(faces) if f["normal"][2] > 0.99]
        self.assertEqual(graph.print_faces(part, faces, flip), up)

    def test_evidence_is_borne_out_where_the_part_is_not_where_its_frame_origin_is(self):
        # a part 100 mm from its frame origin, turned 4 degrees about that origin: the origins agree, the part
        # itself has moved about 7 mm off the interface
        turned = np.eye(4)
        turned[:3, :3] = graph._about(np.array([0.0, 0, 1]), np.radians(4.0))
        poses = {1: np.eye(4), 3: np.eye(4), 2: turned}
        solid = [graph.Candidate(2, 3, np.eye(3), np.zeros(3), "joint", {"sites": ["peg2", "pocket2"]}, 0.9)]
        self.assertEqual(graph.agreeing(poses, [], solid), [(2, 3)])
        self.assertEqual(graph.agreeing(poses, [], solid, centres={2: np.array([100.0, 0, 0])}), [])

    def test_the_print_face_height_is_measured_on_the_plate(self):
        # the plate layout stretches the part twice over in height: 0.2 mm in the part is 0.4 mm on the plate
        part = box((10, 10, 4))
        step = box((10, 5, 0.2), (0, 0, -0.2))
        both = graph.Mesh(np.vstack([part.vertices, step.vertices]), np.vstack([part.faces, step.faces + len(part.vertices)]))
        faces = graph.flat_faces(both)
        to_part = np.diag([1.0, 1.0, 0.5, 1.0])
        lowest = [i for i, f in enumerate(faces) if f["normal"][2] < -0.99 and f["centre"][2] < -0.1]
        self.assertEqual(graph.print_faces(both, faces, to_part), lowest)
        self.assertEqual(len(graph.print_faces(both, faces, np.eye(4))), 2)        # unstretched, both are

    def test_a_sheared_plate_layout_still_finds_the_face_on_the_bed(self):
        # a scaled or sheared part keeps its faces on the bed as planes: the bed's normal maps by the inverse
        # transpose (here x grows with height: the bottom stays flat, the bed direction itself would tilt 45 degrees)
        part = box((10, 10, 4))
        faces = graph.flat_faces(part)
        down = [i for i, f in enumerate(faces) if f["normal"][2] < -0.99]
        shear = np.eye(4)
        shear[0, 2] = 1.0
        self.assertEqual(graph.print_faces(part, faces, shear), down)

    def test_the_print_bed_low_point_is_read_on_the_material_left_after_cutters(self):
        # a thin step under the part, all but cut away by a negative part: the face on the bed is the part's bottom
        part, step = box((10, 10, 4)), box((10, 5, 0.5), (0, 0, -0.5))
        cut = box((12, 7, 0.55), (-1, -1, -0.6))
        both = graph.Mesh(np.vstack([part.vertices, step.vertices]),
                          np.vstack([part.faces, step.faces + len(part.vertices)]))
        faces = graph.flat_faces(both, [cut])
        material = graph.material_extent(both, [cut], graph.boundary_samples(both, [cut], 1500, seed=1))
        bottom = [i for i, f in enumerate(faces) if f["normal"][2] < -0.99]
        self.assertEqual(graph.print_faces(both, faces, np.eye(4), material), bottom)
        self.assertEqual(graph.print_faces(both, faces, np.eye(4)), [])     # the cut-away vertices set it otherwise
        # a small nub under an uncut part, too small for a flat face and easily missed by samples, still sets it
        nub = box((1, 1, 1), (2, 2, -1))
        nubbed = graph.Mesh(np.vstack([part.vertices, nub.vertices]), np.vstack([part.faces, nub.faces + 8]))
        self.assertIsNone(graph.material_extent(nubbed, [], graph.boundary_samples(nubbed, [], 1500, seed=1)))
        self.assertEqual(graph.print_faces(nubbed, graph.flat_faces(nubbed), np.eye(4)), [])
        # a spike under the part with its tip sliced off: its new end, not any vertex or sample, sets the low point
        spike = box((1, 1, 2), (2, 2, -2))
        spiked = graph.Mesh(np.vstack([part.vertices, spike.vertices]), np.vstack([part.faces, spike.faces + 8]))
        tip = box((3, 3, 2), (1, 1, -3))
        extent = graph.material_extent(spiked, [tip], graph.boundary_samples(spiked, [tip], 20, seed=1))
        self.assertAlmostEqual(float(extent[:, 2].min()), -1.0, places=2)
        self.assertEqual(graph.print_faces(spiked, graph.flat_faces(spiked, [tip]), np.eye(4), extent), [])
        # two cutters taking both ends of the spike's edges leave a band of it between them, no vertex surviving
        ends = [box((3, 3, 1.2), (1, 1, -2.6)), box((3, 3, 1.5), (1, 1, -0.9))]
        extent = graph.material_extent(spiked, ends, graph.boundary_samples(spiked, ends, 20, seed=1))
        self.assertAlmostEqual(float(extent[:, 2].min()), -1.4, places=2)
        # a band narrower than an eighth of a long edge, off every eighth, is still read (no samples to help)
        long_ = box((1, 1, 8), (2, 2, -8))
        longer = graph.Mesh(np.vstack([part.vertices, long_.vertices]), np.vstack([part.faces, long_.faces + 8]))
        ends = [box((3, 3, 3.55), (1, 1, -9)), box((3, 3, 4.65), (1, 1, -5.15))]
        extent = graph.material_extent(longer, ends, np.zeros((0, 3)))
        self.assertAlmostEqual(float(extent[:, 2].min()), -5.45, places=2)
        # read in batches as small as one edge, the same points come back
        from p3d.mesh import inside
        built = []
        real = inside.InsideTester.__init__
        def counting(self, *a, **k):
            built.append(1)
            real(self, *a, **k)
        with patch.object(graph, "EXTENT_BATCH", 1), patch.object(inside.InsideTester, "__init__", counting):
            np.testing.assert_allclose(graph.material_extent(longer, ends, np.zeros((0, 3))), extent)
        self.assertLessEqual(len(built), len(ends))      # each cutter's tester built once, not per batch or halving
        # a cutter taking part of the bottom face leaves the rest of it on the bed
        notch = box((3, 3, 1), (-1, -1, -0.5))
        faces = graph.flat_faces(part, [notch])
        extent = graph.material_extent(part, [notch], graph.boundary_samples(part, [notch], 1500, seed=1))
        self.assertEqual(graph.print_faces(part, faces, np.eye(4), extent),
                         [i for i, f in enumerate(faces) if f["normal"][2] < -0.99])

    def test_a_cut_on_the_print_faces_outscores_the_same_fit_elsewhere(self):
        host, part = box((10, 10, 10)), box((10, 10, 4))
        fields = {1: SDF(host, voxel=0.5), 2: SDF(part, voxel=0.5)}
        samples = {1: area_samples(host, 800, seed=1), 2: area_samples(part, 800, seed=2)}
        faces = {1: graph.flat_faces(host), 2: graph.flat_faces(part)}
        shapes = {1: graph.descriptor(host), 2: graph.descriptor(part)}
        plain = graph.cut_candidates(2, [1], faces, fields, samples, shapes)
        for o in (1, 2):
            for i in graph.print_faces(host if o == 1 else part, faces[o], np.eye(4)):
                faces[o][i]["printed"] = True
        hinted = graph.cut_candidates(2, [1], faces, fields, samples, shapes)
        best = max(hinted, key=lambda c: c.score)
        # both bottoms: two pieces of a cut each laid on its cut face
        self.assertEqual(best.evidence["print_face"], [True, True])
        self.assertAlmostEqual(best.score - max(c.score for c in plain if c.evidence["sites"] == best.evidence["sites"]
                                                and np.allclose(c.t, best.t)), 2 * graph.PRINT_FACE_WEIGHT, places=6)

    def test_many_bare_cuts_do_not_crowd_a_solid_joint_out_of_the_beam(self):
        # more high-scoring flat-face poses than the beam holds: the lower-scoring joint must survive to the end
        host, part = box((10, 10, 10)), box((10, 10, 4))
        fields = {1: SDF(host, voxel=0.5), 2: SDF(part, voxel=0.5)}
        samples = {1: area_samples(host, 800, seed=1), 2: area_samples(part, 800, seed=2)}
        cuts = [graph.Candidate(2, 1, np.eye(3), np.array([0.5 * k, 0, 10.0]), "cut",
                                {"sites": ["face0", "face1"], "connector": False}, 1.6 - 0.01 * k)
                for k in range(graph.FOREST_BEAM + 3)]
        beside = np.array([10.0, 0, 0])
        joint = graph.Candidate(2, 1, np.eye(3), beside, "joint", {"sites": ["peg0", "pocket0"]}, 0.9)
        best = graph.select_tree([1], [2], {2: cuts + [joint]}, fields, samples, log=lambda *a: None)[0]
        self.assertEqual([e["source"] for e in best["edges"]], ["joint"])
        self.assertTrue(np.allclose(best["poses"][2][:3, 3], beside))

    def test_a_saved_edge_is_checked_against_its_own_parent(self):
        host, sunk = box((10, 10, 10)), box((4, 4, 4), origin=(3, 3, 3))  # the saved pose buries it in the host
        fields = {1: SDF(host, voxel=0.5), 2: SDF(sunk, voxel=0.5)}
        samples = {1: area_samples(host, 800, seed=1), 2: area_samples(sunk, 800, seed=2)}
        cand = graph.Candidate(2, 1, np.eye(3), np.zeros(3), "saved", {"sites": None}, 1.0)
        best = graph.select_tree([1], [2], {2: [cand]}, fields, samples, log=lambda *a: None)[0]
        self.assertNotIn(2, best["poses"])
        self.assertTrue(any("part 2 would be" in r["why"] for rows in best["rejected"].values() for r in rows))

    def test_a_face_one_seat_stands_on_is_not_offered_to_another(self):
        # part 2's seat also stands on the host's face 4: part 3's cut onto that face cannot take it too
        host, a, b = box((40, 10, 10)), box((5, 5, 5)), box((5, 5, 5))
        fields = {1: SDF(host, voxel=0.5), 2: SDF(a, voxel=0.5), 3: SDF(b, voxel=0.5)}
        samples = {1: area_samples(host, 800, seed=1), 2: area_samples(a, 800, seed=2), 3: area_samples(b, 800, seed=3)}

        def tree(more):
            seat = graph.Candidate(2, 1, np.eye(3), np.array([0, 0, 10.0]), "cut",
                                   {"sites": ["face0", "face1"], "more_sites": more, "faces_met": [[1, 4]]}, 2.0)
            cut = graph.Candidate(3, 1, np.eye(3), np.array([30, 0, 10.0]), "cut",
                                  {"sites": ["face0", "face4"], "connector": True}, 1.5)
            return graph.select_tree([1], [2, 3], {2: [seat], 3: [cut]}, fields, samples, log=lambda *a: None)[0]
        self.assertEqual(sorted(e["child"] for e in tree([])["edges"]), [2, 3])
        best = tree([["face1", "face4"]])
        self.assertEqual([e["child"] for e in best["edges"]], [2])
        self.assertTrue(any("already used" in r["why"] for rows in best["rejected"].values() for r in rows))

    def test_a_second_face_must_overlap_its_partner_to_count_as_met(self):
        # two long narrow faces side by side, 2 mm apart: opposed, in one plane, centres close, same size, but
        # disjoint; the same faces on top of each other do meet
        def bottom(m):
            return [f for f in graph.flat_faces(m) if f["normal"][2] < -0.9]

        def top(m):
            return [f for f in graph.flat_faces(m) if f["normal"][2] > 0.9]
        child = bottom(box((100, 1, 5), origin=(0, 0, 10)))
        beside, under = top(box((100, 1, 10), origin=(0, 2, 0))), top(box((100, 1, 10)))
        self.assertEqual(graph._faces_met(child, beside, -1, -1, np.eye(3), np.zeros(3)), [])
        self.assertEqual(graph._faces_met(child, under, -1, -1, np.eye(3), np.zeros(3)), [[0, 0]])
        self.assertEqual(graph._faces_met(child, under, -1, -1, np.eye(3), np.zeros(3), offered=lambda m: False), [])

    def test_a_seat_spin_near_the_first_fit_is_still_tried(self):
        # a round face fits at any spin, so the spin a further foot asks for is refined from there, however close
        # to the first fit it lies
        a = np.radians(np.arange(0, 360, 360 / 96))
        disc = prism(np.c_[np.cos(a), np.sin(a)] * 10.0, 0, 5)
        face = next(f for f in graph.flat_faces(disc) if f["normal"][2] < -0.9)
        search = graph.OutlineSearch(face, face)
        first = np.arctan2(search.best()[1][1, 0], search.best()[1][0, 0])
        want = first + np.radians(10)
        got = [np.arctan2(R[1, 0], R[0, 0]) for _, R, _ in search.alternatives([want])]
        self.assertTrue(any(graph._angle_gap(g, want) < np.radians(3) for g in got))

    def test_outline_starts_refined_in_batches_fit_as_one_batch(self):
        # many starts on a detailed face are refined a batch at a time (OUTLINE_BATCH points), each batch fitting
        # as the whole would
        a = np.radians(np.arange(0, 360, 360 / 96))
        oval = prism(np.c_[np.cos(a) * 14.0, np.sin(a) * 8.0], 0, 5)
        face = next(f for f in graph.flat_faces(oval) if f["normal"][2] < -0.9)
        search = graph.OutlineSearch(face, face)
        starts = np.radians(np.arange(0, 360, 15))
        whole = search.refine_many(starts)
        with patch.object(graph, "OUTLINE_BATCH", 3 * len(search.B)):
            parts = search.refine_many(starts)
        self.assertEqual(len(parts), len(whole))
        for (d1, R1, t1), (d2, R2, t2) in zip(whole, parts):
            self.assertAlmostEqual(d1, d2, places=9)
            np.testing.assert_allclose(R1, R2, atol=1e-9)
            np.testing.assert_allclose(t1, t2, atol=1e-9)

    def test_a_cut_keeps_its_own_fit_when_a_spin_meeting_more_faces_collides(self):
        # a block in a tray: a pose that seems to meet a further face but drives the block into the rim is
        # dropped, and the block's own fit on the floor is still offered
        from p3d.mesh.model import Mesh
        tray = Mesh.concatenate([box((10, 10, 10)), box((6, 22, 20), origin=(-6, -6, 0)),
                                 box((6, 22, 20), origin=(10, -6, 0)), box((10, 6, 20), origin=(0, -6, 0)),
                                 box((10, 6, 20), origin=(0, 10, 0))])
        block = box((10, 10, 5))
        meshes = {1: tray, 2: block}
        fields = {o: graph._field(m) for o, m in meshes.items()}
        samples = {o: graph.boundary_samples(m, [], 1500, seed=21) for o, m in meshes.items()}
        shapes = graph.shape_descriptors(meshes, fields, {1: [], 2: []})
        faces = {o: graph.flat_faces(m) for o, m in meshes.items()}
        home = np.array([5.0, 5.0, 12.5])

        def met(child_faces, parent_faces, i, j, R, t, offered=None, tab=None):
            return [] if np.linalg.norm(R @ [5.0, 5.0, 2.5] + t - home) < 0.5 else [[0, 0]]

        def shifted(self, starts=()):
            return [(0.0, self.best()[1], self.best()[2] + np.array([5.0, 0.0]))]
        with patch.object(graph, "_faces_met", met), patch.object(graph.OutlineSearch, "alternatives", shifted):
            cands = graph.cut_candidates(2, [1], faces, fields, samples, shapes)
        self.assertTrue(any(np.linalg.norm(x.R @ [5.0, 5.0, 2.5] + x.t - home) < 0.5 for x in cands))

    def test_a_seat_spin_that_collides_leaves_the_next_spin_to_the_tree(self):
        # a block with an arm, seated on a square pillar: every quarter turn fits the pillar alike, but a wall
        # beside the pillar takes the arm's best spin; the tree takes another spin of the same seat
        from p3d.mesh.model import Mesh
        pillar, wall = box((10, 10, 10)), box((8, 20, 15), origin=(12, -5, 0))
        block = Mesh.concatenate([box((10, 10, 5)), box((6, 2, 2), origin=(10, 4, 1.5))])
        meshes = {1: pillar, 3: wall, 2: block}
        fields = {o: graph._field(m) for o, m in meshes.items()}
        samples = {o: graph.boundary_samples(m, [], 1500, seed=21) for o, m in meshes.items()}
        shapes = graph.shape_descriptors(meshes, fields, {o: [] for o in meshes})
        faces = {o: graph.flat_faces(m) for o, m in meshes.items()}
        on_top = [x for x in graph.cut_candidates(2, [1], faces, fields, samples, shapes)
                  if abs((x.R @ [5.0, 5.0, 0.0] + x.t)[2] - 10) < 0.5 and abs((x.R @ [0, 0, 1.0])[2] - 1) < 1e-3]
        self.assertGreater(len(on_top), 1)
        self.assertEqual(len({tuple(x.evidence["sites"]) for x in on_top}), 1)     # one face pair, several spins
        best = graph.select_tree([1, 3], [2], {2: on_top}, fields, samples, log=lambda *a: None)[0]
        self.assertIn(2, best["poses"])
        self.assertLess((best["poses"][2] @ [13.0, 5.0, 2.5, 1.0])[0], 12)         # the arm clear of the wall

    def test_the_spin_whose_connectors_meet_is_kept_before_the_cap(self):
        # a square seat fits alike at every quarter turn; only the turn that puts the arm over -y lines the dowel
        # holes up (stood in for by ``_connectors_meet``). With one spin kept, that one is it
        from p3d.mesh.model import Mesh
        pillar = box((10, 10, 10))
        block = Mesh.concatenate([box((10, 10, 5)), box((6, 2, 2), origin=(10, 4, 1.5))])
        meshes = {1: pillar, 2: block}
        fields = {o: graph._field(m) for o, m in meshes.items()}
        samples = {o: graph.boundary_samples(m, [], 1500, seed=21) for o, m in meshes.items()}
        shapes = graph.shape_descriptors(meshes, fields, {o: [] for o in meshes})
        faces = {o: graph.flat_faces(m) for o, m in meshes.items()}
        arm = np.array([13.0, 5.0, 2.5])

        def aligned(fc, child, fp, parent, R, t):
            return bool((R @ arm + t)[1] < 0)

        def on_top(cands):
            return [x for x in cands if abs((x.R @ [5.0, 5.0, 0.0] + x.t)[2] - 10) < 0.5
                    and abs((x.R @ [0, 0, 1.0])[2] - 1) < 1e-3]
        with patch.object(graph, "_connectors_meet", aligned), using(DEFAULT.with_changes(cuts={"seat_spins_keep": 1})):
            top = on_top(graph.cut_candidates(2, [1], faces, fields, samples, shapes, features=lambda o: None))
        self.assertEqual(len(top), 1)
        self.assertTrue(top[0].evidence["connector"])
        self.assertLess((top[0].R @ arm + top[0].t)[1], 0)

    def test_a_round_base_turns_until_its_tab_meets_the_wall(self):
        # a round base on a round pedestal fits at any spin; its tab's side face, facing sideways, sets the spin
        # that puts it against the wall
        from p3d.mesh.model import Mesh
        a = np.radians(np.arange(0, 360, 360 / 96))
        ring = np.c_[np.cos(a), np.sin(a)]
        pedestal = Mesh.concatenate([prism(ring * 10.5, 0, 10), box((4, 10, 4.5), origin=(16, -5, 10.5))])
        base = Mesh.concatenate([prism(ring * 10.0, 0, 5), box((6, 10, 4.5), origin=(10, -5, 0.5))])
        c_, s_ = np.cos(np.radians(100)), np.sin(np.radians(100))
        turn = np.array([[c_, -s_, 0, 0], [s_, c_, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        meshes = {1: pedestal, 2: base.copy().apply_transform(turn)}
        fields = {o: graph._field(m) for o, m in meshes.items()}
        samples = {o: graph.boundary_samples(m, [], 1500, seed=21) for o, m in meshes.items()}
        shapes = graph.shape_descriptors(meshes, fields, {1: [], 2: []})
        faces = {o: graph.flat_faces(m) for o, m in meshes.items()}
        want = np.array([13.0, 0.0, 12.75])                                 # the tab's centre against the wall
        tab = turn[:3, :3] @ [13.0, 0.0, 2.75]
        cands = graph.cut_candidates(2, [1], faces, fields, samples, shapes)
        self.assertTrue(any(x.evidence["faces_met"] and np.linalg.norm(x.R @ tab + x.t - want) < 1.0 for x in cands))
        # the spin comes from the tab's side face itself, not from a lucky outline fit
        i = next(k for k, f in enumerate(faces[2]) if f["normal"][2] < -0.9 and f["area"] > 200)
        j = next(k for k, f in enumerate(faces[1]) if f["normal"][2] > 0.9 and f["area"] > 200)
        search = graph.OutlineSearch(faces[1][j], faces[2][i])
        _, R2, t2 = search.best()
        spins = graph._seat_spins(faces[2][i], faces[1][j], faces[2], faces[1], i, j, R2, t2)
        landed = [graph.face_to_face(faces[2][i], faces[1][j], *search.refine(th)[1:]) for th in spins]
        self.assertTrue(any(np.linalg.norm(R @ tab + t - want) < 1.0 for R, t in landed))

    def test_a_cut_whose_child_would_swallow_its_parent_is_not_offered(self):
        # the pad's face fits the cube's top, but the block under the pad would then enclose the cube: the
        # child's surface stays outside the parent, the parent's lies inside the child
        from p3d.mesh.model import Mesh
        cube = box((10, 10, 10))
        pad = Mesh.concatenate([box((10, 10, 10)), box((30, 30, 12), origin=(-10, -10, -12))])
        meshes = {1: cube, 2: pad}
        fields = {o: graph._field(m) for o, m in meshes.items()}
        samples = {o: graph.boundary_samples(m, [], 1500, seed=21) for o, m in meshes.items()}
        shapes = graph.shape_descriptors(meshes, fields, {1: [], 2: []})
        faces = {o: graph.flat_faces(m) for o, m in meshes.items()}
        cands = graph.cut_candidates(2, [1], faces, fields, samples, shapes)
        self.assertTrue(cands)                                              # other faces still pair
        self.assertFalse(any(np.linalg.norm(x.R @ [5.0, 5.0, -6.0] + x.t - [5.0, 5.0, 4.0]) < 1.0 for x in cands))

    def test_a_spare_imported_as_a_file_of_its_own_is_marked_shipped_alone(self):
        files = {1: "Fixture.stl", 2: "Plain Mug.stl", 3: "Fixture.stl", 4: "Cup.stl", 5: "Cup.stl"}
        spares = {2: {"variant_of": 1}, 3: {"variant_of": 1}, 4: {"variant_of": 1}, 6: {"variant_of": 1},
                  7: {"variant_of": 8}}
        files[7] = "Plain Cup.stl"                             # its twin (8) is named for no file
        graph.shipped_alone(spares, files, {1: None, 5: None, 8: None})
        self.assertEqual(spares[2], {"variant_of": 1, "own_file": "Plain Mug.stl"})
        self.assertNotIn("own_file", spares[3])              # the twin's own file
        self.assertNotIn("own_file", spares[4])              # its file gives a placed part (5)
        self.assertNotIn("own_file", spares[6])              # its name names no file
        self.assertNotIn("own_file", spares[7])              # nor does its twin's: the files may be one

    def test_an_unattached_twin_whose_every_seat_collides_and_best_sinks_into_its_placed_twin_is_a_spare(self):
        # a second mug, alike in shape: its strongest seat sinks into the placed mug (1) and no seat fits, so it is
        # left out as that mug's variant. One whose strongest seat sinks into another part (the box, 4), or that
        # still has a seat that fits once the tree is chosen, is just unattached. A seat whose connector the placed
        # tree uses does not fit; one used only inside a discarded sub-assembly still does
        meshes = {1: tripod(), 2: tripod(), 3: tripod(), 4: box((30, 30, 30)), 5: tripod()}
        fields = {o: graph._field(m) for o, m in meshes.items()}
        samples = {o: area_samples(m, 800, seed=o) for o, m in meshes.items()}
        shapes = graph.shape_descriptors(meshes, fields, {o: [] for o in meshes})
        at = lambda o, parent, xyz, score, sites=None: graph.Candidate(o, parent, np.eye(3), np.array(xyz, float),
                                                                     "contact", {"sites": sites}, score)
        cand = {2: [at(2, 1, (2, 1, 1), 1.0), at(2, 4, (2, 2, 2), 0.5)],         # into the mug, into the box
                3: [at(3, 1, (2, 1, 1), 0.5), at(3, 4, (2, 2, 2), 1.0)],         # strongest into the box
                5: [at(5, 1, (2, 1, 1), 1.0), at(5, 4, (0, 60, 0), 0.3, [None, 3])]}  # a lesser seat fits
        moved = np.eye(4)
        moved[:3, 3] = (100, 0, 0)
        best = {"poses": {1: np.eye(4), 4: moved}, "edges": [], "used": frozenset({(4, 3)})}
        self.assertEqual(graph.spare_variants([2, 3, 5], best, cand, shapes, fields, samples), {2: {"variant_of": 1}})
        best["edges"] = [{"child": 4, "parent": 1, "evidence": {"sites": [3, 0]}}]
        self.assertEqual(graph.spare_variants([2, 3, 5], best, cand, shapes, fields, samples),
                         {2: {"variant_of": 1}, 5: {"variant_of": 1}})

    def test_a_spare_variant_shares_its_twins_surface_not_just_its_size_and_spreads(self):
        # an L of two blocks and a single block of about the same volume, area and spreads are alike by descriptor
        # but share little surface once centred; two copies of one shape, one turned, share all of it
        from p3d.mesh.model import Mesh
        turned = tripod().copy()
        turned.apply_transform(np.array([[0, -1, 0, 5], [1, 0, 0, 7], [0, 0, 1, -3], [0, 0, 0, 1]], float))
        L = Mesh.concatenate([box((20, 10, 10)), box((10, 10, 10), origin=(0, 10, 0))])
        meshes = {1: tripod(), 2: turned, 3: L, 4: box((16, 14, 10))}
        fields = {o: graph._field(m) for o, m in meshes.items()}
        samples = {o: area_samples(m, 1500, seed=o) for o, m in meshes.items()}
        self.assertGreater(graph._same_shape(2, 1, samples, fields), graph.SPARE_SHARE)
        self.assertLess(graph._same_shape(4, 3, samples, fields), graph.SPARE_SHARE)

    def test_a_spare_twin_of_a_near_isotropic_shape_is_found_however_it_is_turned(self):
        # a cube's principal axes are sampling noise: turned 45 degrees (or anyhow) its copy is still found to share
        # all its surface
        from scipy.spatial.transform import Rotation
        for turn in ([0, 0, np.pi / 4], [0.3, 0.5, 0.7]):
            M = np.eye(4)
            M[:3, :3], M[:3, 3] = Rotation.from_rotvec(turn).as_matrix(), (5, 7, -3)
            meshes = {1: box((20, 20, 20)), 2: box((20, 20, 20)).apply_transform(M)}
            fields = {o: graph._field(m) for o, m in meshes.items()}
            samples = {o: area_samples(m, 1500, seed=o) for o, m in meshes.items()}
            self.assertGreater(graph._same_shape(2, 1, samples, fields), graph.SPARE_SHARE)

    def test_a_part_tied_to_nothing_rests_only_where_it_fits_clearly_best(self):
        # a fly's wing rests about as well on the head as on the mug: no clearly best place, so it is left loose;
        # a part that fits one surface far better than any other, or has only one part to rest on, rests there
        rest = lambda parent, score: graph.Candidate(7, parent, np.eye(3), np.zeros(3), "contact", {}, score)
        self.assertIsNone(graph.distinct_rest([rest(1, 1.2), rest(1, 1.0), rest(2, 1.1)]))
        self.assertEqual(graph.distinct_rest([rest(1, 1.6), rest(2, 1.1), rest(2, 1.2)]), 1)
        self.assertEqual(graph.distinct_rest([rest(3, 0.9), rest(3, 0.8)]), 3)
        self.assertIsNone(graph.distinct_rest([]))

    def test_joint_candidates_from_the_cache_are_rebound_to_the_parts_asked_for(self):
        cached = [graph.Candidate(70, 80, np.eye(3), np.zeros(3), "joint", {"sites": ["peg0", "pocket0"]}, 1.0)]
        rebound = [graph.replace(x, child=3, parent=1, evidence=dict(x.evidence)) for x in cached]
        self.assertEqual((rebound[0].child, rebound[0].parent), (3, 1))
        self.assertEqual((cached[0].child, cached[0].parent), (70, 80))


if __name__ == "__main__":
    unittest.main()


def _chain(links=5, link=6.0, gap=0.5, origin=(0.0, 0.0, 0.0)):
    """A chain along -Z from ``origin``: separate link boxes (2 x 2 x link mm) with small gaps between them."""
    from p3d.mesh.model import Mesh
    x, y, z = origin
    return Mesh.concatenate([box((2, 2, link), origin=(x - 1, y - 1, z - (k + 1) * link - k * gap))
                             for k in range(links)])


class RodTests(unittest.TestCase):
    def setUp(self):
        self.handle = box((4, 4, 4), origin=(-2, -2, 0))             # bottom face at z = 0
        self.rod = _chain(origin=(0, 0, -0.8))                        # 32 mm long, 0.8 mm below the handle
        self.weight = box((6, 6, 6), origin=(-3, -3, -39.6))          # top face 0.8 mm below the rod
        meshes = {1: self.handle, 2: self.rod, 3: self.weight}
        self.fields = {o: SDF(m, voxel=0.25) for o, m in meshes.items()}
        self.samples = {o: graph.boundary_samples(m, (), 1500, seed=o) for o, m in meshes.items()}

    def test_a_chain_of_separate_links_is_a_flexible_rod(self):
        c, axis, length = graph.rod_axis(self.samples[2])
        self.assertAlmostEqual(abs(axis[2]), 1.0, places=2)
        self.assertAlmostEqual(length, 32.0, delta=0.5)
        self.assertTrue(graph.flexible(self.rod))
        self.assertIsNone(graph.rod_axis(self.samples[3]))           # a cube is not a rod
        self.assertFalse(graph.flexible(self.handle))

    def test_a_rod_spans_the_gap_between_two_parts_of_one_frame(self):
        moved = {**self.samples, 2: (self.samples[2][0] + [20.0, 5.0, 0.0], self.samples[2][1])}   # stored elsewhere
        cands = graph.rod_candidates([2], [[1, 3]], self.fields, moved)
        pairs = {(c.child, c.parent) for c in cands}
        self.assertEqual(pairs, {(2, 1), (1, 2), (2, 3), (3, 2)})
        rod_on_handle = next(c for c in cands if (c.child, c.parent) == (2, 1))
        self.assertLessEqual(max(rod_on_handle.evidence["end_gaps_mm"]), graph.ROD_REACH)
        placed = moved[2][0] @ rod_on_handle.R.T + rod_on_handle.t
        np.testing.assert_allclose(placed.mean(0)[:2], [0.0, 0.0], atol=0.3)   # along the span, back in line

    def test_a_gap_the_rod_cannot_reach_gives_no_candidate(self):
        far = box((6, 6, 6), origin=(-3, -3, -50))
        fields = {**self.fields, 3: SDF(far, voxel=0.25)}
        samples = {**self.samples, 3: graph.boundary_samples(far, (), 1500, seed=3)}
        self.assertEqual(graph.rod_candidates([2], [[1, 3]], fields, samples), [])

    def test_parts_beyond_a_flexible_rod_move_together(self):
        edges = [{"child": 2, "parent": 1}, {"child": 3, "parent": 2}]
        adj = graph._unit_edges(edges, {1: None, 2: None, 3: None})
        group = graph._hang_groups(adj, {2}, anchor=1)
        self.assertEqual(group[2], group[3])                 # the chain and its weight turn together ...
        self.assertNotEqual(group[1], group[2])              # ... about the handle
        group = graph._hang_groups(adj, {2})                 # not on the root yet: which end pivots is open
        self.assertEqual(len({group[1], group[2], group[3]}), 3)
        self.assertEqual(len(set(graph._hang_groups(adj, set(), anchor=1).values())), 1)

    def test_a_chain_hangs_down_and_rests_above_the_floor(self):
        # a post standing on the floor (z = -30) with the handle on an arm at its side; the chain and its weight
        # stick out sideways (stored that way) and are too long to hang straight down
        post = box((6, 6, 50), origin=(-30, -3, -30))
        handle_M, side = np.eye(4), np.eye(4)
        side[:3, :3] = graph._about(np.array([0.0, 1.0, 0.0]), np.pi / 2)       # chain pointing along +X / -X
        fields = {**self.fields, 0: SDF(post, voxel=0.5)}
        samples = {**self.samples, 0: graph.boundary_samples(post, (), 1500, seed=9)}
        state = {"poses": {0: np.eye(4), 1: handle_M, 2: side, 3: side},
                 "edges": [{"child": 1, "parent": 0}, {"child": 2, "parent": 1}, {"child": 3, "parent": 2}]}
        before = graph._posed(samples[3], state["poses"][3])[0].mean(0)
        done = graph.hang(state, [0], {2}, fields, samples, log=lambda *a: None)
        self.assertEqual(done[0]["hanging"], [2, 3])
        after = [graph._posed(samples[o], state["poses"][o])[0] for o in (2, 3)]
        self.assertGreaterEqual(min(float(p[:, 2].min()) for p in after), -30 - graph.FLOOR_TOL)
        self.assertLess(after[1].mean(0)[2], before[2] - 5)             # it swung down ...
        self.assertGreater(after[1].mean(0)[2], -30)                    # ... to the floor, not through it
        for o, p in zip((2, 3), after):                                 # and clear of the post
            self.assertFalse(graph._collides((p, samples[o][1]),
                                             [(fields[0], np.eye(4))])[0])


class ContactTests(unittest.TestCase):
    def test_a_loose_plate_rests_flat_on_the_root(self):
        block, plate = box((20, 20, 20)), box((10, 10, 2), origin=(60, 60, 60))
        W = {1: block, 2: plate}
        fields = {o: SDF(m, voxel=0.5) for o, m in W.items()}
        samples = {o: graph.boundary_samples(m, (), 1500, seed=o) for o, m in W.items()}
        cands = graph.contact_candidates(2, [1], W, fields, samples)
        self.assertTrue(cands)
        best = cands[0]
        self.assertEqual((best.source, best.parent), ("contact", 1))
        self.assertGreater(best.evidence["contact_share"], 0.3)        # a whole face lies on the block
        self.assertLess(best.evidence["penetrating"], 0.01)
        np.testing.assert_allclose(best.R, np.eye(3))                   # stored orientation kept


class TurnKeptTests(unittest.TestCase):
    def test_a_part_every_attachment_turns_keeps_its_cut_faces_and_solid_joints(self):
        def cand(source, turn, score=1.0, **ev):
            return graph.Candidate(2, 1, np.eye(3), np.zeros(3), source, {"layout_turn": turn, **ev}, score)
        kept, peg, cut = cand("joint", 3.0), cand("joint", 120.0), cand("cut", 57.0)
        rest, weak = cand("contact", 90.0), cand("joint", 90.0, 0.5)
        hollow = cand("joint", 90.0, kind="peg-pocket", fill_parent_pocket=0.05)
        self.assertEqual(graph.turn_kept([kept, peg, cut]), [kept])     # a part the layout kept: turned ones go
        # a part the layout turned (an accessory laid flat beside the pegs it fits on): its cut and its
        # solid joint stay; resting contact, a weak joint and a peg filling nothing go
        self.assertEqual(graph.turn_kept([peg, cut, rest, weak, hollow]), [peg, cut])
        self.assertEqual(graph.turn_kept([rest]), [])
        # a candidate whose partner is outside the saved frame says nothing of the turn: it stays, and does
        # not make a part the layout turned read as one it kept
        loose = graph.Candidate(2, 9, np.eye(3), np.zeros(3), "joint", {}, 1.0)
        self.assertEqual(graph.turn_kept([peg, cut, loose]), [peg, cut, loose])
        self.assertTrue(graph.layout_turned([peg, cut, loose]))
        self.assertFalse(graph.layout_turned([kept, loose]))
        self.assertFalse(graph.layout_turned([loose]))

    def test_resting_contact_is_no_sign_that_a_part_kept_its_turn(self):
        # a rest keeps the stored turn by its making: a part whose cut faces all turn it was turned in the layout,
        # however it rests (a hand laid on its wrist to print), and its rests go; with nothing but rests, those
        # keeping its turn stay
        def cand(source, turn, score=1.0):
            return graph.Candidate(2, 1, np.eye(3), np.zeros(3), source, {"layout_turn": turn}, score)
        rest, turned_rest, cut = cand("contact", 0.0), cand("contact", 90.0), cand("cut", 57.0)
        self.assertEqual(graph.turn_kept([rest, cut]), [cut])
        self.assertTrue(graph.layout_turned([rest, cut]))
        self.assertEqual(graph.turn_kept([rest, turned_rest]), [rest])
        self.assertFalse(graph.layout_turned([rest, turned_rest]))

    def test_a_turned_parts_face_fitting_two_places_proves_neither(self):
        def cut(parent, faces, d):
            return graph.Candidate(2, parent, np.eye(3), np.zeros(3), "cut",
                                   {"sites": faces, "outline_distance": d, "one_spin": True}, 1.0)
        x = cut(1, ["face0", "face3"], 0.001)
        same_face_elsewhere = cut(4, ["face0", "face1"], 0.02)
        other_face = cut(4, ["face5", "face1"], 0.001)
        too_loose = cut(1, ["face0", "face7"], graph.CUT_MATCH + 0.01)
        self.assertEqual(graph.face_rivals(x, [x, same_face_elsewhere, other_face, too_loose]), [same_face_elsewhere])
        self.assertEqual(graph.face_rivals(x, [x, other_face, too_loose]), [])
        # a bent face and its planes are one surface, on either side
        alias_elsewhere = cut(4, ["face9", "face1"], 0.02)
        x.evidence["shared_sites"] = [["face9", None], [None, "face8"]]
        self.assertEqual(graph.face_rivals(x, [x, alias_elsewhere]), [alias_elsewhere])
        same_place = cut(1, ["face9", "face8"], 0.02)
        self.assertEqual(graph.face_rivals(x, [x, same_place]), [])


class RestOnFigureTests(unittest.TestCase):
    def setUp(self):
        # the block is placed 100 mm along x from where it was saved; the plate keeps its saved orientation
        self.W = {1: box((20, 20, 20)), 2: box((10, 10, 2), origin=(60, 60, 60))}
        self.fields = {o: SDF(m, voxel=0.5) for o, m in self.W.items()}
        self.samples = {o: graph.boundary_samples(m, (), 1500, seed=o) for o, m in self.W.items()}
        self.T = np.eye(4)
        self.T[0, 3] = 100.0

    def plate_on_block(self, best):
        q = self.samples[2][0] @ best["poses"][2][:3, :3].T + best["poses"][2][:3, 3]
        d = self.fields[1]((q - self.T[:3, 3]) @ self.T[:3, :3])
        return float((np.abs(d) <= 0.3).mean())

    def test_a_part_left_unattached_rests_against_the_figure_where_the_tree_put_it(self):
        best = {"poses": {1: self.T}, "edges": [], "score": 0.0}
        rested = graph.rest_on_figure(best, [2], self.W, self.fields, self.samples)
        self.assertEqual(rested, {2: (1, None)})
        np.testing.assert_allclose(best["poses"][2][:3, :3], np.eye(3))  # its saved orientation kept
        self.assertGreater(self.plate_on_block(best), 0.3)               # a face on the block, at its placed spot
        (e,) = best["edges"]
        self.assertEqual((e["child"], e["parent"], e["source"]), (2, 1, "contact"))
        self.assertTrue(e["evidence"]["rests_on_figure"])
        self.assertAlmostEqual(best["score"], e["score"], places=3)

    def test_a_seat_rivalled_by_another_on_the_same_part_proves_nothing(self):
        # two seats on the block about as good (either of two eye sockets): the rest is taken, its seat not as proof
        seat = {"share": 0.4, "lock": 0.2}

        def cand(t, score):
            return graph.Candidate(2, 1, np.eye(3), np.array(t, float), "contact",
                                   {"kind": "contact", "seated": seat, "sites": ["rest", "rest2"]}, score)
        from unittest import mock
        for rival, proof in ((cand([95.0, -60, -60], 1.9), False), (cand([95.0, -60, -60], 1.0), True)):
            best = {"poses": {1: self.T}, "edges": [], "score": 0.0}
            with mock.patch.object(graph, "contact_candidates", return_value=[cand([105.0, -60, -60], 2.0), rival]), \
                    mock.patch.object(graph, "_collides", return_value=(False, 0.0)):
                graph.rest_on_figure(best, [2], self.W, self.fields, self.samples)
            (e,) = best["edges"]
            self.assertEqual(graph.proven(e), proof)
            self.assertEqual(bool(e["evidence"].get("seat_rivalled")), not proof)

    def test_a_rested_part_leaves_the_units_the_tree_left_out(self):
        best = {"poses": {1: self.T}, "edges": [], "score": 0.0, "units": [[2], [5, 6]]}
        graph.rest_on_figure(best, [2], self.W, self.fields, self.samples)
        self.assertEqual(best["units"], [[5, 6]])

    def test_a_rested_link_splits_the_unit_it_joined(self):
        # the tree's edges reach the root only: a unit's own links come with it (``unit_links``)
        best = {"poses": {1: self.T}, "score": 0.0, "edges": [], "units": [[5, 2, 6, 9], [7, 8]],
                "unit_links": [[5, 2], [6, 2], [9, 6], [8, 7]]}
        graph.rest_on_figure(best, [2], self.W, self.fields, self.samples)
        self.assertEqual(best["units"], [[5], [6, 9], [7, 8]])

    def test_a_hanging_chain_is_neither_moved_nor_rested_on(self):
        turned = np.eye(4)
        a = np.radians(30)
        turned[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
        edge = {"child": 2, "parent": 1, "source": "joint", "score": 0.2, "evidence": {"layout_turn": 30.0}}
        best = {"poses": {1: self.T, 2: turned}, "edges": [edge], "score": 0.2}
        self.assertEqual(graph.rest_on_figure(best, [2], self.W, self.fields, self.samples, fixed={2}), {})
        self.assertIs(best["poses"][2], turned)
        best = {"poses": {1: self.T}, "edges": [], "score": 0.0}           # the block is a chain: nothing to rest on
        self.assertEqual(graph.rest_on_figure(best, [2], self.W, self.fields, self.samples, fixed={1}), {})

    def test_hanging_parts_are_left_out_of_the_height_line(self):
        seen = []
        with patch.object(graph, "layout_heights", lambda best, W, skip=(), **k: seen.append(set(skip))):
            best = {"poses": {1: self.T, 2: np.eye(4)}, "edges": [], "score": 0.0}
            graph.rest_on_figure(best, [], self.W, self.fields, self.samples, fixed={2})
        self.assertEqual(seen, [{2}])

    def test_a_replaced_edge_takes_what_its_names_said_with_it(self):
        turned = np.eye(4)
        a = np.radians(30)
        turned[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
        edge = {"child": 2, "parent": 1, "source": "joint", "score": 0.2, "names": 1, "evidence": {"layout_turn": 30.0}}
        best = {"poses": {1: self.T, 2: turned}, "edges": [edge], "score": 0.2, "named": 1}
        self.assertIn(2, graph.rest_on_figure(best, [2], self.W, self.fields, self.samples))
        self.assertEqual(best["named"], 0)

    def test_leaves_are_moved_in_order_of_what_their_rest_gains(self):
        # a 1.0 rest replacing a 0.9 edge gains less than a 0.95 rest replacing a 0.1 edge
        picked = []

        def cands(c, settled, box, own, samples, keep=None):
            return [graph.Candidate(c, 1, np.eye(3), np.zeros(3), "contact", {"kind": "contact", "sites": ["rest", f"rest{c}"]},
                                    {2: 1.0, 3: 0.95}[c])]
        turned = {2: {"child": 2, "parent": 1, "score": 0.9}, 3: {"child": 3, "parent": 1, "score": 0.1}}
        best = {"poses": {1: self.T, 2: np.eye(4), 3: np.eye(4)}, "score": 1.0,
                "edges": list(turned.values())}
        W = {**self.W, 3: self.W[2]}
        with patch.object(graph, "contact_candidates", cands), \
                patch.object(graph, "_collides", lambda *a, **k: (picked and picked[-1] != "x", 0.0)), \
                patch.object(graph, "_sinks", lambda *a, **k: False):     # both leaves stand where the other does
            rested = graph._rest_pass(best, [], turned, W, {**self.fields, 3: self.fields[2]},
                                      {**self.samples, 3: self.samples[2]}, False)
        self.assertEqual(list(rested)[0], 3)

    def test_a_leaf_turned_out_of_its_saved_orientation_rests_only_when_the_rest_scores_more(self):
        turned = np.eye(4)
        a = np.radians(30)
        turned[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
        for held, moved in ((0.2, True), (5.0, False)):
            edge = {"child": 2, "parent": 1, "source": "joint", "score": held, "evidence": {"layout_turn": 30.0}}
            best = {"poses": {1: self.T, 2: turned}, "edges": [edge], "score": held, "agreeing": [(2, 1)]}
            rested = graph.rest_on_figure(best, [2], self.W, self.fields, self.samples)
            self.assertEqual(2 in rested, moved)
            if moved:
                self.assertEqual(rested[2], (1, edge))
                self.assertEqual(best["agreeing"], [])          # what it bore out where it was, it no longer does
                self.assertEqual([e["source"] for e in best["edges"]], ["contact"])
                np.testing.assert_allclose(best["poses"][2][:3, :3], np.eye(3))
            else:
                self.assertEqual(best["edges"], [edge])
                self.assertIs(best["poses"][2], turned)

    def test_a_rest_on_the_figure_is_proof_only_when_seated(self):
        best = {"poses": {1: self.T}, "edges": [], "score": 0.0}
        graph.rest_on_figure(best, [2], self.W, self.fields, self.samples)
        (e,) = best["edges"]
        bare = {**e, "score": 10.0, "evidence": {k: v for k, v in e["evidence"].items() if k != "seated"}}
        self.assertFalse(graph.proven(bare))
        self.assertEqual(graph.weak_edges([bare]), [bare])
        seated = {**bare, "evidence": {**bare["evidence"], "seated": [0.4, 0.2]}}    # held in a seat on the figure
        self.assertTrue(graph.proven(seated))
        self.assertEqual(graph.weak_edges([seated]), [])

    def test_a_witness_of_a_saved_frame_is_not_moved(self):
        turned = np.eye(4)
        turned[:2, :2] = [[0.0, -1.0], [1.0, 0.0]]
        edge = {"child": 2, "parent": 1, "source": "joint", "score": 0.1, "evidence": {"layout_turn": 90.0}}
        frame = {"child": 3, "parent": 1, "source": "saved", "score": 1.0,
                 "evidence": {"kind": "saved layout", "borne_out_by": [[2, 1, "joint", 0.1], [4, 1, "cut", 1.0]]}}
        best = {"poses": {1: self.T, 2: turned}, "edges": [edge, frame], "score": 1.1}
        self.assertEqual(graph.rest_on_figure(best, [2], self.W, self.fields, self.samples), {})

    def test_a_leaf_keeping_its_saved_orientation_is_not_moved(self):
        edge = {"child": 2, "parent": 1, "source": "joint", "score": 0.1, "evidence": {"layout_turn": 2.0}}
        best = {"poses": {1: self.T, 2: np.eye(4)}, "edges": [edge], "score": 0.1}
        self.assertEqual(graph.rest_on_figure(best, [2], self.W, self.fields, self.samples), {})
        self.assertEqual(best["edges"], [edge])

    def test_the_left_out_parts_are_tried_first_only_when_the_best_rest_first_leaves_one_out(self):
        calls = []

        def run(trial, left, turned, W, fields, samples, added_first, height=None, fixed=(), searched=None):
            calls.append(added_first)
            # best first rests 2 only; adding first rests 3 instead, and 4 too when it is left out
            got = [c for c in (3, 4) if c in left] if added_first else [2]
            for c in got:
                trial["poses"][c] = np.eye(4)
                trial["score"] += 1.0
            return {c: (1, None) for c in got}
        with patch.object(graph, "_rest_pass", run):
            best = {"poses": {1: self.T}, "edges": [], "score": 0.0}
            self.assertEqual(graph.rest_on_figure(best, [2, 3], self.W, self.fields, self.samples), {2: (1, None)})
            self.assertEqual(calls, [False, True])                  # tie on parts and score: best first kept
            calls.clear()
            best = {"poses": {1: self.T}, "edges": [], "score": 0.0}
            self.assertEqual(graph.rest_on_figure(best, [2, 3, 4], self.W, self.fields, self.samples),
                             {3: (1, None), 4: (1, None)})                # more parts rested: that order kept
            self.assertEqual(sorted(best["poses"]), [1, 3, 4])
            calls.clear()
            best = {"poses": {1: self.T}, "edges": [], "score": 0.0}
            self.assertEqual(graph.rest_on_figure(best, [2], self.W, self.fields, self.samples), {2: (1, None)})
            self.assertEqual(calls, [False])                         # every part placed: no second order
            self.assertEqual(sorted(best["poses"]), [1, 2])


class HangRootTests(unittest.TestCase):
    def test_the_root_never_hangs_from_a_chain_attached_to_one_of_its_members(self):
        # two root members (no edge between them), the chain hangs from a part on the first one
        t = RodTests()
        t.setUp()
        post, other = box((6, 6, 50), origin=(-30, -3, -30)), box((6, 6, 6), origin=(-30, -3, 30))
        fields = {**t.fields, 0: SDF(post, voxel=0.5), 9: SDF(other, voxel=0.5)}
        samples = {**t.samples, 0: graph.boundary_samples(post, (), 1500, seed=9),
                   9: graph.boundary_samples(other, (), 800, seed=10)}
        side = np.eye(4)
        side[:3, :3] = graph._about(np.array([0.0, 1.0, 0.0]), np.pi / 2)
        state = {"poses": {0: np.eye(4), 9: np.eye(4), 1: np.eye(4), 2: side, 3: side},
                 "edges": [{"child": 1, "parent": 9}, {"child": 2, "parent": 1}, {"child": 3, "parent": 2}]}
        done = graph.hang(state, [0, 9], {2}, fields, samples, log=lambda *a: None)
        self.assertEqual(done[0]["hanging"], [2, 3])
        np.testing.assert_allclose(state["poses"][0], np.eye(4))

    def test_root_members_without_edges_between_them_stay_together(self):
        edges = [{"child": 5, "parent": 1}, {"child": 6, "parent": 5}]
        adj = graph._unit_edges(edges, {0: None, 1: None, 5: None, 6: None}, root=[0, 1])
        group = graph._hang_groups(adj, {5}, anchor=1)
        self.assertEqual(group[0], group[1])                 # the other root member 0 does not swing
        self.assertEqual(group[5], group[6])
        self.assertNotEqual(group[0], group[5])


class ScoreTests(unittest.TestCase):
    def test_a_large_part_needs_a_share_of_its_surface_in_contact(self):
        small = graph.joint_score(1.0, 1.0, 120.0, 0.0, child_area=800.0)
        large = graph.joint_score(1.0, 1.0, 120.0, 0.0, child_area=4000.0)
        self.assertAlmostEqual(small, 2.5)                              # a full patch holds a mid-sized part
        self.assertLess(large, small * 0.5)                             # the same patch on a big cover does not
        self.assertAlmostEqual(graph.joint_score(1.0, 1.0, 40.0, 0.0, child_area=60.0), 2.5)   # a buried pin


class ReviewFixTests(unittest.TestCase):
    def test_cached_contacts_are_rebound_to_this_runs_parts(self):
        cached = [graph.Candidate(70, 80, np.eye(3), np.zeros(3), "contact",
                                  {"root_index": 1, "touch_index": [0, 1], "touches": [79, 80],
                                   "sites": ["rest", "rest70"]}, 1.0)]
        out = graph.rebind_contacts(cached, 5, [11, 12])
        self.assertEqual((out[0].child, out[0].parent), (5, 12))
        self.assertEqual(out[0].evidence["touches"], [11, 12])
        self.assertEqual(out[0].evidence["sites"], ["rest", "rest5"])
        self.assertEqual(cached[0].child, 70)

    def test_a_chain_attached_straight_to_the_root_is_not_rejected_for_its_straight_pose(self):
        t = RodTests()
        t.setUp()
        wall = box((10, 10, 4), origin=(-5, -5, -20))       # a root part the straight chain would pass through
        fields = {**t.fields, 9: SDF(wall, voxel=0.5)}
        samples = {**t.samples, 9: graph.boundary_samples(wall, (), 1500, seed=9)}
        cand = graph.Candidate(2, 1, np.eye(3), np.zeros(3), "bridge", {"sites": ["end_lo", "rod2"], "ends": [1, 3]}, 1.0)
        best = graph.select_tree([1, 9], [2], {2: [cand]}, fields, samples, log=lambda *a: None)[0]
        self.assertNotIn(2, best["poses"])                   # stiff: rejected
        best = graph.select_tree([1, 9], [2], {2: [cand]}, fields, samples, log=lambda *a: None,
                                 flex=frozenset({2}))[0]
        self.assertIn(2, best["poses"])                      # flexible: hang() settles it

    def test_a_part_at_a_chains_free_end_is_still_checked_against_the_chain(self):
        t = RodTests()
        t.setUp()
        rod = graph.Candidate(2, 1, np.eye(3), np.zeros(3), "bridge", {"sites": ["end_lo", "rod2"], "ends": [1, 3]}, 1.0)
        into = graph.Candidate(3, 2, np.eye(3), np.array([0.0, 0.0, 20.0]), "saved", {}, 1.0)   # weight on the links
        best = graph.select_tree([1], [2, 3], {2: [rod], 3: [into]}, t.fields, t.samples, log=lambda *a: None,
                                 flex=frozenset({2}))[0]
        self.assertIn(2, best["poses"])
        self.assertNotIn(3, best["poses"])                   # it would turn with the chain, buried in it
        fine = graph.Candidate(3, 2, np.eye(3), np.zeros(3), "saved", {}, 1.0)
        best = graph.select_tree([1], [2, 3], {2: [rod], 3: [fine]}, t.fields, t.samples, log=lambda *a: None,
                                 flex=frozenset({2}))[0]
        self.assertIn(3, best["poses"])

    def test_chains_in_series_hang_from_the_root_outward(self):
        t = RodTests()
        t.setUp()
        post = box((6, 6, 200), origin=(-30, -3, -180))
        fields = {**t.fields, 0: SDF(post, voxel=0.5), 7: t.fields[2], 4: t.fields[3]}
        samples = {**t.samples, 0: graph.boundary_samples(post, (), 1500, seed=9), 7: t.samples[2], 4: t.samples[3]}
        down = np.eye(4)
        down[2, 3] = -40.0
        state = {"poses": {0: np.eye(4), 1: np.eye(4), 7: np.eye(4), 3: np.eye(4), 2: down, 4: down},
                 "edges": [{"child": 1, "parent": 0}, {"child": 7, "parent": 1}, {"child": 3, "parent": 7},
                           {"child": 2, "parent": 3}, {"child": 4, "parent": 2}]}
        lines = []
        graph.hang(state, [0], {2, 7}, fields, samples, log=lines.append)
        rods = [int(line.split()[2]) for line in lines if line.startswith("graph: rod ")]
        self.assertEqual(rods, [7, 2])                       # the upper chain first, though its id is higher

    def test_a_chain_held_at_both_ends_does_not_hang(self):
        t = RodTests()
        t.setUp()
        state = {"poses": {1: np.eye(4), 2: np.eye(4), 3: np.eye(4)},
                 "edges": [{"child": 2, "parent": 1, "source": "bridge", "evidence": {"ends": [1, 3]}}]}
        self.assertEqual(graph.hang(state, [1, 3], {2}, t.fields, t.samples, log=lambda *a: None), [])
        np.testing.assert_allclose(state["poses"][2], np.eye(4))

    def test_a_hanging_part_may_not_enclose_a_placed_one(self):
        handle = box((4, 4, 4), origin=(-2, -2, 0))
        rod = _chain(origin=(0, 0, -0.8))                              # 32 mm, hanging straight down by default
        weight = box((20, 20, 20), origin=(-10, -10, -53.6))           # a big hollow-free weight below it
        pebble = box((2, 2, 2), origin=(-1, -1, -44.6))                # placed where the weight would hang
        floor = box((80, 80, 2), origin=(-40, -40, -100))              # far below: gravity alone decides
        meshes = {1: handle, 2: rod, 3: weight, 8: pebble, 9: floor}
        fields = {o: SDF(m, voxel=0.5) for o, m in meshes.items()}
        samples = {o: graph.boundary_samples(m, (), 1500, seed=o) for o, m in meshes.items()}
        state = {"poses": {o: np.eye(4) for o in meshes},
                 "edges": [{"child": 2, "parent": 1}, {"child": 3, "parent": 2}]}
        done = graph.hang(state, [1, 8, 9], {2}, fields, samples, log=lambda *a: None)
        self.assertEqual(done[0]["hanging"], [2, 3])
        hit = graph._collides(samples[8], [(fields[3], state["poses"][3])])[0]
        self.assertFalse(hit)                                          # it swung aside rather than swallow it


class SecondRoundTests(unittest.TestCase):
    def test_a_rod_of_overlapping_shells_is_one_rigid_piece(self):
        from p3d.mesh.model import Mesh
        fused = Mesh.concatenate([box((2, 2, 8), origin=(-1, -1, -8 * (k + 1) + 1)) for k in range(5)])   # 1 mm overlaps
        self.assertFalse(graph.flexible(fused))
        self.assertTrue(graph.flexible(_chain()))                     # separate links with gaps
        self.assertTrue(graph.flexible(_chain(gap=0.01)))             # links all but touching where they hook

    def test_a_large_loose_part_can_rest_outside_a_small_root(self):
        # a tall post standing on a thin base: its centre lies far above the base's bounding box
        base, post = box((30, 30, 4)), box((10, 10, 40), origin=(200, 200, 200))
        W = {1: base, 2: post}
        fields = {o: SDF(m, voxel=0.5) for o, m in W.items()}
        samples = {o: graph.boundary_samples(m, (), 1500, seed=o) for o, m in W.items()}
        # one end face is a small share of a post, and its seats score alike: every seed is seated here, so the
        # test is about the grid reaching them
        with using(DEFAULT.with_changes(contact={"contact_min_share": 0.03, "contact_seeds": 5000})):
            cands = graph.contact_candidates(2, [1], W, fields, samples)
        self.assertTrue(cands)
        best = cands[0]
        self.assertLess(best.evidence["penetrating"], 0.01)
        placed = samples[2][0] + best.t
        z = float(placed[:, 2].min()), float(placed[:, 2].max())
        self.assertTrue(abs(z[0] - 4.0) < 0.5 or abs(z[1]) < 0.5)      # end-on against the base, above or below


class IssueFollowUpTests(unittest.TestCase):
    """Deferred review findings."""

    def test_equal_sized_root_components_tie_on_material_not_on_order(self):
        small = {1: box((4, 4, 4)), 2: box((4, 4, 4), origin=(4, 0, 0))}
        big = {3: box((20, 20, 20), origin=(100, 0, 0)), 4: box((20, 20, 20), origin=(120, 0, 0))}
        root, rep = graph.validated_root({**small, **big})
        self.assertEqual(sorted(root), [3, 4])
        self.assertEqual([sorted(c) for c in rep["floating"]], [[1, 2]])

    def test_material_volume_counts_overlapping_volumes_once(self):
        from p3d.mesh.model import Mesh
        soup = Mesh.concatenate([box((10, 10, 10)), box((10, 10, 10), origin=(5, 0, 0))])   # 1500 mm3, not 2000
        self.assertAlmostEqual(graph.material_volume(soup, graph._field(soup), []), 1500, delta=60)
        plain = box((10, 10, 10))
        self.assertAlmostEqual(graph.material_volume(plain, None, []), 1000, delta=1e-6)

    def test_material_volume_counts_welded_overlapping_shells_once(self):
        from p3d.mesh.model import Mesh
        # a shell nested in another from a shared corner welds into one piece: its mesh volume counts both
        soup = Mesh.concatenate([box((10, 10, 10)), box((8, 8, 8))])
        self.assertAlmostEqual(graph.material_volume(soup, graph._field(soup), []), 1000, delta=60)

    def test_a_flush_face_two_pieces_share_is_sampled_once_and_a_glued_one_not_at_all(self):
        from p3d.mesh.model import Mesh

        def face_area(mesh, x):
            pts, wt = graph.boundary_samples(mesh, (), 40000, seed=3)
            return float(wt[np.abs(pts[:, 0] - x) < 1e-6].sum())
        a = box((10, 10, 10))
        flush = Mesh.concatenate([a, box((10, 10, 10), origin=(0, 3, 3))])     # both x = 0 faces face -x
        self.assertEqual(len(graph._pieces(flush)[0]), 2)
        self.assertAlmostEqual(face_area(flush, 0.0), 151, delta=8)            # 100 + 100 - 49 overlap, once
        glued = Mesh.concatenate([a, box((10, 10, 10), origin=(10, 3, 3))])    # x = 10 faces face each other
        self.assertAlmostEqual(face_area(glued, 10.0), 102, delta=8)           # 2 * (100 - 49): the rest is inside

    def test_a_root_component_that_loses_sunk_members_is_reranked(self):
        # three parts, one sunk into another (large, so it outweighs the other component), against three plain
        # small parts in a row: after validation the plain three are the larger core
        sunk = {1: box((20, 20, 20)), 2: box((20, 20, 20), origin=(20, 0, 0)),
                3: box((19, 19, 19), origin=(0.5, 0.5, 0.5))}
        row = {4: box((5, 5, 5), origin=(100, 0, 0)), 5: box((5, 5, 5), origin=(105, 0, 0)),
               6: box((5, 5, 5), origin=(110, 0, 0))}
        root, rep = graph.validated_root({**sunk, **row})
        self.assertEqual(sorted(root), [4, 5, 6])
        self.assertEqual(list(rep["sunk"]), [3])                         # still parked, though its frame lost
        self.assertEqual([sorted(c) for c in rep["floating"]], [[1, 2]])

    def test_shells_welded_at_a_corner_or_an_edge_are_separate_volumes(self):
        from p3d.mesh.model import Mesh
        for inner in (box((8, 8, 8)), box((10, 6, 6))):                     # one corner, one edge shared
            soup = Mesh.concatenate([box((10, 10, 10)), inner])
            self.assertEqual(len(graph._pieces(soup)[0]), 2)
            pts, wt = graph.boundary_samples(soup, (), 40000, seed=3)
            self.assertAlmostEqual(float(wt.sum()), 600, delta=12)        # the outer box's faces only
        self.assertEqual(len(graph._pieces(box((10, 10, 10)))[0]), 1)

    def test_vertex_welding_groups_positions_as_a_row_unique_does(self):
        rng = np.random.default_rng(4)
        v = np.round(rng.random((400, 3)) * 3, 1)                         # many repeated positions
        v[:5] = [[0.0, 1, 2], [-0.0, 1, 2], [1e-7, 1, 2], [0.0, 1.0000004, 2], [0.0, 1, 2.000002]]
        ids = graph._weld(v)
        _, ref = np.unique(np.round(v, 6), axis=0, return_inverse=True)
        ref = ref.reshape(-1)
        self.assertTrue(np.array_equal(ids[:, None] == ids[None], ref[:, None] == ref[None]))
        self.assertEqual(len(set(ids[:4].tolist())), 1)                   # within 1e-6 mm (and -0) is one vertex
        self.assertNotEqual(ids[4], ids[0])

    def test_an_open_mesh_keeps_its_mesh_volume(self):
        from p3d.mesh.model import Mesh
        b = box((10, 10, 10))
        lid_off = Mesh(b.vertices, np.delete(b.faces, [2, 3], axis=0))    # the top is missing
        field = graph._field(lid_off)
        self.assertFalse(field.closed)
        self.assertEqual(graph.material_volume(lid_off, field, []), abs(float(lid_off.volume)))

    def test_a_plain_solid_thinner_than_the_grid_keeps_its_mesh_volume(self):
        sheet = box((20, 20, 0.1))                          # thinner than the 0.25 mm voxel
        field = graph._field(sheet)
        self.assertTrue(field.closed)
        self.assertEqual(graph.material_volume(sheet, field, []), abs(float(sheet.volume)))   # the grid said 100

    def test_coincident_shells_are_not_a_plain_solid(self):
        from p3d.mesh.model import Mesh
        b = box((10, 10, 10))
        twice = Mesh.concatenate([b, b.copy()])             # a duplicated shell: welded into one piece
        field = graph._field(twice)
        self.assertLess(graph.material_volume(twice, field, []), 1.5 * abs(float(b.volume)))   # was 2000

    def test_members_sunk_in_a_component_that_does_not_win_are_reported(self):
        row = {1: box((5, 5, 5)), 2: box((5, 5, 5), origin=(5, 0, 0)), 3: box((5, 5, 5), origin=(10, 0, 0))}
        pair = {4: box((20, 20, 20), origin=(100, 0, 0)), 5: box((19, 19, 19), origin=(100.5, 0.5, 0.5))}
        root, rep = graph.validated_root({**row, **pair})
        self.assertEqual(sorted(root), [1, 2, 3])
        self.assertEqual(list(rep["sunk"]), [5])
        self.assertEqual([sorted(c) for c in rep["floating"]], [[4]])

    def test_sunk_share_counts_cavity_walls_by_area(self):
        shell, cavity = box((10, 10, 10)), box((8, 8, 8), origin=(1, 1, 1))     # walls: 384 of 984 mm2
        filler = box((8.5, 8.5, 8.5), origin=(0.75, 0.75, 0.75))                # holds the walls, not the shell
        share = graph._sunk_share({1: shell, 2: filler}, 1, n=4000, cutters={1: [cavity], 2: []})
        self.assertAlmostEqual(share, 384 / 984, delta=0.06)

    def test_material_points_skip_faces_buried_in_another_volume(self):
        from p3d.mesh.model import Mesh
        soup = Mesh.concatenate([box((10, 10, 10)), box((10, 10, 10), origin=(5, 0, 0))])
        pts = graph._material_points({1: soup}, {}, 6000)[1]
        inner = (0.01 < pts[:, 1]) & (pts[:, 1] < 9.99) & (0.01 < pts[:, 2]) & (pts[:, 2] < 9.99)
        buried = inner & ((np.abs(pts[:, 0] - 5) < 1e-6) | (np.abs(pts[:, 0] - 10) < 1e-6))
        self.assertFalse(buried.any())

    def test_twins_are_judged_on_the_union_of_overlapping_volumes(self):
        from p3d.mesh.model import Mesh
        soup = Mesh.concatenate([box((10, 10, 10)), box((10, 10, 10), origin=(5, 0, 0))])
        whole = box((15, 10, 10), origin=(50, 0, 0))
        meshes = {1: soup, 2: whole}
        fields = {o: graph._field(m) for o, m in meshes.items()}
        self.assertEqual(graph.twins(meshes), {})                    # the soup's area and volume count twice
        self.assertEqual(graph.twins(meshes, fields), {1: 2, 2: 1})

    def test_rods_do_not_span_frames_through_sunk_members(self):
        from types import SimpleNamespace
        groups = [SimpleNamespace(members=[1, 2, 3], size=3), SimpleNamespace(members=[7], size=1)]
        cores = [([1, 2], {"floating": [], "sunk": {3: 0.8}})]
        self.assertEqual(graph.bridge_frames(groups, cores), [[1, 2]])

    def test_a_chain_held_at_both_ends_is_checked_against_placed_parts(self):
        t = RodTests()
        t.setUp()
        block = box((4, 4, 4), origin=(-2, -2, -18))                 # in the span's way
        fields, samples = dict(t.fields), dict(t.samples)
        fields[9], samples[9] = SDF(block, voxel=0.25), graph.boundary_samples(block, (), 1500, seed=9)
        edge = {"child": 2, "parent": 1, "source": "bridge", "evidence": {"ends": [1, 3]}}
        clear = {"poses": {1: np.eye(4), 2: np.eye(4), 3: np.eye(4)}, "edges": [edge]}
        graph.hang(clear, [1, 3], {2}, t.fields, t.samples, log=lambda *a: None)
        self.assertNotIn("hang_failed", clear)
        blocked = {"poses": {1: np.eye(4), 2: np.eye(4), 3: np.eye(4), 9: np.eye(4)}, "edges": [edge]}
        graph.hang(blocked, [1, 3, 9], {2}, fields, samples, log=lambda *a: None)
        self.assertEqual(blocked["hang_failed"], [2])

    def test_what_hangs_from_a_spanning_chain_is_checked_too(self):
        t = RodTests()
        t.setUp()
        block, charm = box((4, 4, 4), origin=(6, -2, -18)), box((2, 2, 2), origin=(7, -1, -17))   # beside the rod
        fields, samples = dict(t.fields), dict(t.samples)
        for o, m in ((9, block), (8, charm)):
            fields[o], samples[o] = SDF(m, voxel=0.25), graph.boundary_samples(m, (), 1500, seed=o)
        edges = [{"child": 2, "parent": 1, "source": "bridge", "evidence": {"ends": [1, 3]}}, {"child": 8, "parent": 2}]
        state = {"poses": {o: np.eye(4) for o in (1, 2, 3, 8, 9)}, "edges": edges}
        graph.hang(state, [1, 3, 9], {2}, fields, samples, log=lambda *a: None)
        self.assertEqual(state["hang_failed"], [2])                   # the rod is clear; the charm on it is not

    def test_a_lopsided_payload_turns_about_its_chain_to_fit(self):
        handle, rod = box((4, 4, 4), origin=(-2, -2, 0)), _chain(origin=(0, 0, -0.8))
        plate = box((30, 2, 4), origin=(-15, -1, -37.6))              # wide along X, under the chain
        posts = [box((2, 3, 10), origin=(11, -1.5, -40)), box((2, 3, 10), origin=(-13, -1.5, -40))]
        meshes = {1: handle, 2: rod, 3: plate, 8: posts[0], 9: posts[1]}
        fields = {o: SDF(m, voxel=0.25) for o, m in meshes.items()}
        samples = {o: graph.boundary_samples(m, (), 1500, seed=o) for o, m in meshes.items()}
        state = {"poses": {o: np.eye(4) for o in meshes},
                 "edges": [{"child": 2, "parent": 1}, {"child": 3, "parent": 2}]}
        done = graph.hang(state, [1, 8, 9], {2}, fields, samples, log=lambda *a: None)
        self.assertEqual(done[0]["hanging"], [2, 3])
        p = graph._posed(samples[3], state["poses"][3])[0]
        self.assertAlmostEqual(float(p[:, 2].mean()), -35.6, delta=1.0)        # still straight down ...
        self.assertLess(float(np.ptp(p[:, 0])), 25.0)                           # ... turned about the chain
        self.assertFalse(graph._collides((p, samples[3][1]), [(fields[k], np.eye(4)) for k in (8, 9)])[0])

    def test_a_seated_joint_stays_on_its_connector(self):
        from types import SimpleNamespace
        f = SimpleNamespace(radius=1.0)
        pair = ("peg-pocket", np.zeros(3), np.array([0, 0, -1.0]), np.zeros(3), np.array([0, 0, 1.0]),
                np.arange(-3.0, 3.01, 0.5), None, None, f, f)
        self.assertTrue(graph._leash(pair, np.eye(3), np.array([1.0, 0, 2.0]))["at_connector"])
        self.assertFalse(graph._leash(pair, np.eye(3), np.array([8.0, 0, 0]))["at_connector"])   # slid sideways
        self.assertFalse(graph._leash(pair, np.eye(3), np.array([0, 0, 12.0]))["at_connector"])  # pulled out
        sideways = graph._about(np.array([1.0, 0, 0]), np.pi / 2)
        self.assertFalse(graph._leash(pair, sideways, np.zeros(3))["at_connector"])             # turned across

    def test_the_pairing_budget_keeps_the_connector_the_layout_brings_together(self):
        pin = graph.Peg(np.zeros(3), np.array([0, 0, -1.0]), np.zeros(3), 4.0, 1.0, 12.0, np.zeros((1, 3)))

        def pocket(x, depth):
            return graph.Port(np.array([x, 0.0, -2.0]), np.array([x, 0.0, 0.0]), np.array([0, 0, 1.0]), 1.0,
                              depth, np.pi * depth, np.zeros((1, 3)))
        decoys = [pocket(100.0 + 10 * k, 4.0) for k in range(graph.MAX_PAIRINGS + 3)]   # the same size: same rank
        real = pocket(0.0, 3.0)                                                          # a little shallower
        child = graph.Node(1, "pin", box(), np.eye(4), True, pegs=[pin])
        parent = graph.Node(2, "host", box(), np.eye(4), True, ports=decoys + [real])
        pairs = graph._joint_pairs(child, parent)
        self.assertFalse(any(p[9] is real for p in pairs[:graph.MAX_PAIRINGS]))       # past the size budget ...
        self.assertTrue(any(p[9] is real for p in pairs))                             # ... yet searched


class GraphViewTests(unittest.TestCase):
    """The --graph-out drawing: a z-buffer at the image's resolution, so a huge part costs no more than a small one."""

    @staticmethod
    def sheet(n: int, y: float = 0.0, x0: float = 0.0, side: float = 100.0):
        from p3d.mesh.model import Mesh
        x, z = np.meshgrid(np.linspace(x0, x0 + side, n), np.linspace(0, side, n))
        V = np.stack([x.ravel(), np.full(n * n, y), z.ravel()], 1)
        i = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)[None, :]).ravel()
        return Mesh(V, np.vstack([np.stack([i, i + 1, i + n], 1), np.stack([i + 1, i + n + 1, i + n], 1)]))

    def pixels(self, meshes, colours, lo=(-4, -4), hi=(154, 104)):
        import base64
        import io
        from PIL import Image
        from p3d.assembly import graph_view
        lo, hi = np.array(lo, float), np.array(hi, float)
        uri, w, h = graph_view._render(meshes, colours, lo, hi, 4.0)
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))).convert("RGBA")).astype(int)

    def test_the_nearest_face_wins_each_pixel(self):
        far, near = self.sheet(3, y=20.0), self.sheet(3, y=0.0, x0=50.0)     # the camera looks from -Y
        img = self.pixels([near, far], ["#2050f0", "#f02020"])
        row = img[img.shape[0] // 2]

        def at(x):
            return row[int((x + 4) * 4)]                                     # the pixel at x mm
        self.assertGreater(at(75)[2], at(75)[0])                             # where both are: the near blue one
        self.assertGreater(at(25)[0], at(25)[2])                             # only the far red one
        self.assertEqual(at(152)[3], 0)                                      # nothing: transparent

    def test_memory_follows_the_image_not_the_face_count(self):
        import tracemalloc
        from unittest.mock import patch
        from p3d.assembly import graph_view
        peaks = []
        for n in (160, 320):                                                # about 50k and 200k faces
            m = self.sheet(n)
            with patch.object(graph_view, "RENDER_CHUNK", 20000, create=True):
                tracemalloc.start()
                self.pixels([m], ["#336699"])
                peaks.append(tracemalloc.get_traced_memory()[1])
                tracemalloc.stop()
        self.assertLess(peaks[1], 2.0 * peaks[0])                           # four times the faces


    def test_large_triangles_of_many_sizes_stay_within_bounded_batches(self):
        import tracemalloc
        from p3d.mesh.model import Mesh
        sizes = np.linspace(20, 100, 200)                   # 200 triangles, each its own sample count (k 115..567)
        V = np.concatenate([[[0, 0.1 * i, 0], [L, 0.1 * i, 0], [0, 0.1 * i, L]] for i, L in enumerate(sizes)])
        big = Mesh(V, np.arange(len(V)).reshape(-1, 3))
        tracemalloc.start()
        img = self.pixels([big], ["#336699"])
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        self.assertTrue(img[..., 3].any())
        self.assertLess(peak, 200 * 2 ** 20)               # all at once: about 1 GB of samples and 0.25 GB of grids


class CutFaceTests(unittest.TestCase):
    """A part cut in two leaves two matching flat faces; a socket on one of them makes it a connector cut."""

    def setUp(self):
        self.lower = box((20, 20, 10))                                     # z 0..10
        self.upper = box((20, 20, 24), origin=(0, 0, 10))                  # z 10..34, not alike the lower part
        self.socket = box((6, 6, 5), origin=(7, 7, 10))                    # opens on the upper part's cut face
        self.eye = box((6, 5, 6), origin=(7, 0, 20))                       # opens on a side face: no partner

    def parted(self, poses, cutters):
        meshes = {1: self.lower, 2: self.upper}
        fields = {1: graph._field(self.lower), 2: graph._field(self.upper, cutters)}
        shapes = graph.shape_descriptors(meshes, fields, {1: [], 2: cutters})
        found = graph.ports(self.upper, cutters=tuple(cutters))
        nodes = {1: graph.Node(1, "lower", self.lower, np.eye(4), True),
                 2: graph.Node(2, "upper", self.upper, np.eye(4), True, ports=found)}
        self.assertTrue(nodes[2].ports)
        return graph.parted_faces(meshes, poses, fields, shapes, nodes.get, cutters={1: [], 2: cutters},
                                  names={1: "lower", 2: "upper"})

    def test_cut_faces_put_back_together_raise_nothing(self):
        together = {1: np.eye(4), 2: np.eye(4)}
        self.assertEqual(self.parted(together, [self.socket, self.eye]), [])   # the open eye socket included

    def test_cut_faces_left_apart_are_reported(self):
        apart = {1: np.eye(4), 2: np.eye(4)}
        apart[2][:3, 3] = [60, 0, 0]
        found = self.parted(apart, [self.socket])
        self.assertTrue(found)
        self.assertTrue(all(p["other"] == "upper#2" and abs(p["other_face_mm2"] - 400) < 1 for p in found))

    def test_a_small_connector_on_a_large_face_is_found(self):
        from types import SimpleNamespace
        from scipy.spatial import cKDTree
        top = max(graph.flat_faces(box((200, 200, 10))), key=lambda f: f["normal"][2])
        # the point of the face farthest from its area samples: a sampled test misses a pin there
        g = np.stack(np.meshgrid(np.linspace(5, 195, 96), np.linspace(5, 195, 96)), -1).reshape(-1, 2)
        far = np.array([*g[np.argmax(cKDTree(top["samples"][:, :2]).query(g)[0])], 10.0])
        self.assertGreater(cKDTree(top["samples"]).query(far)[0], 2.5)
        pin = SimpleNamespace(base=far, axis=np.array([0.0, 0, 1]), radius=1.5)
        self.assertTrue(graph._carries_connector(top, SimpleNamespace(ports=[], pegs=[pin])))
        off = SimpleNamespace(base=np.array([250.0, 100, 10]), axis=np.array([0.0, 0, 1]), radius=1.5)
        self.assertFalse(graph._carries_connector(top, SimpleNamespace(ports=[], pegs=[off])))

    def test_matching_bare_faces_without_a_connector_raise_nothing(self):
        apart = {1: np.eye(4), 2: np.eye(4)}
        apart[2][:3, 3] = [60, 0, 0]
        self.assertEqual(self.parted(apart, [self.eye]), [])               # plain matching squares: no cut


def _turn(axis, deg, shift=(0.0, 0.0, 0.0)) -> np.ndarray:
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = graph._about(np.asarray(axis, float), np.radians(deg)), shift
    return M


class AmbiguityTests(unittest.TestCase):
    """Another tree about as well supported as the chosen one, and a rod whose end meets nothing."""

    def setUp(self):
        self.samples = {1: graph.boundary_samples(box((20, 20, 5)), (), 1500, seed=1),
                        2: graph.boundary_samples(cylinder(1.5, 10.0, axis=2), (), 1500, seed=2)}
        self.best = self.state(np.eye(4), 10.0)

    def state(self, pin_pose, score, more=(), on=1, pin_score=3.0):
        return {"poses": {1: np.eye(4), 2: pin_pose, **{o: np.eye(4) for o in more}}, "score": score,
                "edges": [{"child": 2, "parent": on, "source": "joint", "score": pin_score}]
                + [{"child": o, "parent": 1, "source": "joint", "score": 3.0} for o in more]}

    def alternatives(self, *states, exempt=()):
        return graph.close_alternatives([self.best, *states], self.best, [1], self.samples, exempt=exempt)

    def test_a_close_tree_putting_a_part_on_another_neighbour_is_reported(self):
        self.best = self.state(np.eye(4), 10.0, more=(3,))
        self.samples[3] = self.samples[1]
        out = self.alternatives(self.state(_turn((0, 0, 1), 0, (5.0, 0, 0)), 9.8, more=(3,), on=3))
        self.assertEqual([a["parts"] for a in out], [[2]])
        self.assertGreater(out[0]["moved_mm"][0], graph.AMBIGUOUS_MM)
        self.assertEqual((out[0]["score"], out[0]["chosen_score"]), (9.8, 10.0))

    def test_each_close_tree_carries_its_moves_for_the_photos_unless_it_attaches_other_parts(self):
        self.best = self.state(np.eye(4), 10.0, more=(3,))
        self.samples[3] = self.samples[1]
        self.samples[4] = self.samples[1]
        moved = _turn((0, 0, 1), 0, (5.0, 0, 0))
        same_parts = self.state(moved, 9.8, more=(3,), on=3)
        other_parts = self.state(_turn((0, 0, 1), 0, (0, 7.0, 0)), 9.7, more=(4,), on=4)   # 4 in place of 3
        for other, expect in ((same_parts, [2]), (other_parts, None)):
            moves = []
            out = graph.close_alternatives([self.best, other], self.best, [1], self.samples, moves=moves)
            self.assertEqual((len(out), len(moves)), (1, 1))
            if expect is None:
                self.assertIsNone(moves[0])
            else:
                self.assertEqual(list(moves[0]), expect)
                self.assertTrue(np.allclose(moves[0][2] @ self.best["poses"][2], moved))

    def test_a_close_tree_resting_on_more_doubtful_edges_is_no_alternative(self):
        # a figure hung off a hammer by its axe's tip (a joint under TRUSTED_JOINT) instead of standing on its feet
        self.best = self.state(np.eye(4), 10.0, more=(3,))
        self.samples[3] = self.samples[1]
        moved = _turn((0, 0, 1), 0, (5.0, 0, 0))
        doubtful = self.state(moved, 9.9, more=(3,), on=3, pin_score=0.82)
        self.assertEqual(self.alternatives(doubtful), [])
        self.best = self.state(np.eye(4), 10.0, more=(3,), pin_score=0.9)           # as doubtful as the chosen one
        self.assertEqual([a["parts"] for a in self.alternatives(doubtful)], [[2]])
        # compared as it ends up: a tree whose chain, once hung, leaves an edge weaker is more doubtful
        sound = self.state(moved, 9.9, more=(3,), on=3, pin_score=0.9)
        weakened = lambda st: {**st, "edges": [{**e, "score": 0.5} if e["child"] == 3 else e for e in st["edges"]]}
        out = graph.close_alternatives([self.best, sound], self.best, [1], self.samples, settle=weakened)
        self.assertEqual(out, [])
        out = graph.close_alternatives([self.best, sound], self.best, [1], self.samples, settle=lambda st: st)
        self.assertEqual([a["parts"] for a in out], [[2]])

    def test_the_margin_counts_the_evidence_each_tree_bears_out(self):
        # as the final choice weighs them: a tree raw-close but bearing out less is not close, and the other way
        self.best = self.state(np.eye(4), 10.0, more=(3,))
        self.best["agreeing"] = [(1, 3), (2, 3), (1, 2)]
        self.samples[3] = self.samples[1]
        near = self.state(_turn((0, 0, 1), 0, (5.0, 0, 0)), 9.8, more=(3,), on=3)
        self.assertEqual(self.alternatives(near), [])
        far = self.state(_turn((0, 0, 1), 0, (5.0, 0, 0)), 9.4, more=(3,), on=3)
        far["agreeing"] = [(1, 3), (2, 3), (1, 2), (2, 1), (3, 3)]
        self.assertEqual([a["parts"] for a in self.alternatives(far)], [[2]])

    def test_the_same_pair_joined_another_way_is_one_arrangement(self):
        same = self.state(np.eye(4), 9.9)
        same["edges"] = [{"child": 1, "parent": 2, "source": "joint", "score": 3.0}]    # the joint from the other side
        self.assertEqual(self.alternatives(same), [])
        spun = self.state(_turn((0, 0, 1), 90), 9.9)                    # the pin turned about its own axis
        self.assertEqual(self.alternatives(spun), [])

    def test_an_insert_in_the_other_socket_of_one_host_is_reported(self):
        # the pin in the host's left socket or its right one, scored alike
        other = self.state(_turn((0, 0, 1), 0, (6.0, 0, 0)), 9.9)
        out = self.alternatives(other)
        self.assertEqual([a["parts"] for a in out], [[2]])
        self.assertGreater(out[0]["moved_mm"][0], graph.AMBIGUOUS_MM)
        # the same joint (the same sites of the same host) refined to a pose a few mm off is one arrangement;
        # the other socket's sites are another
        seat = lambda state, sites: state["edges"][0].setdefault("evidence", {}).update(sites=sites)  # noqa: E731
        seat(self.best, ["pocket0", "peg0"])
        seat(other, ["pocket0", "peg0"])
        self.assertEqual(self.alternatives(other), [])
        seat(other, ["pocket1", "peg0"])
        self.assertEqual([a["parts"] for a in self.alternatives(other)], [[2]])
        # another site but moved less than the part's own width (a 10 mm plug, 4 mm over): not another socket
        self.samples[2] = graph.boundary_samples(cylinder(5.0, 10.0, axis=2), (), 1500, seed=2)
        near = self.state(_turn((0, 0, 1), 0, (4.0, 0, 0)), 9.9)
        seat(near, ["pocket1", "peg0"])
        self.assertEqual(self.alternatives(near), [])
        # a part carried along by its neighbour, which moved on the host, has not moved on that neighbour
        self.best = self.state(np.eye(4), 10.0, more=(3,))
        self.samples[3] = self.samples[1]
        carried = self.state(_turn((0, 0, 1), 0, (6.0, 0, 0)), 9.9, more=(3,), on=3)
        carried["poses"][3] = _turn((0, 0, 1), 0, (6.0, 0, 0))
        carried["edges"] = [{"child": 2, "parent": 3, "source": "joint", "score": 3.0},
                            {"child": 3, "parent": 1, "source": "joint", "score": 3.0}]
        self.best["edges"] = [{"child": 2, "parent": 3, "source": "joint", "score": 3.0},
                              {"child": 3, "parent": 1, "source": "joint", "score": 3.0}]
        self.assertEqual([a["parts"] for a in self.alternatives(carried)], [[3]])

    def test_alike_parts_swapped_between_their_sockets_are_one_arrangement(self):
        self.samples[3] = self.samples[2]                                 # two alike pins in two sockets
        left, right = _turn((0, 0, 1), 0, (-6.0, 0, 0)), _turn((0, 0, 1), 0, (6.0, 0, 0))
        self.best = {"poses": {1: np.eye(4), 2: left, 3: right}, "score": 10.0,
                     "edges": [{"child": o, "parent": 1, "source": "joint", "score": 3.0} for o in (2, 3)]}
        swapped = {**self.best, "poses": {1: np.eye(4), 2: right, 3: left}, "score": 9.9}
        self.assertEqual(self.alternatives(swapped), [])
        self.samples[3] = graph.boundary_samples(box((3, 3, 10)), (), 1500, seed=3)   # unlike: another build
        self.assertEqual([a["parts"] for a in self.alternatives(swapped)], [[2, 3]])

    def test_alike_shapes_in_other_colours_swapped_are_another_build(self):
        self.samples[3] = self.samples[2]                                 # two alike pins, one red and one blue
        left, right = _turn((0, 0, 1), 0, (-6.0, 0, 0)), _turn((0, 0, 1), 0, (6.0, 0, 0))
        self.best = {"poses": {1: np.eye(4), 2: left, 3: right}, "score": 10.0,
                     "edges": [{"child": o, "parent": 1, "source": "joint", "score": 3.0} for o in (2, 3)]}
        swapped = {**self.best, "poses": {1: np.eye(4), 2: right, 3: left}, "score": 9.9}
        close = lambda looks: graph.close_alternatives([self.best, swapped], self.best, [1], self.samples,  # noqa: E731
                                                       looks=looks)
        self.assertEqual([a["parts"] for a in close({2: ["#FF0000"], 3: ["#0000FF"]})], [[2, 3]])
        self.assertEqual(close({2: ["#FF0000"], 3: ["#FF0000"]}), [])
        # one palette, coloured volume for volume the other way round: the colours change places
        self.assertEqual([a["parts"] for a in close({2: ["#FF0000", "#0000FF"], 3: ["#0000FF", "#FF0000"]})], [[2, 3]])

    def test_painting_tells_alike_parts_apart(self):
        import zipfile
        from types import SimpleNamespace
        tri = '<triangle v1="0" v2="1" v3="2"{}/>'
        obj = '<object id="{}" type="model"><mesh><vertices/><triangles>{}{}</triangles></mesh></object>'
        member = ('<model xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"><resources>'
                  + obj.format(1, tri.format(' paint_color="4"'), tri.format(""))       # painted
                  + obj.format(2, tri.format(' paint_color="4"'), tri.format(""))       # painted alike
                  + obj.format(3, tri.format(""), tri.format(' paint_color="8"'))       # painted otherwise
                  + obj.format(4, tri.format(""), tri.format("")) + "</resources></model>")   # plain
        path = temp_dir(self) / "p.3mf"
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("3D/Objects/o.model", member)
        vol = lambda i: SimpleNamespace(is_model=True, member="3D/Objects/o.model", part_id=i)  # noqa: E731
        marks = graph.painted_volumes(SimpleNamespace(path=path, volumes=[vol(i) for i in (1, 2, 3, 4)]))
        self.assertEqual(set(marks), {("3D/Objects/o.model", i) for i in (1, 2, 3)})
        self.assertEqual(marks[("3D/Objects/o.model", 1)], marks[("3D/Objects/o.model", 2)])
        self.assertNotEqual(marks[("3D/Objects/o.model", 1)], marks[("3D/Objects/o.model", 3)])
        # prefixed containers and spaced attributes: each object's own triangles, still alike for 1 and 2
        spelled = member.replace("<triangles>", "<m:triangles>").replace("</triangles>", "</m:triangles>") \
            .replace('paint_color="', 'paint_color = "').replace("<model ", '<model xmlns:m="urn:m" ', 1)
        other = temp_dir(self) / "spelled.3mf"
        with zipfile.ZipFile(other, "w") as z:
            z.writestr("3D/Objects/o.model", spelled)
        marks = graph.painted_volumes(SimpleNamespace(path=other, volumes=[vol(i) for i in (1, 2, 3, 4)]))
        self.assertEqual(set(marks), {("3D/Objects/o.model", i) for i in (1, 2, 3)})
        self.assertEqual(marks[("3D/Objects/o.model", 1)], marks[("3D/Objects/o.model", 2)])
        self.assertNotEqual(marks[("3D/Objects/o.model", 1)], marks[("3D/Objects/o.model", 3)])
        hyphen = spelled.replace("<object ", "<m-1:object ").replace("</object>", "</m-1:object>") \
            .replace("<triangle ", "<m-1:triangle ").replace('xmlns:m="urn:m"', 'xmlns:m="urn:m" xmlns:m-1="urn:m"')
        with zipfile.ZipFile(other, "w") as z:                          # a prefix with a hyphen
            z.writestr("3D/Objects/o.model", hyphen)
        marks = graph.painted_volumes(SimpleNamespace(path=other, volumes=[vol(i) for i in (1, 2, 3, 4)]))
        self.assertEqual(set(marks), {("3D/Objects/o.model", i) for i in (1, 2, 3)})
        self.assertEqual(marks[("3D/Objects/o.model", 1)], marks[("3D/Objects/o.model", 2)])
        plain = temp_dir(self) / "plain.3mf"
        with zipfile.ZipFile(plain, "w") as z:
            z.writestr("3D/Objects/o.model", member.replace("paint_color", "other"))
        self.assertEqual(graph.painted_volumes(SimpleNamespace(path=plain, volumes=[vol(1)])), {})

    def test_a_part_looks_like_its_colours_in_their_places(self):
        from types import SimpleNamespace
        red, blue = 1, 2
        shift = lambda x: _turn((0, 0, 1), 0, (x, 0, 0))                       # noqa: E731
        vol = lambda o, e, M: SimpleNamespace(is_model=True, object_id=o, extruder=e, component_matrix=M,  # noqa: E731
                                              member="3D/Objects/o.model", part_id=o * 10 + e)
        project = SimpleNamespace(
            path=None, filament=lambda e: {"colour": {red: "#ff0000", blue: "#0000FF"}[e]},
            volumes=[vol(1, red, shift(0)), vol(1, blue, shift(5)),          # red, then blue on its right
                     vol(2, red, shift(100)), vol(2, blue, shift(105)),      # the same, elsewhere on the plate
                     vol(3, red, shift(0)), vol(3, blue, shift(-7))])        # red, then blue further off
        looks = graph.part_looks(project)
        self.assertEqual(looks[1], looks[2])
        self.assertNotEqual(looks[1], looks[3])
        self.assertEqual([look[0] for look in looks[1]], ["#FF0000", "#0000FF"])
        # the same colour in another material (a TPU insert beside a PLA one) is another look
        project.filament = lambda e: {"colour": "#FF0000", "type": {red: "PLA", blue: "TPU"}[e], "profile": None}
        project.volumes = [vol(4, red, shift(0)), vol(5, blue, shift(0)), vol(6, red, shift(30))]
        looks = graph.part_looks(project)
        self.assertNotEqual(looks[4], looks[5])
        self.assertEqual(looks[4], looks[6])
        # the place is read from the placed surface, however the file encodes it
        square = (np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float), np.array([[0, 1, 2], [0, 2, 3]]))
        fine = (np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [.5, .5, 0], [9, 9, 9]], float),   # + unused
                np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]))
        strip = (np.array([[-.5, .25, 0], [1.5, .25, 0], [1.5, .75, 0], [-.5, .75, 0]], float), square[1])
        mesh = lambda vf, d=0, k=1: SimpleNamespace(vertices=vf[0] * k + d, faces=vf[1])       # noqa: E731
        meshed = lambda o, e, M, m: SimpleNamespace(**vars(vol(o, e, M)), mesh=m)               # noqa: E731
        scale = lambda k, x=0: np.diag([k, k, k, 1.0]) @ shift(x)                             # noqa: E731
        project.filament = lambda e: {"colour": {red: "#ff0000", blue: "#0000FF"}[e]}
        project.volumes = [meshed(7, red, shift(0), mesh(square)), meshed(7, blue, shift(5), mesh(square)),
                           # the offset baked into the vertices, on a finer triangulation with an unused vertex
                           meshed(8, red, shift(50), mesh(square)), meshed(8, blue, shift(50), mesh(fine, (5, 0, 0))),
                           # blue elsewhere; a twice-scaled part with the scale in the components or the vertices
                           meshed(9, red, shift(50), mesh(square)), meshed(9, blue, shift(50), mesh(square, (-6, 0, 0))),
                           meshed(10, red, scale(2), mesh(square)), meshed(10, blue, scale(2, 5), mesh(square)),
                           meshed(11, red, shift(0), mesh(square, 0, 2)), meshed(11, blue, shift(0), mesh(square, (10, 0, 0), 2)),
                           # blue another shape whose centre lands where 7's does
                           meshed(12, red, shift(0), mesh(square)), meshed(12, blue, shift(5), mesh(strip))]
        looks = graph.part_looks(project)
        self.assertEqual(looks[7], looks[8])
        self.assertNotEqual(looks[7], looks[9])
        self.assertEqual(looks[10], looks[11])
        self.assertNotEqual(looks[7], looks[12])

    def test_a_tree_whose_chains_cannot_hang_is_no_alternative(self):
        self.best = self.state(np.eye(4), 10.0, more=(3,))
        self.samples[3] = self.samples[1]
        other = self.state(_turn((0, 0, 1), 0, (5.0, 0, 0)), 9.8, more=(3,), on=3)
        out = graph.close_alternatives([self.best, other], self.best, [1], self.samples, settle=lambda s: None)
        self.assertEqual(out, [])
        settled = lambda s: {**s, "poses": {**s["poses"], 2: _turn((0, 0, 1), 0, (9.0, 0, 0))}}    # hung lower
        out = graph.close_alternatives([self.best, other], self.best, [1], self.samples, settle=settled)
        self.assertGreater(out[0]["moved_mm"][0], 7.0)                     # compared as it ends up
        calls = []
        same_pair = self.state(_turn((0, 0, 1), 0, (5.0, 0, 0)), 9.9, more=(3,))
        graph.close_alternatives([self.best] + [same_pair] * 3 + [other] * 6, self.best, [1], self.samples,
                                 settle=lambda s: calls.append(s) or None)
        self.assertEqual(len(calls), graph.AMBIGUOUS_SETTLES)              # only trees that rejoin a part, a few

    def test_without_chains_to_hang_every_close_tree_is_compared(self):
        self.best = self.state(np.eye(4), 10.0, more=(3,))
        self.samples[3] = self.samples[1]
        spun = self.state(_turn((0, 0, 1), 90), 10.0, more=(3,), on=3)     # rejoined, but fills the same space
        other = self.state(_turn((0, 0, 1), 0, (5.0, 0, 0)), 9.8, more=(3,), on=3)
        states = [self.best] + [spun] * (graph.AMBIGUOUS_SETTLES + 1) + [other]
        self.assertEqual([a["parts"] for a in graph.close_alternatives(states, self.best, [1], self.samples)], [[2]])
        self.assertEqual(graph.close_alternatives(states, self.best, [1], self.samples, settle=lambda s: s), [])
        # a chain elsewhere in the beam caps only the trees that hold it: chainless ones are all compared
        out = graph.close_alternatives(states, self.best, [1], self.samples, settle=lambda s: s, hangs=lambda s: False)
        self.assertEqual([a["parts"] for a in out], [[2]])

    def test_a_part_turned_about_its_own_symmetry_is_the_same_arrangement(self):
        self.best = self.state(np.eye(4), 10.0, more=(3,))
        self.samples[3] = self.samples[1]
        spun, flipped = _turn((0, 0, 1), 90), _turn((1, 0, 0), 180)        # about its axis; end for end
        self.assertEqual(self.alternatives(self.state(spun, 10.0, more=(3,), on=3),
                                           self.state(flipped, 10.0, more=(3,), on=3)), [])
        tipped = _turn((1, 0, 0), 90)                                       # lying down: elsewhere
        self.assertEqual([a["parts"] for a in self.alternatives(self.state(tipped, 10.0, more=(3,), on=3))], [[2]])

    def test_only_trees_as_complete_and_within_the_margin_count(self):
        moved = _turn((0, 0, 1), 0, (5.0, 0, 0))
        self.best = self.state(np.eye(4), 10.0, more=(3,))
        self.samples[3] = self.samples[1]
        self.assertEqual(self.alternatives(self.state(moved, 10.0 - graph.AMBIGUOUS_MARGIN - 0.1, more=(3,), on=3)),
                         [])
        self.assertEqual(self.alternatives(self.state(moved, 10.0 + graph.AMBIGUOUS_MARGIN + 0.1, more=(3,), on=3)),
                         [])                                                # far better, kept out for fewer proofs
        self.assertEqual(self.alternatives(self.state(moved, 10.0, on=3)), [])           # attaches fewer parts
        self.assertEqual(self.alternatives(self.state(moved, 10.0, more=(3,), on=3), exempt={2}), [])

    def test_a_close_alternative_makes_the_graph_result_a_judgment(self):
        g = fake_graph()
        g["close_alternatives"] = [{"parts": [102], "moved_mm": [6.1], "score": 16.43, "chosen_score": 16.67}]
        r = GraphPipelineTests.run_with(self, g)
        self.assertEqual((r["status"], r["accepted"]), ("needs_judgment", False))
        self.assertIn("[102] at 16.43 against 16.67", r["judgment_items"][0])

    def test_a_rod_end_meets_a_pocket_a_peg_or_a_flat_face_square_to_it(self):
        tip = np.array([[0.0, 0.0, -0.5], [0.4, 0.0, -0.6]])               # just below the piece, rod hangs -Z
        down = np.array([0.0, 0.0, -1.0])
        pocket = graph.Port(np.array([0, 0, 2.0]), np.zeros(3), down, 1.0, 3.0, 9.0, np.array([[0, 0, 1.0]]))
        peg = graph.Peg(np.array([0, 0, -1.5]), down, np.zeros(3), 3.0, 0.5, 2.4, np.array([[0, 0, -0.8], [0, 0, -2.9]]))
        face = graph.flat_faces(box((8, 8, 4), origin=(-4, -4, 0)), (), min_area=graph.ROD_FACE_MM2)
        self.assertEqual(graph.rod_end_site(tip, down, [pocket], [], face), "pocket")
        self.assertEqual(graph.rod_end_site(tip, down, [], [peg], face), "peg")
        stub = graph.Peg(np.array([0, 0, -0.4]), down, np.zeros(3), 0.8, 0.5, 0.6, np.array([[0, 0, -0.8]]))
        self.assertIsNone(graph.rod_end_site(tip, down, [], [stub], []))   # against its end face, not into it
        across = graph.Peg(np.array([3.0, 0, -0.8]), np.array([1.0, 0, 0]), np.array([0, 0, -0.8]), 6.0, 0.5, 4.7,
                           np.array([[0.5, 0, -0.8]]))                      # a protrusion beside the end, not into it
        self.assertIsNone(graph.rod_end_site(tip, down, [], [across], [], section=3.0))
        wide = graph.Peg(peg.centre, down, peg.base, 2.0, 3.0, 56.0, peg.points)  # wider than the rod's end
        self.assertIsNone(graph.rod_end_site(tip, down, [], [wide], [], section=3.0))
        self.assertEqual(graph.rod_end_site(tip, down, [], [wide], face, section=30.0), "peg")
        self.assertEqual(graph.rod_end_site(tip, down, [], [], face, section=4.0), "flat face")
        self.assertIsNone(graph.rod_end_site(tip, down, [], [], face, section=100.0))   # smaller than the rod
        self.assertIsNone(graph.rod_end_site(tip + [10.0, 0, 0], down, [], [], face))   # off the face
        self.assertIsNone(graph.rod_end_site(tip, np.array([1.0, 0, 0]), [], [], face))  # the face is not square to it
        self.assertIsNone(graph.rod_end_site(tip[:0], down, [pocket], [peg], face))      # nothing within reach

    def test_a_peg_in_no_pocket_is_not_solid(self):
        # contact and lining around a pocket the peg is not in score above TRUSTED_JOINT, yet prove no joint
        edge = {"child": 2, "parent": 1, "source": "joint", "score": 2.2}
        empty = {**edge, "evidence": {"kind": "peg-pocket", "fill_child_pocket": 0.0, "fill_parent_pocket": 0.0}}
        filled = {**edge, "evidence": {"kind": "peg-pocket", "fill_child_pocket": 0.0, "fill_parent_pocket": 0.7}}
        flipped = {**edge, "evidence": {"kind": "pocket-peg", "fill_child_pocket": 0.0, "fill_parent_pocket": 0.9}}
        holes = {**edge, "evidence": {"kind": "pocket-pocket", "fill_child_pocket": 0.0, "fill_parent_pocket": 0.0}}
        self.assertEqual(graph.weak_edges([empty, filled, flipped, holes]), [empty, flipped])
        self.assertFalse(graph.proven(empty))
        self.assertTrue(graph.proven(filled))
        self.assertTrue(graph.proven(holes))                                 # two dowel holes: no peg to fill them
        g = fake_graph()
        g["edges"] = [empty]
        r = GraphPipelineTests.run_with(self, g)
        self.assertEqual(r["status"], "needs_judgment")
        self.assertTrue(any("its peg in no pocket" in j for j in r["judgment_items"]), r["judgment_items"])

    def test_a_tree_ties_a_placement_that_trusted_a_layout(self):
        gr = {"status": "needs_judgment", "judgment_items": ["unattached"], "root_report": {}}
        self.assertFalse(pipeline._graph_wins(gr, "needs_judgment"))
        laid = {**gr, "root_report": {"layout": [[14, 26]]}}
        self.assertTrue(pipeline._graph_wins(laid, "needs_judgment"))
        self.assertFalse(pipeline._graph_wins(laid, "solved"))
        self.assertTrue(pipeline._graph_wins({**gr, "status": "solved", "judgment_items": []}, "needs_judgment"))

    def test_a_joint_holds_a_part_in_the_verdict_only_from_trusted_joint(self):
        # the threshold benchmark: tree joints between SOLID and TRUSTED_JOINT were right 1 time in 42, so the verdict
        # names them (their own item); they still anchor the search, and a cut keeps SOLID
        ev = {"kind": "peg-pocket", "fill_child_pocket": 0.0, "fill_parent_pocket": 0.7}
        middling = {"child": 102, "parent": 101, "source": "joint", "score": 1.5, "evidence": ev}
        strong = {**middling, "score": 2.1}
        twinned = {**middling, "score": 1.5 + graph.TWIN_BONUS, "evidence": {**ev, "structure": "twins"}}
        weak = {**middling, "score": 0.5}
        cut = {"child": 103, "parent": 101, "source": "cut", "score": 1.5, "evidence": {"connector": "peg"}}
        self.assertEqual(graph.untrusted_joints([middling, strong, twinned, weak, cut]), [middling, twinned])
        self.assertEqual(graph.weak_edges([middling, strong, twinned, weak, cut]), [weak])
        self.assertTrue(graph.proven(middling))
        g = fake_graph()
        g["edges"] = [middling]
        r = GraphPipelineTests.run_with(self, g)
        self.assertEqual(r["status"], "needs_judgment")
        self.assertEqual(r["judgment_items"], ["joints under the 2.0 a joint needs to hold a part on its own: "
                                               "102 on 101 (joint 1.50)"])
        # that item alone does not hand the result back to the stage before (a placement the tree improved on) ...
        self.assertEqual(pipeline._choice_rank(r), pipeline.STATUS_RANK["solved"])
        # ... any other item does
        self.assertEqual(pipeline._choice_rank({**r, "judgment_items": r["judgment_items"] + ["other"]}),
                         pipeline.STATUS_RANK["needs_judgment"])

    def test_a_rod_meeting_nothing_is_not_solid(self):
        edge = {"child": 102, "parent": 101, "source": "bridge", "score": 1.4}
        self.assertEqual(graph.weak_edges([{**edge, "evidence": {"meets": "pocket"}}]), [])
        self.assertEqual(graph.weak_edges([{**edge, "evidence": {}}]), [])   # recorded before the rule
        weak = {**edge, "evidence": {"meets": None}}
        self.assertEqual(graph.weak_edges([weak]), [weak])
        self.assertFalse(graph.proven(weak))                               # nor proof while the tree is chosen
        self.assertTrue(graph.proven({**edge, "evidence": {"meets": "peg"}}))
        g = fake_graph()
        g["edges"] = [weak]
        r = GraphPipelineTests.run_with(self, g)
        self.assertEqual(r["status"], "needs_judgment")
        self.assertIn("102 on 101 (a rod's end meeting no pocket, peg or flat face)", r["judgment_items"][0])

    def test_a_rod_is_turned_the_way_round_its_ends_meet_something(self):
        # a rod with a collar at one end only, which alone fits the handle's pocket: either way round spans the gap
        # equally well, and the way round whose end meets the pocket is the one offered
        from p3d.mesh.model import Mesh
        handle, weight = box((4, 4, 4), origin=(-2, -2, 0)), box((6, 6, 6), origin=(-3, -3, -39.6))
        sites = lambda o: (["pocket"] if o == 1 else [], [], [])

        def collar_in_pocket(tip, out_of, pockets, pegs, faces, section=0.0):
            across = tip - np.outer(tip @ out_of, out_of)
            return "pocket" if pockets and np.ptp(across, axis=0).max() > 2.6 else None
        for collar_z in (-2.8, -32.8):                                      # the collar at either end
            rod = Mesh.concatenate([box((2, 2, 32), origin=(-1, -1, -32.8)), box((1, 1, 2), origin=(1, -0.5, collar_z))])
            meshes = {1: handle, 2: rod, 3: weight}
            fields = {o: SDF(m, voxel=0.25) for o, m in meshes.items()}
            samples = {o: graph.boundary_samples(m, (), 1500, seed=o) for o, m in meshes.items()}
            samples[2] = (samples[2][0] + [20.0, 5.0, 0.0], samples[2][1])
            with patch.object(graph, "rod_end_site", collar_in_pocket):
                cands = graph.rod_candidates([2], [[1, 3]], fields, samples, sites)
            meets = {(c.child, c.parent): c.evidence["meets"] for c in cands}
            self.assertEqual(meets[(2, 1)], "pocket", collar_z)

    def test_a_rod_is_spun_until_its_collar_meets_the_pocket(self):
        # the collar fits the handle's pocket only on one side: every spin spans the gap alike, and the spin whose
        # collar lands there is the one offered
        from p3d.mesh.model import Mesh
        handle, weight = box((4, 4, 4), origin=(-2, -2, 0)), box((6, 6, 6), origin=(-3, -3, -39.6))
        sites = lambda o: (["pocket"] if o == 1 else [], [], [])

        def collar_on_minus_y(tip, out_of, pockets, pegs, faces, section=0.0):
            return "pocket" if pockets and len(tip) and tip[:, 1].min() < -1.6 else None
        rod = Mesh.concatenate([box((2, 2, 32), origin=(-1, -1, -32.8)), box((1, 1, 2), origin=(1, -0.5, -2.8))])
        meshes = {1: handle, 2: rod, 3: weight}
        fields = {o: SDF(m, voxel=0.25) for o, m in meshes.items()}
        samples = {o: graph.boundary_samples(m, (), 1500, seed=o) for o, m in meshes.items()}
        samples[2] = (samples[2][0] + [20.0, 5.0, 0.0], samples[2][1])
        with patch.object(graph, "rod_end_site", collar_on_minus_y):
            cands = graph.rod_candidates([2], [[1, 3]], fields, samples, sites)
        self.assertEqual({(c.child, c.parent): c.evidence["meets"] for c in cands}[(2, 1)], "pocket")

    def test_rod_candidates_record_what_each_end_meets(self):
        t = RodTests()
        t.setUp()
        moved = {**t.samples, 2: (t.samples[2][0] + [20.0, 5.0, 0.0], t.samples[2][1])}
        meshes = {1: t.handle, 3: t.weight}
        faces = lambda o: ([], [], graph.flat_faces(meshes[o], (), min_area=graph.ROD_FACE_MM2))
        meets = {(c.child, c.parent): c.evidence["meets"]
                 for c in graph.rod_candidates([2], [[1, 3]], t.fields, moved, faces)}
        self.assertEqual(meets, {(2, 1): "flat face", (1, 2): "flat face", (2, 3): "flat face", (3, 2): "flat face"})
        bare = lambda o: ([], [], [])                                        # a gap of the right length, no seat
        self.assertEqual({c.evidence["meets"] for c in graph.rod_candidates([2], [[1, 3]], t.fields, moved, bare)},
                         {None})


def _posed_at(sample, t):
    M = np.eye(4)
    M[:3, 3] = t
    return graph._posed(sample, M)
