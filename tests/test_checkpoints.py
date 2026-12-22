"""Checkpointed reports: a run killed or failing part way keeps what finished, never labelled accepted."""
import json
from collections import OrderedDict
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from p3d.assembly.pipeline import STATUS_RANK, Checkpoint, assemble_project
from p3d.fsutil import emit_json
from p3d.threemf.bambu_project import BambuProject
from p3d.verify.ladder import LEVELS, run_ladder
from tests.helpers import write_bambu_like_3mf, write_box_stl


class AssemblyCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.path = write_bambu_like_3mf(self.root / "synthetic.3mf")
        project = BambuProject(str(self.path), include_modifiers=True)
        self.grouped = dict(method="loose parts + rigid placement", status="solved", groups=[{"body": "group0"}],
                            poses={v.object_id: v.build_matrix.copy() for v in project.volumes}, volume_poses={},
                            validation={"components": 1}, ambiguous_groups=[], failures=[], seconds=1.0)

    def report(self, out):
        return json.loads((self.root / out / "assembly-report.json").read_text())

    def test_a_run_stopped_in_preview_export_keeps_an_incomplete_checkpoint(self):
        with patch("p3d.assembly.grouped.assemble_grouped", return_value=self.grouped), \
             patch("p3d.assembly.pipeline._write_preview", side_effect=MemoryError("killed")):
            with self.assertRaises(MemoryError):
                assemble_project(str(self.path), str(self.root / "o"), log=lambda *a: None)
        r = self.report("o")
        self.assertEqual((r["status"], r["accepted"], r["stage"]), ("incomplete", False, "preview export"))
        self.assertEqual(r["placement"]["status"], "solved")        # what the finished stage decided
        self.assertEqual(r["placement"]["groups"], [{"body": "group0"}])
        self.assertEqual([s["stage"] for s in r["stages"]], ["load", "placement", "placement result", "preview export"])
        self.assertTrue(all("seconds" in s for s in r["stages"][:-1]))
        self.assertNotIn("poses", r)
        # the finished run replaces the checkpoint with its verdict
        with patch("p3d.assembly.grouped.assemble_grouped", return_value=self.grouped):
            done = assemble_project(str(self.path), str(self.root / "o"), log=lambda *a: None)
        r = self.report("o")
        self.assertEqual((r["status"], r["accepted"]), ("solved", True))
        self.assertNotIn("stage", r)
        self.assertEqual(r["stages"][-1]["stage"], "preview export")
        self.assertEqual(r["poses"], done["poses"])
        self.assertFalse([p for p in (self.root / "o").iterdir() if p.name.endswith(".tmp")])

    def test_an_earlier_verdict_is_replaced_before_any_work(self):
        emit_json({"status": "solved", "accepted": True}, self.root / "o" / "assembly-report.json")
        with patch("p3d.assembly.pipeline.BambuProject", side_effect=MemoryError("killed")):
            with self.assertRaises(MemoryError):
                assemble_project(str(self.path), str(self.root / "o"), log=lambda *a: None)
        r = self.report("o")
        self.assertEqual((r["status"], r["accepted"], r["stage"]), ("incomplete", False, "load"))

    def test_a_checkpoint_never_carries_a_verdict(self):
        cp = Checkpoint(self.root / "o", 0.0)
        cp("graph", status="solved", accepted=True, placement={"status": "solved"})
        r = self.report("o")
        self.assertEqual((r["status"], r["accepted"]), ("incomplete", False))
        self.assertLess(STATUS_RANK["incomplete"], min(v for k, v in STATUS_RANK.items() if k != "incomplete"))


    def run_graph_stopped(self, graph, placement=None, log=lambda *a: None, searching=None):
        """A run whose placement failed and whose graph drawing was killed (or, with ``searching``, the graph
        itself after reporting that progress); returns the checkpointed report."""
        failed = {**self.grouped, "method": "saved frame groups + rigid placement", "status": "failed",
                  "failures": ["group0 collides with group1"], **(placement or {})}

        def graph_run(project, log=None, export=None, audit=True, progress=None):
            if searching is not None:
                progress(searching)
                raise MemoryError("killed")
            Path(export).parent.mkdir(parents=True, exist_ok=True)
            Path(export).write_text(json.dumps({"nodes": [], "candidates": []}))
            return {"W": {}, "node_world": {}, **graph}
        with patch("p3d.assembly.grouped.assemble_grouped", return_value=failed), \
             patch("p3d.assembly.graph.assemble_graph", side_effect=graph_run), \
             patch("p3d.assembly.graph_view.write_graph_html", side_effect=MemoryError("killed")):
            try:
                assemble_project(str(self.path), str(self.root / "o"), log=log, graph_out=str(self.root / "g"))
            except MemoryError:
                pass
        return self.report("o")

    def test_a_run_stopped_drawing_the_graph_keeps_the_graph_verdict(self):
        from tests.test_graph_engine import fake_graph
        r = self.run_graph_stopped(fake_graph())
        self.assertEqual((r["status"], r["accepted"], r["stage"]), ("incomplete", False, "assembly graph result"))
        self.assertEqual(r["placement"]["status"], "failed")
        self.assertEqual((r["graph_stage"]["status"], r["graph_stage"]["root"]), ("solved", [101]))
        self.assertEqual(r["graph_stage"]["components"], [[101, 102]])

    def test_a_run_stopped_in_the_joint_searches_keeps_the_searches_done(self):
        done = {"joint_searches": [{"part": 102, "pass": "first", "seconds": 31.0, "candidates": 4,
                                    "stages": {"coarse": {"seconds": 20.0, "tried": 900}}}], "remaining": [103]}
        r = self.run_graph_stopped({}, searching=done)
        self.assertEqual((r["status"], r["stage"]), ("incomplete", "assembly graph"))
        self.assertEqual(r["graph_progress"], done)
        self.assertEqual([s["stage"] for s in r["stages"]][-1], "assembly graph")   # progress adds no stage

    def test_the_graph_checkpoint_keeps_placement_items_the_graph_does_not_check(self):
        from tests.test_graph_engine import fake_graph
        r = self.run_graph_stopped(fake_graph(), placement={"unresolved_cuts": ["101 pocket meets no peg"]})
        self.assertEqual(r["graph_stage"]["status"], "needs_judgment")
        self.assertIn("101 pocket meets no peg", r["graph_stage"]["judgment_items"])

    def test_an_unsolved_graph_is_checkpointed(self):
        from tests.test_graph_engine import fake_graph
        def killed_after_the_graph(*a):   # an unsolved graph draws nothing: the run is stopped right after it
            if any("assembly graph: unsolved" in str(m) for m in a):
                raise MemoryError("killed")
        r = self.run_graph_stopped({**fake_graph(), "unsolved": "no trusted core"}, log=killed_after_the_graph)
        self.assertEqual(r["stage"], "assembly graph result")
        self.assertEqual((r["graph_stage"]["status"], r["graph_stage"]["reason"]), ("unsolved", "no trusted core"))


class LadderCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.stl = str(write_box_stl(self.root / "b.stl"))

    def test_completed_levels_survive_a_later_level_that_raises(self):
        with patch("p3d.verify.ladder.bedcontact.bed_contact", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                run_ladder(self.stl, str(self.root / "o"), render=False)
        r = json.loads((self.root / "o" / "ladder.json").read_text())
        self.assertEqual((r["status"], r["stage"]), ("incomplete", "layer_behavior"))
        self.assertEqual([lv["level"] for lv in r["levels"]], LEVELS[:5])
        self.assertEqual(r["levels_not_reached"], ["layer_behavior", "native_application"])
        self.assertTrue(set(r["levels_not_reached"]) <= set(r["levels_partial_or_not_run"]))
        self.assertIn("boom", r["error"])
        self.assertEqual([p["level"] for p in r["progress"]], LEVELS[:5])

    def test_a_finished_ladder_is_complete(self):
        r = run_ladder(self.stl, str(self.root / "o"), render=False)
        self.assertEqual(r["status"], "complete")
        self.assertNotIn("stage", r)
        self.assertEqual(json.loads((self.root / "o" / "ladder.json").read_text())["levels"], r["levels"])

    def test_preflight_names_an_incomplete_ladder_as_a_gap(self):
        from p3d.preflight.record import build_preflight
        with patch("p3d.verify.ladder.bedcontact.bed_contact", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                run_ladder(self.stl, str(self.root / "o"), render=False)
        ladder = json.loads((self.root / "o" / "ladder.json").read_text())
        record = build_preflight(self.stl, {}, str(self.root / "pf"), ladder=ladder)
        self.assertTrue(any("did not finish" in g for g in record["unresolved_gaps"]))


    def test_an_earlier_complete_ladder_is_replaced_before_hashing(self):
        run_ladder(self.stl, str(self.root / "o"), render=False)
        seen = []

        def killed_while_hashing(src):                  # what a run killed here would leave on disk
            seen.append(json.loads((self.root / "o" / "ladder.json").read_text()))
            raise OSError("gone")
        with patch("p3d.verify.ladder.source_record", side_effect=killed_while_hashing):
            with self.assertRaises(OSError):
                run_ladder(self.stl, str(self.root / "o"), render=False)
        self.assertEqual((seen[0]["status"], seen[0]["stage"], seen[0]["source"]), ("incomplete", "freshness", None))

    def test_an_earlier_complete_ladder_is_replaced_before_the_native_slice(self):
        from p3d.cli import main
        run_ladder(self.stl, str(self.root / "o"), render=False)
        with patch("p3d.tools.bambu_studio.info", side_effect=RuntimeError("killed")):
            with self.assertRaises(RuntimeError):
                main(["verify", self.stl, "--out", str(self.root / "o"), "--slice-project", self.stl, "--no-render"])
        r = json.loads((self.root / "o" / "ladder.json").read_text())
        self.assertEqual((r["status"], r["source"], r["levels"]), ("incomplete", None, []))
        self.assertEqual(r["levels_not_reached"], LEVELS)

    def test_an_earlier_complete_ladder_is_replaced_before_a_bad_contract_is_read(self):
        from p3d.cli import main
        run_ladder(self.stl, str(self.root / "o"), render=False)
        (self.root / "bad.json").write_text("{not json")
        code = main(["verify", self.stl, "--out", str(self.root / "o"), "--contract", str(self.root / "bad.json"),
                     "--no-render"])
        self.assertEqual(code, 2)                                   # the CLI reports the bad input
        r = json.loads((self.root / "o" / "ladder.json").read_text())
        self.assertEqual((r["status"], r["levels"]), ("incomplete", []))

    def test_the_agent_verify_tool_replaces_an_earlier_ladder_before_the_native_slice(self):
        from p3d.agent.tools import Workspace, build_tools
        from p3d.config import Config
        ws = Workspace(str(self.root))
        _, handlers = build_tools(ws, Config.load())
        stl = Path(self.stl).name
        run_ladder(self.stl, str(self.root / "work" / f"ladder-{Path(stl).stem}"), render=False)
        with patch("p3d.tools.bambu_studio.info", side_effect=RuntimeError("killed")):
            with self.assertRaises(RuntimeError):
                handlers["verify"](source=stl, native_slice=True, render=False)
        r = json.loads((self.root / "work" / f"ladder-{Path(stl).stem}" / "ladder.json").read_text())
        self.assertEqual((r["status"], r["levels"]), ("incomplete", []))

    def test_preflight_takes_a_sourceless_checkpoint_as_a_gap(self):
        from p3d.preflight.record import build_preflight
        with patch("p3d.verify.ladder.source_record", side_effect=OSError("gone")):
            with self.assertRaises(OSError):
                run_ladder(self.stl, str(self.root / "o"), render=False)
        ladder = json.loads((self.root / "o" / "ladder.json").read_text())
        record = build_preflight(self.stl, {}, str(self.root / "pf"), ladder=ladder)
        gaps = record["unresolved_gaps"]
        self.assertTrue(any("did not finish" in g for g in gaps))
        self.assertTrue(any("not produced for this artifact hash" in g for g in gaps))


class CacheBytesTests(unittest.TestCase):
    def test_the_surface_index_cache_is_bounded_in_bytes(self):
        from p3d.mesh import distance
        from tests.helpers import box
        a, b = box((10, 10, 10)), box((20, 5, 5))
        with patch.object(distance, "_INDEX", OrderedDict()), patch.object(distance, "_INDEX_BYTES", {}):
            first = distance.surface_index(a)
            self.assertGreater(distance.index_cache_bytes(), 0)
            with patch.object(distance, "INDEX_BYTES", distance.index_cache_bytes()):
                distance.surface_index(b)                      # over the byte bound: the oldest entry goes
                self.assertEqual(len(distance._INDEX), 1)
                self.assertIsNot(distance.surface_index(a), first)


if __name__ == "__main__":
    unittest.main()


class StampTests(unittest.TestCase):
    def test_progress_lines_show_resident_memory_now_next_to_the_peak(self):
        from unittest.mock import patch
        from p3d import telemetry
        lines = []
        with patch.object(telemetry, "peak_mb", return_value=2048.0), patch.object(telemetry, "rss_mb", return_value=900.0):
            telemetry.stamp(lambda *a: lines.append(" ".join(a)), 0.0)("graph: root")
        self.assertIn("2048MB (now 900MB)] graph: root", lines[0])
