import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from p3d.agent.engine import run_agent
from p3d.agent.tools import MAX_TOOL_CHARS, Workspace, build_tools, dispatch, fit_json
from p3d.config import Config
from tests.helpers import temp_dir, write_box_stl


def block(**kw):
    return types.SimpleNamespace(**kw)


class FakeClient:
    """Scripted stand-in for the Anthropic client: one tool call, then a final answer."""

    def __init__(self, script):
        self.script = list(script)
        self.seen = []
        self.messages = types.SimpleNamespace(create=self.create)

    def create(self, **kw):
        self.seen.append(kw)
        return self.script.pop(0)


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.root = temp_dir(self)
        self.ws = Workspace(str(self.root))
        self.tools, self.handlers = build_tools(self.ws, Config.load())

    def test_no_printer_or_protected_tool_exists(self):
        names = {t["name"] for t in self.tools}
        for banned in ("submit", "print", "camera", "light", "readonly", "control", "nozzle"):
            self.assertFalse(any(banned in n for n in names), banned)

    def test_workspace_confinement(self):
        with self.assertRaises(PermissionError):
            self.ws.resolve("/etc/passwd")
        text, err = dispatch(self.handlers, "write_file", {"path": "../evil.scad", "content": "x"})
        self.assertTrue(err)
        text, err = dispatch(self.handlers, "write_file", {"path": "src/x.scad", "content": "x"})
        self.assertTrue(err and "work/" in text)

    def test_write_never_overwrites(self):
        ok, err = dispatch(self.handlers, "write_file", {"path": "work/a.scad", "content": "cube(1);"})
        self.assertFalse(err)
        _, err = dispatch(self.handlers, "write_file", {"path": "work/a.scad", "content": "cube(2);"})
        self.assertTrue(err)
        self.assertEqual((self.root / "work/a.scad").read_text(), "cube(1);")

    def test_tool_loop_end_to_end_with_fake_client(self):
        write_box_stl(self.root / "work" / "part.stl", (5, 6, 7))
        client = FakeClient([
            block(stop_reason="tool_use", content=[
                block(type="text", text="Measuring."),
                block(type="tool_use", id="t1", name="mesh_report", input={"path": "work/part.stl"})]),
            block(stop_reason="end_turn", content=[block(type="text", text="done")]),
        ])
        out = []
        msgs = run_agent("measure it", str(self.root), client=client, on_text=out.append, on_tool=lambda *a: None)
        result = msgs[2]["content"][0]
        self.assertFalse(result["is_error"])
        self.assertEqual(json.loads(result["content"])["combined"]["extents"], [5.0, 6.0, 7.0])
        self.assertEqual(out, ["Measuring.", "done"])
        system = client.seen[0]["system"]
        self.assertIn("PREFLIGHT ONLY", system)
        self.assertIn("verification ladder", system.lower())

    def test_tool_errors_go_back_to_the_model(self):
        text, err = dispatch(self.handlers, "mesh_report", {"path": "nope.stl"})
        self.assertTrue(err)


class AssembleToolTests(unittest.TestCase):
    """The ``assemble_project`` tool tells the model why a result is not accepted, and its output stays valid JSON."""

    REPORT = {"accepted": False, "status": "needs_judgment", "method": "graph",
              "judgment_items": ["arm#3 inside body#1: up to 0.4 mm - check this fit"],
              "failures": [], "unattached": ["pin#7"], "preview": "/x/p-assembled-preview.3mf",
              "graph": {"after": {"components": 1}}, "poses": {"1": [[1, 0, 0, 0]] * 4},
              "penetration_audit": [{"part": f"p#{i}", "inside": "body#1", "max_depth_mm": 0.1, "fraction": 0.01}
                                    for i in range(5000)]}

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ws = Workspace(str(self.root))
        self.tools, self.handlers = build_tools(self.ws, Config.load())
        (self.root / "work" / "p.3mf").write_bytes(b"")

    def run_tool(self, report):
        with mock.patch("p3d.assembly.pipeline.assemble_project", return_value=report):
            text, err = dispatch(self.handlers, "assemble_project", {"project": "work/p.3mf"})
        self.assertFalse(err, text)
        self.assertLessEqual(len(text), MAX_TOOL_CHARS)
        return json.loads(text)                     # never cut mid-document

    def test_verdict_is_passed_through_and_bulk_is_summarised(self):
        out = self.run_tool(self.REPORT)
        for k in ("accepted", "status", "judgment_items", "failures", "unattached", "preview"):
            self.assertEqual(out[k], self.REPORT[k], k)
        self.assertTrue(out["report"].endswith("assembly-report.json"))
        self.assertNotIn("poses", out)
        self.assertTrue(out["output_shortened"])
        self.assertLess(len(out["penetration_audit"]), 5000)
        self.assertIn("more omitted", out["penetration_audit"][-1])

    def test_small_result_is_returned_whole(self):
        report = {k: v for k, v in self.REPORT.items() if k != "penetration_audit"}
        report["failures"] = ["contact graph has 2 components (parts not all connected)"]
        out = self.run_tool(report)
        self.assertEqual(out["failures"], report["failures"])
        self.assertEqual(out["graph"], report["graph"])
        self.assertNotIn("output_shortened", out)

    def test_fit_json_always_gives_valid_json_within_the_limit(self):
        for value in ({"a": ["x" * 100] * 10_000}, ["y" * 5000] * 100, "z" * 100_000, {"k": {"n": list(range(10**5))}}):
            text = fit_json(value, limit=2000)
            self.assertLessEqual(len(text), 2000)
            json.loads(text)
        self.assertEqual(fit_json({"a": 1}), '{"a": 1}')

    def test_a_huge_mapping_is_cut_and_the_verdict_kept(self):
        outliers = {f"part_{i}": {"distance": i * 0.5, "reason": "far from every neighbour"} for i in range(5000)}
        value = {"status": "failed", "failures": ["2 parts unattached"], "report": "r.json", "outliers": outliers}
        out = json.loads(fit_json(value, limit=2000, keep=("status", "failures", "report")))
        self.assertEqual((out["status"], out["failures"], out["report"]), ("failed", ["2 parts unattached"], "r.json"))
        self.assertIn("more entries omitted", out["outliers"]["..."])
        many = {f"k{i}": i for i in range(20_000)}           # one mapping too big even with every value whole
        out = json.loads(fit_json({"status": "failed", "rest": many} | many, limit=500, keep=("status",)))
        self.assertEqual(out["status"], "failed")


if __name__ == "__main__":
    unittest.main()
