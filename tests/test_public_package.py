"""Offline checks of public data files and the optional model request boundary."""

import copy
import json
import shutil
import tomllib
import unittest
from pathlib import Path
from unittest import mock

from p3d import __version__
from p3d.agent.engine import run_agent
from p3d.agent.tools import Workspace, build_tools
from p3d.config import Config
from p3d.inventory import store
from p3d.knowledge import rules
from tests.helpers import temp_dir, write_box_stl
from tests.test_agent import FakeClient, block


class PublicDataTests(unittest.TestCase):
    def test_exact_resource_set(self):
        self.assertEqual(json.loads(store.DATA.read_text(encoding="utf-8")), {"items": []})
        sample = store.Inventory.load(store.EXAMPLE)
        self.assertEqual(set(sample.items), {"DEMO-SPACER", "DEMO-PIN", "DEMO-GAUGE"})
        self.assertEqual(len(rules.ladder()), 7)
        self.assertTrue(rules.rules_for(["inventory"], for_agent=True))
        for name in rules.list_docs():
            self.assertTrue(rules.read_doc(name, for_agent=True).strip())
        root = Path(__file__).resolve().parents[1]
        with (root / "pyproject.toml").open("rb") as f:
            manifest = tomllib.load(f)
        self.assertEqual(manifest["project"]["version"], __version__)
        settings = manifest["tool"]["setuptools"]
        self.assertFalse(settings["include-package-data"])
        expected = {"inventory/inventory.json", "inventory/example.json", "knowledge/data/rules.json"}
        expected.update(f"knowledge/data/{name}" for name in rules.list_docs())
        self.assertEqual(set(settings["package-data"]["p3d"]), expected)

    def test_empty_default_and_explicit_copy(self):
        inv = store.Inventory.load()
        self.assertFalse(inv.items)
        with self.assertRaises(ValueError):
            inv.save()
        target = temp_dir(self) / "stock.json"
        sample = store.Inventory.load(store.EXAMPLE)
        sample.save(target)
        private = store.Inventory.load(target)
        private.reserve("DEMO-PIN", 1)
        private.save()
        self.assertEqual(store.Inventory.load(target).get("DEMO-PIN").available, 2)
        self.assertEqual(store.Inventory.load(store.EXAMPLE).get("DEMO-PIN").available, 3)
        self.assertFalse(store.Inventory.load().items)

    def test_deny_writes_to_installed_data_and_aliases(self):
        # Stand in for an installed package. A regression must never touch real package files.
        root = temp_dir(self)
        pkg = root / "pkg" / "inventory"
        pkg.mkdir(parents=True)
        default = pkg / "inventory.json"
        default.write_text('{"items": []}')
        alias = root / "shortcut.json"
        alias.symlink_to(default)
        with mock.patch.object(store, "__file__", str(pkg / "store.py")):
            for path in (default, alias, pkg / "other.json"):
                with self.subTest(name=path.name), self.assertRaises(ValueError):
                    store.Inventory().save(path)
        self.assertEqual(default.read_text(), '{"items": []}')

    def test_local_notes_and_links_are_not_references(self):
        data = temp_dir(self)
        private = data / "private.md"
        private.write_text("local note")
        (data / "bambu-3mf.md").symlink_to(private)
        with mock.patch.object(rules, "DATA", data):
            self.assertNotIn("private.md", rules.list_docs())
            for name in ("private.md", str(private), "../private.md", "bambu-3mf.md", "rules.json"):
                with self.subTest(name=name), self.assertRaises(FileNotFoundError):
                    rules.read_doc(name)


class AgentPrivacyTests(unittest.TestCase):
    def test_external_tools_receive_only_the_task_workspace(self):
        root = temp_dir(self)
        cfg = Config(workspace_root=str(root))
        ws = Workspace(str(root / "task"))
        (ws.root / "model.scad").write_text("cube(1);")
        _, handlers = build_tools(ws, cfg)
        with mock.patch("p3d.tools.openscad.export") as export:
            handlers["openscad_export"]("model.scad", "work/model.stl")
        self.assertEqual(export.call_args.args[3].workspace_root, str(ws.root))
        self.assertEqual(cfg.workspace_root, str(root))

    def test_changed_system_guide_stops_before_first_request(self):
        root = temp_dir(self)
        data = root / "data"
        shutil.copytree(rules.DATA, data)
        (data / "SKILL.local-3d-printing.md").write_text("unshared local text")
        client = FakeClient([])
        with mock.patch.object(rules, "DATA", data), self.assertRaises(PermissionError):
            run_agent("review", str(root / "task"), cfg=Config(), client=client)
        self.assertFalse(client.seen)

    def test_fake_client_cannot_read_local_stock_or_extra_references(self):
        root = temp_dir(self)
        data = root / "data"
        shutil.copytree(rules.DATA, data)
        marker = "unshared-example-marker"
        (data / "personal.md").write_text(marker)
        (data / "automation-toolchain.md").write_text(marker)
        (data / "rules.json").write_text(json.dumps({"learned_defaults": [{"text": marker}]}))
        local = root / "inventory.json"
        local.write_text(json.dumps({"items": [{"id": "DEMO-PIN", "category": marker, "description": marker,
                                                 "open_verification": marker}]}))
        task = root / "task-é"
        task.mkdir()
        write_box_stl(task / "cube.stl")

        def call(identifier, tool, **params):
            return block(type="tool_use", id=identifier, name=tool, input=params)

        script = [
            block(stop_reason="tool_use", content=[
                call("extra", "read_reference", name="personal.md"),
                call("changed", "read_reference", name="automation-toolchain.md"),
                call("guide", "read_reference", name="component-inventory.md"),
                call("bom", "check_bom", bom=[{"id": "DEMO-PIN", "required_quantity": 1, "fit_critical": True}]),
                call("mesh", "mesh_report", path="cube.stl"),
                call("missing", "mesh_report", path="missing.stl"),
                call("changed_rules", "rules"),
            ]),
            block(stop_reason="end_turn", content=[]),
        ]
        client = FakeClient(script)
        original = client.messages.create

        def snapshot(**kwargs):
            return original(**copy.deepcopy(kwargs))

        client.messages.create = snapshot
        with mock.patch.object(store, "DATA", local), mock.patch.object(rules, "DATA", data):
            run_agent("measure a sample", str(task), cfg=Config(), client=client, on_tool=lambda *_: None)

        self.assertEqual(len(client.seen), 2)
        first, second = client.seen
        self.assertEqual(len(first["messages"]), 1)
        self.assertNotIn(rules.read_doc("component-inventory.md"), first["system"])
        tools = {t["name"]: t["input_schema"] for t in first["tools"]}
        self.assertEqual(tools["read_reference"]["properties"]["name"]["enum"], rules.list_docs())
        self.assertEqual(set(tools["check_bom"]["properties"]), {"bom"})
        results = second["messages"][-1]["content"]
        self.assertEqual([row["is_error"] for row in results], [True, True, False, False, False, True, True])
        self.assertEqual(json.loads(results[2]["content"]), rules.read_doc("component-inventory.md"))
        bom = json.loads(results[3]["content"])
        self.assertFalse(bom["buildable"])
        self.assertEqual(bom["lines"][0]["status"], "unknown_item")
        self.assertEqual(json.loads(results[4]["content"])["combined"]["extents"], [10, 20, 30])
        requests = json.dumps(client.seen, default=vars, ensure_ascii=False)
        self.assertNotIn(marker, requests)
        self.assertNotIn(str(root.resolve()), requests)


if __name__ == "__main__":
    unittest.main()
