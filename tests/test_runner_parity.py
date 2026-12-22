"""Behaviour carried over from the skills' own runner tests (test_openscad_cli.py / test_bambu_cli.py), Linux side."""

import contextlib
import io
import json
import os
import unittest
from pathlib import Path
from unittest import mock

from p3d.cli import main as cli
from p3d.config import Config
from p3d.tools import openscad
from p3d.tools.base import ToolUnavailable
from tests.helpers import temp_dir, write_box_stl, write_gcode_3mf


def script(directory: Path, name: str, body: str) -> str:
    path = directory / name
    path.write_text("#!/bin/sh\n" + body + "\n")
    path.chmod(0o700)
    return str(path)


class RunnerParityTests(unittest.TestCase):
    def setUp(self):
        self.ws = temp_dir(self).resolve()
        self.env = mock.patch.dict(os.environ, {"P3D_WORKSPACE_ROOT": str(self.ws), "P3D_SANDBOX": "none",
                                                "P3D_TOOLS_DIR": str(self.ws / ".tools")})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.cwd = os.getcwd()
        os.chdir(self.ws)
        self.addCleanup(os.chdir, self.cwd)

    def quiet(self, argv):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return cli(argv)

    def test_openscad_exit_code_passes_through(self):
        fake = script(self.ws, "openscad", "exit 23")
        with mock.patch.dict(os.environ, {"OPENSCAD_BIN": fake, "P3D_OPENSCAD_MODE": "native"}):
            self.assertEqual(self.quiet(["openscad", "-o", "a.stl", "a.scad"]), 23)

    def test_studio_exit_code_passes_through(self):
        fake = script(self.ws, "studio", "exit 23")
        with mock.patch.dict(os.environ, {"BAMBU_STUDIO_BIN": fake, "P3D_BAMBU_RUNTIME": "native"}):
            self.assertEqual(self.quiet(["bambu", "--datadir", str(self.ws / "d"), "--info", "m.3mf"]), 23)

    def test_non_docker_engine_cli_is_refused(self):
        fake = script(self.ws, "docker", 'echo "podman version 5.0.0"')
        cfg = Config.load()
        cfg.docker_bin = fake
        with self.assertRaises(ToolUnavailable) as ctx:
            openscad.container_command(["--version"], str(self.ws), cfg)
        self.assertEqual(ctx.exception.exit_code, 127)

    def test_studio_container_requires_local_image(self):
        from p3d.tools.bambu_studio import container_command
        cfg = Config.load()
        cfg.docker_bin = "/usr/bin/docker"
        cfg.workspace_root = str(self.ws)
        cmd = container_command(["--help"], str(self.ws / "data"), cfg, cwd=str(self.ws))
        self.assertIn("--pull=never", cmd)
        self.assertEqual(cmd[cmd.index("--network") + 1], "none")

    def test_openscad_container_argument_tail_and_mount(self):
        cfg = Config.load()
        cfg.docker_bin = "/usr/bin/docker"
        cmd = openscad.container_command(["-o", "a.stl", "-D", "w=3", "a.scad"], str(self.ws), cfg, check_runtime=False)
        self.assertEqual(cmd[-7:], [cfg.openscad_image, "openscad", "-o", "a.stl", "-D", "w=3", "a.scad"])
        self.assertIn(f"{self.ws}:{self.ws}:rw", cmd)
        self.assertEqual(cmd[cmd.index("--workdir") + 1], str(self.ws))
        with mock.patch("platform.machine", return_value="riscv64"):
            with self.assertRaises(ToolUnavailable) as ctx:
                openscad.container_command(["x"], str(self.ws), cfg, check_runtime=False)
        self.assertEqual(ctx.exception.exit_code, 2)

    def test_tool_report_exit_code_reflects_core_environment(self):
        self.assertEqual(self.quiet(["tool-report"]), 0)
        with mock.patch("p3d.tools.report.tool_report", return_value={"required_core_ok": False}):
            self.assertEqual(self.quiet(["tool-report"]), 1)


class NewAgentToolTests(unittest.TestCase):
    def test_evidence_and_mating_tools(self):
        from p3d.agent.tools import Workspace, build_tools
        ws = temp_dir(self)
        write_gcode_3mf(ws / "p.gcode.3mf")
        write_box_stl(ws / "parent.stl", (10, 10, 10))
        write_box_stl(ws / "child.stl", (10, 10, 5), (0, 0, 10))
        (ws / "expect.json").write_text(json.dumps({"layer_height": "0.2"}))
        tools, h = build_tools(Workspace(str(ws)), Config.load())
        names = {t["name"] for t in tools}
        self.assertTrue({"mating_plane", "gcode_report", "layer_render", "approval_bundle", "config_3mf"} <= names)
        r = h["gcode_report"]("p.gcode.3mf", expect_settings="expect.json")
        self.assertEqual(r["exit_code"], 0)
        self.assertTrue(r["result"]["settings_assertions"]["passed"])
        r = h["layer_render"]("p.gcode.3mf", "work/layers")
        self.assertEqual(r["exit_code"], 0)
        self.assertTrue((ws / "work" / "layers" / "manifest.json").is_file())
        r = h["mating_plane"]("parent.stl", "child.stl", [0, 0, 1], max_separation=0.05)
        self.assertEqual(r["exit_code"], 0, r)
        with self.assertRaises(PermissionError):
            h["layer_render"]("p.gcode.3mf", "../escape")


if __name__ == "__main__":
    unittest.main()
