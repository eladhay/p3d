"""No-Docker runtime: pinned AppImage installs and the bubblewrap sandbox (real bwrap when available)."""

import hashlib
import json
import os
import subprocess
import unittest
from pathlib import Path
from unittest import mock

from p3d.config import Config
from p3d.tools import bambu_studio, openscad, sandbox
from p3d.tools.base import ToolUnavailable
from p3d.tools.install import installed, setup
from tests.helpers import temp_dir

# A stand-in AppImage: `--appimage-extract` unpacks an AppRun that probes its own isolation.
FAKE_APPIMAGE = """#!/bin/sh
if [ "$1" = "--appimage-extract" ]; then
  mkdir -p squashfs-root/resources/hms
  cat > squashfs-root/AppRun <<'EOS'
#!/bin/sh
python3 - "$@" <<'PY'
import json, os, socket, sys
out = {"argv": sys.argv[1:], "home": os.environ.get("HOME")}
try:
    socket.create_connection(("127.0.0.1", int(os.environ["P3D_TEST_PORT"])), 2); out["network"] = True
except OSError:
    out["network"] = False
secret = os.environ.get("P3D_TEST_SECRET", "")
out["secret_visible"] = bool(secret) and os.path.exists(secret)
outside = os.environ.get("P3D_TEST_OUTSIDE", "")
try:
    open(outside, "w").write("x"); out["outside_write"] = True
except OSError:
    out["outside_write"] = False
open("probe.json", "w").write(json.dumps(out))
PY
EOS
  chmod +x squashfs-root/AppRun
  exit 0
fi
exit 1
"""


def make_appimage(directory: Path) -> tuple[Path, str]:
    path = directory / "Fake.AppImage"
    path.write_text(FAKE_APPIMAGE)
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def bwrap_works() -> bool:
    return sandbox.probe(Config.load())["working"]


class NativeToolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = temp_dir(self)
        self.env = mock.patch.dict(os.environ, {"P3D_TOOLS_DIR": str(self.tmp / "tools")})
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_setup_refuses_checksum_mismatch_before_executing(self):
        image, _ = make_appimage(self.tmp)
        with self.assertRaises(ValueError) as ctx:
            setup("bambu-studio", "0" * 64, file=str(image))
        self.assertIn("nothing was installed or executed", str(ctx.exception))
        self.assertIsNone(installed(Config.load(), "bambu-studio"))
        with self.assertRaises(ValueError):
            setup("bambu-studio", "abc", file=str(image))
        with self.assertRaises(ValueError):
            setup("bambu-studio", "0" * 64, url="http://example.com/x.AppImage")

    def test_setup_installs_and_engine_prefers_the_pinned_build(self):
        image, digest = make_appimage(self.tmp)
        rec = setup("bambu-studio", digest, file=str(image), version="02.08.02.61")
        self.assertFalse(rec["reused_existing_install"])
        self.assertTrue(setup("bambu-studio", digest, file=str(image))["reused_existing_install"])
        cfg = Config.load()
        self.assertEqual(cfg.bambu_studio_bin, rec["apprun"])
        self.assertTrue(cfg.is_pinned("bambu-studio", cfg.bambu_studio_bin))
        self.assertEqual(bambu_studio.select_runtime(cfg), "native")
        self.assertEqual(cfg.hms_catalog_dir, str(Path(rec["path"]) / "resources" / "hms"))
        setup("openscad", digest, file=str(image))
        cfg = Config.load()
        self.assertEqual(openscad.select_mode(cfg), "native")

    def test_sandbox_prefix_policy(self):
        cfg = Config.load()
        cfg.sandbox = "none"
        self.assertEqual(sandbox.sandbox_prefix(cfg, ["/w"]), [])
        cfg.sandbox = "auto"
        with mock.patch("p3d.tools.sandbox.shutil.which", return_value=None):
            with self.assertRaises(ToolUnavailable) as ctx:
                sandbox.sandbox_prefix(cfg, ["/w"])
        self.assertEqual(ctx.exception.exit_code, 69)
        with mock.patch("p3d.tools.sandbox.shutil.which", return_value="/usr/bin/bwrap"):
            cmd = sandbox.sandbox_prefix(cfg, [str(self.tmp)], readonly=["/opt/x"], cwd=str(self.tmp))
        self.assertIn("--unshare-all", cmd)
        self.assertLess(cmd.index("--tmpfs", cmd.index("/tmp") + 1), cmd.index("--bind"))  # home hidden before binds
        self.assertEqual(cmd[cmd.index("--bind") + 1], str(self.tmp.resolve()))

    def test_native_studio_command_is_sandboxed_and_confined(self):
        image, digest = make_appimage(self.tmp)
        setup("bambu-studio", digest, file=str(image))
        ws = self.tmp / "ws"
        ws.mkdir()
        cfg = Config.load()
        cfg.workspace_root = str(ws)
        which = {"bwrap": "/usr/bin/bwrap", "xvfb-run": "/usr/bin/xvfb-run"}
        with mock.patch("p3d.tools.sandbox.shutil.which", side_effect=which.get), \
                mock.patch.dict(os.environ, {"DISPLAY": "", "WAYLAND_DISPLAY": ""}):
            cmd = bambu_studio.studio_command(["--slice", "0", "m.3mf"], str(ws / "d"), cfg, cwd=str(ws))
            self.assertEqual(cmd[0], "/usr/bin/bwrap")
            self.assertIn("/usr/bin/xvfb-run", cmd)
            self.assertEqual(cmd[-3:], ["--slice", "0", "m.3mf"])
            with self.assertRaises(ToolUnavailable):
                bambu_studio.studio_command(["--slice", "0", "m.3mf"], "/elsewhere/d", cfg, cwd=str(ws))
            with self.assertRaises(ToolUnavailable) as ctx:
                bambu_studio.studio_command([], None, cfg, cwd=str(ws))
            self.assertEqual(ctx.exception.exit_code, 64)

    @unittest.skipUnless(bwrap_works(), "bubblewrap not usable here")
    def test_real_sandbox_blocks_network_home_and_outside_writes(self):
        image, digest = make_appimage(self.tmp)
        setup("bambu-studio", digest, file=str(image))
        ws = self.tmp / "ws"
        ws.mkdir()
        secret = Path.home() / f".p3d-test-secret-{os.getpid()}"
        secret.write_text("token")
        self.addCleanup(secret.unlink)
        outside = Path("/var/tmp") / f"p3d-outside-{os.getpid()}.txt"  # writable on the host, read-only inside
        import socket
        listener = socket.create_server(("127.0.0.1", 0))  # reachable from the host network namespace only
        self.addCleanup(listener.close)
        port = listener.getsockname()[1]
        socket.create_connection(("127.0.0.1", port), 2).close()  # control: reachable outside the sandbox
        cfg = Config.load()
        cfg.workspace_root = str(ws)
        cmd = bambu_studio.native_command(["--info", "m.3mf"], str(ws / "datadir"), cfg, cwd=str(ws))
        env = dict(os.environ, P3D_TEST_SECRET=str(secret), P3D_TEST_OUTSIDE=str(outside), P3D_TEST_PORT=str(port))
        proc = subprocess.run(cmd, cwd=ws, env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        probe = json.loads((ws / "probe.json").read_text())
        self.assertFalse(probe["network"])
        self.assertFalse(probe["secret_visible"])
        self.assertFalse(probe["outside_write"])
        self.assertFalse(outside.exists())
        self.assertEqual(probe["home"], "/tmp")
        self.assertEqual(probe["argv"][-2:], ["--info", "m.3mf"])


class RunTimeoutTests(unittest.TestCase):
    def test_a_timed_out_tool_is_a_failed_result_not_an_exception(self):
        import sys
        from p3d.tools.base import run
        r = run([sys.executable, "-c", "import sys, time; print('started', flush=True); time.sleep(30)"], timeout=1)
        self.assertFalse(r.ok)
        self.assertEqual(r.returncode, 124)
        self.assertTrue(r.extra["timed_out"])
        self.assertEqual(r.extra["timeout_s"], 1)
        self.assertIn("timed out after 1", r.summary()["stderr_tail"])


if __name__ == "__main__":
    unittest.main()
