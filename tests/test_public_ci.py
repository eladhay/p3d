"""Release gates use generated archives, dummy text and isolated local Git indexes."""

import gzip
import io
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest import mock
import zipfile

from tools import release_check as check

ROOT = Path(__file__).resolve().parents[1]


class ReleaseChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.files = {name: (ROOT / name).read_bytes() for name in check.APPROVED}
        self.files["p3d/__init__.py"] = b""

    def wheel(self, *extras):
        path = self.root / "p3d-0.1-py3-none-any.whl"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as wheel:
            for name, contents in [*self.files.items(), *extras]:
                wheel.writestr(name, contents)
        return path

    def sdist(self, edit=lambda info: None):
        path = self.root / "p3d-0.1.tar.gz"
        with path.open("wb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f) as gz:
            with tarfile.open(fileobj=gz, mode="w") as sdist:
                for name, contents in self.files.items():
                    info = tarfile.TarInfo(f"p3d-0.1/{name}")
                    info.size = len(contents)
                    edit(info)
                    sdist.addfile(info, io.BytesIO(contents))
        return path

    def export(self):
        for name, data in self.files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

    def test_approved_data_from_three_sources(self):
        self.assertEqual(check.archive(self.wheel()), len(self.files))
        self.assertEqual(check.archive(self.sdist()), len(self.files))
        (self.root / "p3d-0.1-py3-none-any.whl").unlink()
        (self.root / "p3d-0.1.tar.gz").unlink()
        self.export()
        self.assertEqual(check.source(self.root, False), len(self.files))

    def test_no_archived_private_data_or_unreviewed_edits(self):
        for name in list(check.APPROVED):
            original = self.files[name]
            self.files[name] += b" extra"
            with self.subTest(name=name):
                for archive in (self.wheel(), self.sdist()):
                    with self.assertRaisesRegex(check.Rejected, "changed reviewed"):
                        check.archive(archive)
            self.files[name] = original

    def test_nested_archive_and_disallowed_members(self):
        nested = io.BytesIO()
        with zipfile.ZipFile(nested, "w") as archive:
            archive.writestr("test.3mf", "generated placeholder")
        link = zipfile.ZipInfo("p3d/test.py")
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        for name, data in [("p3d/payload.py", nested.getvalue()), ("../escape.py", b""),
                           ("p3d/model.3mf", b""), ("p3d/live/vendor/driver.py", b""),
                           ("p3d/inventory/local.json", b"{}"), ("p3d/__INIT__.py", b""),
                           (link, b"target"), ("p3d/large.py", b"x" * (check.MAX_FILE + 1))]:
            with self.subTest(name=name), self.assertRaises(check.Rejected):
                check.archive(self.wheel((name, data)))
        self.assertFalse((self.root.parent / "escape.py").exists())

    def test_sdist_owner_link_and_path_metadata(self):
        for field, value in [("uname", "synthetic"), ("uid", 123), ("gid", 123),
                             ("type", tarfile.SYMTYPE), ("name", "p3d-0.1/../bad")]:
            with self.subTest(field=field), self.assertRaises(check.Rejected):
                check.archive(self.sdist(lambda info: setattr(info, field, value)))

    def test_machine_paths_session_links_and_object_references(self):
        for marker in [b"/" + b"Users/example/data", b"%2F" + b"home%2Fexample%2Fkey",
                       b"https://github.com/" + b"user-attachments/files/example",
                       b"https://chatgpt.com/" + b"codex/tasks/example",
                       b"version https://git-lfs." + b"github.com/spec/v1", b"1" * 40]:
            with self.subTest(marker=marker), self.assertRaises(check.Rejected):
                check.archive(self.wheel(("p3d/extra.py", marker)))

    def test_no_unreviewed_images_or_linked_files_in_export(self):
        self.export()
        path = self.root / next(iter(check.IMAGES))
        path.parent.mkdir(parents=True)
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(check.Rejected, "changed reviewed"):
            check.source(self.root, False)
        path.unlink()
        path.symlink_to(self.root / "p3d/__init__.py")
        with self.assertRaisesRegex(check.Rejected, "symbolic link"):
            check.source(self.root, False)

    @unittest.skipUnless(shutil.which("git"), "Git required for staging regression")
    def test_index_must_match_worktree_without_links_or_alternates(self):
        self.export()
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")

        def git(*args):
            subprocess.run(["git", *args], cwd=self.root, env=env, check=True, capture_output=True)

        def run():
            return subprocess.run([sys.executable, "-I", str(ROOT / "tools/release_check.py")],
                                  cwd=self.root, env=env, capture_output=True, text=True)

        git("init", "-q")
        git("add", ".")
        self.assertEqual(run().returncode, 0)
        (self.root / "p3d/__init__.py").write_bytes(b"# staged does not match")
        self.assertIn("Git index differ", run().stderr)
        git("add", ".")
        alternates = self.root / ".git/objects/info/alternates"
        alternates.write_bytes(b"")
        self.assertIn("shared Git objects", run().stderr)
        alternates.unlink()
        (self.root / "link.py").symlink_to("p3d/__init__.py")
        git("add", "link.py")
        self.assertIn("gitlink, link", run().stderr)


class BuildPolicy(unittest.TestCase):
    def test_locked_linux_build_and_runtime_inputs(self):
        for python in ("311", "312"):
            text = (ROOT / f"constraints/ci-{python}.txt").read_text()
            names = set()
            for line in text.replace(chr(92) + "\n", " ").splitlines():
                if line.startswith("#") or not line:
                    continue
                name, *digests = line.split()
                self.assertRegex(name, r"^[a-zA-Z0-9_-]+==[0-9]+(?:\.[0-9]+)+$")
                self.assertTrue(digests)
                for digest in digests:
                    self.assertRegex(digest, r"^--hash=sha256:[0-9a-f]{64}$")
                names.add(name.split("==")[0].lower())
            self.assertTrue({"build", "setuptools", "wheel", "numpy", "scipy", "pillow", "matplotlib"} <= names)

    def test_engine_image_context_and_release_gate(self):
        self.assertEqual((ROOT / ".dockerignore").read_text().splitlines(), [
            "**", "!constraints/ci-312.txt", "!tools/release_check.py", "!dist/p3d-*.whl"])
        docker = (ROOT / "Dockerfile").read_text()
        self.assertRegex(docker, r"FROM python:3\.12-slim@sha256:[0-9a-f]{64}")
        self.assertIn("python -I /check.py", docker)
        self.assertIn("--require-hashes", docker)
        self.assertIn("--no-index", docker)
        self.assertIn("USER 65532:65532", docker)
        self.assertNotIn("-e .", docker)
        self.assertNotIn("[agent]", docker)

    def test_slicer_download_uses_fixed_upstream_release_and_digest(self):
        scope = ROOT / "docker/bambu-studio"
        self.assertEqual((scope / ".dockerignore").read_text().strip(), "**")
        docker = (scope / "Dockerfile").read_text()
        self.assertRegex(docker, r"FROM ubuntu:24\.04@sha256:[0-9a-f]{64}")
        self.assertNotRegex(docker, r"(?m)^ARG ")
        self.assertIn("Xvfb -displayfd 1 -nolisten tcp", docker)
        self.assertIn("read -r -t 20", docker)
        self.assertIn("https://github.com/bambulab/BambuStudio/releases/download/v02.08.02.61/"
                      "BambuStudio_ubuntu24.04-v02.08.02.61-20260820225108.AppImage", docker)
        self.assertIn("d501b103fac5424513ec0e8d6bc145fb30719de2c7d94d7320d723740c81a7fd", docker)
        self.assertLess(docker.index("sha256sum --strict -c -"), docker.index("unsquashfs -s -o 944632"))

    def test_ci_cannot_treat_skipped_isolation_as_success(self):
        from tests import test_native_tools
        from tools import check_isolation

        with mock.patch.object(sys, "platform", "linux"), mock.patch.object(os, "geteuid", return_value=1000, create=True), \
                mock.patch.object(test_native_tools.sandbox, "probe", return_value={"working": True}), \
                mock.patch.object(unittest, "TextTestRunner") as runner:
            result = runner.return_value.run.return_value
            result.wasSuccessful.return_value = True
            result.testsRun = 1
            result.skipped = ["disabled"]
            result.expectedFailures = []
            with self.assertRaisesRegex(SystemExit, "Missing or failed"):
                check_isolation.main()
            result.skipped = []
            self.assertEqual(check_isolation.main(), 0)

    def test_workflow_permissions_and_runtime_gates(self):
        folder = ROOT / ".github/workflows"
        if not folder.exists() and (ROOT / "PKG-INFO").exists():
            self.skipTest("workflow definitions are checked in the Git tree")
        self.assertEqual({p.name for p in folder.iterdir()}, {"tests.yml", "bambu-studio-image.yml"})
        for path in folder.iterdir():
            text = path.read_text()
            self.assertIn("permissions:\n  contents: read", text)
            self.assertIn("runs-on: ubuntu-24.04", text)
            self.assertIn("github.event.repository.visibility == 'public'", text)
            self.assertIn("persist-credentials: false", text)
            self.assertNotRegex(text, r"pull_request_target|secrets\.|: write\b|self-hosted|sysctl|docker push")
            uses = re.findall(r"uses:\s+(\S+)", text)
            self.assertTrue(uses)
            for action in uses:
                self.assertRegex(action, r"^actions/(?:checkout|setup-python)@[a-f0-9]{40}$")
        tests = (folder / "tests.yml").read_text()
        for command in ["python -m tools.check_isolation", "python -I tools/release_check.py",
                        "--require-hashes", "python -m build --no-isolation", "docker build"]:
            self.assertIn(command, tests)
        manual = (folder / "bambu-studio-image.yml").read_text()
        self.assertIn("workflow_dispatch:", manual)
        self.assertNotRegex(manual, r"inputs[:.]|--build-arg")
        self.assertIn("--network none", manual)
        self.assertIn("github.event.repository.default_branch", manual)
