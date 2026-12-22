"""Check the Git index and working files, a clean export, or built p3d archives.

Reject unexpected material without extracting members or printing their contents.
This is a guardrail for review, not a general secret detector.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tarfile
from urllib.parse import unquote
import zipfile
import zlib

MAX_BYTES = 24 << 20
MAX_FILE = 2 << 20
MAX_ENTRIES = 1024
# Review content and provenance before changing either list.
APPROVED = {
    "p3d/inventory/inventory.json": "bcedc7da27dca581475b9342c5e857428e8fac347fbab59c5a048fdb1b3e8f0d",
    "p3d/inventory/example.json": "c74471ea515948b0a3303f22eb279e4a054ed16fb1681c4563a097a78983a295",
    "p3d/knowledge/data/component-inventory.md": "3e5a4bbd2c32ba0117b3792ece084e6beb3d68caaaed7307a9e5a8f3addded86",
}
IMAGES = {
    "docs/images/assemble-before.png": "277df0cd339ca68219840f580758b15892db1a02c853841bf6dcab6fffeec068",
    "docs/images/assemble-after.png": "e2e8c331d94903232fcb8f67325dd1035d181553c5936f91824e08a2d03322ce",
}
# Do not embed old private links in this check.
RETIRED_SLUG = "2ca761ea2449abe5a5d0bf112899b4074fb75d3fbe7770b69639b96efcebda85"
MARKERS = {
    "machine path": r"(?:[/\\](?:Users|home)[/\\][\w.-]+|/private/var/folder[s]/|file://[/a-z])",
    "private reference": r"(?:github\.com/user-attachments/|githubusercontent\.com/attachments/|"
                         r"claude\.ai/(?:code|chat)/|chatgpt\.com/(?:codex|c)/|\b(?:task|session)_[a-z0-9-]{12,})",
    "Git LFS pointer": r"git-lfs\.github\.com/spec/v1",
    "credential": r"(?:-----BEGIN [ A-Z]*PRIVATE KEY-----|\bgh[pousr]_[a-z0-9]{32,}|"
                  r"\bgithub_pat_[a-z0-9_]{24,}|\bsk-(?:ant-|proj-)?[a-z0-9_-]{28,}|"
                  r"https?://[^\s/@]+:[^\s/@]+@)",
    "email address": r"[a-z0-9._+-]+@[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,}\b",
    "embedded binary": r"[a-z0-9+/]{1024,}",
}
SOURCE = re.compile(
    r"(?:(?:README|SECURITY|CONTRIBUTING|LICENSE|AUTHORS|NOTICE|ATTRIBUTION|CHANGELOG|CODE_OF_CONDUCT)(?:\.md)?|"
    r"Dockerfile|MANIFEST\.in|config\.example\.toml|pyproject\.toml|"
    r"\.gitignore|\.dockerignore|\.github/(?:workflows/[\w-]+\.yml|ISSUE_TEMPLATE/[\w-]+\.yml|"
    r"pull_request_template\.md)|docker/bambu-studio/(?:Dockerfile|\.dockerignore)|"
    r"constraints/[\w.-]+\.txt|(?:tests|tools)/\w+\.py|docs/[\w.-]+\.md|docs/images/make_readme_images\.py)"
)
PACKAGE = re.compile(r"p3d/(?:(?:\w+/)*\w+\.py|knowledge/data/(?:[\w.-]+\.md|rules\.json))")
WHEEL_META = re.compile(r"p3d-[\w.]+\.dist-info/(?:METADATA|WHEEL|RECORD|entry_points\.txt|top_level\.txt|licenses/(?:LICENSE|NOTICE\.md))")
SDIST_META = re.compile(r"(?:PKG-INFO|setup\.cfg|p3d\.egg-info/(?:PKG-INFO|[\w.-]+\.txt))")


class Rejected(ValueError):
    """A fixed reason suitable for a public log."""


def require(condition, reason: str):
    if not condition:
        raise Rejected(reason)


def check_text(data: bytes, workflow: bool = False):
    require(b"\0" not in data and not zipfile.is_zipfile(io.BytesIO(data)), "binary or nested archive")
    text = unquote(data.decode("utf-8"))
    for reason, pattern in MARKERS.items():
        require(not re.search(pattern, text, re.I | re.ASCII), reason)
    if workflow:
        text = re.sub(r"uses: actions/(?:checkout|setup-python)@[0-9a-f]{40}\b", "", text)
    require(not re.search(r"\b[0-9a-f]{40}\b", text, re.I), "unreviewed Git reference")
    for slug in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+){2,}", text.lower()):
        require(hashlib.sha256(slug.encode()).hexdigest() != RETIRED_SLUG, "retired source reference")


class Review:
    def __init__(self, kind: str):
        self.kind = kind
        self.names: set[str] = set()
        self.files: set[str] = set()
        self.total = 0

    def member(self, name: str, size: int, read=None):
        require(len(name) <= 240 and all(
            re.fullmatch(r"[a-zA-Z0-9_.-]+", part) and part not in (".", "..")
            for part in name.split("/")
        ), "unsafe member path")
        require(name.lower() not in self.names, "duplicate member")
        check_text(name.encode())
        self.names.add(name.lower())
        self.total += size
        require(len(self.names) <= MAX_ENTRIES and 0 <= size <= MAX_FILE
                and self.total <= MAX_BYTES, "size or entry limit")
        if read is None:
            require(size == 0, "nonempty directory entry")
            return
        self.files.add(name)
        require(not name.startswith("p3d/live/vendor/"), "vendor payload")
        allowed = (name in APPROVED or PACKAGE.fullmatch(name)
                   or (self.kind == "wheel" and WHEEL_META.fullmatch(name))
                   or (self.kind == "sdist" and SDIST_META.fullmatch(name))
                   or (self.kind != "wheel" and (SOURCE.fullmatch(name) or name in IMAGES)))
        require(allowed, "unexpected file type or location")
        data = read()
        require(len(data) == size, "size mismatch")
        if name in APPROVED or name in IMAGES:
            expected = APPROVED.get(name) or IMAGES[name]
            require(hashlib.sha256(data).hexdigest() == expected, "changed reviewed data or image")
            return
        check_text(data, name.startswith(".github/workflows/"))

    def finish(self) -> int:
        require(APPROVED.keys() <= self.files, "missing reviewed inventory or guide")
        require("p3d/__init__.py" in self.files, "missing package")
        return len(self.files)


def git(*args: str, data: bytes | None = None) -> bytes:
    return subprocess.run(["git", *args], input=data, check=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout


def source(root: Path, tracked: bool) -> int:
    require(not root.is_symlink() and root.is_dir(), "invalid source root")
    root = root.resolve()
    review = Review("source")
    indexed = {}
    if tracked:
        require(not git("rev-parse", "--show-prefix").strip(), "run from repository root")
        alternates = Path(os.fsdecode(git("rev-parse", "--git-path", "objects/info/alternates").strip()))
        require(not alternates.exists() and not os.getenv("GIT_ALTERNATE_OBJECT_DIRECTORIES"),
                "shared Git objects")
        for row in git("ls-files", "--stage", "-z").split(b"\0")[:-1]:
            meta, name = row.split(b"\t", 1)
            mode, oid, stage = meta.split()
            require(mode in (b"100644", b"100755") and stage == b"0", "gitlink, link or unmerged entry")
            indexed[os.fsdecode(name)] = oid
        paths = (root / name for name in indexed)
    else:
        paths = root.rglob("*")
    for path in paths:
        require(not path.is_symlink() and not any(parent.is_symlink() for parent in path.parents),
                "symbolic link")
        if not tracked and path.is_dir():
            continue
        require(path.is_file(), "missing or nonregular file")
        review.member(path.relative_to(root).as_posix(), path.stat().st_size, path.read_bytes)
    if tracked:
        # Compare the scanned worktree bytes with every staged Git object, including partially staged edits.
        names = b"".join(os.fsencode(name) + b"\n" for name in indexed)
        actual = git("hash-object", "--no-filters", "--stdin-paths", data=names).splitlines()
        require(actual == list(indexed.values()), "worktree and Git index differ")
    return review.finish()


def archive(path: Path) -> int:
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= MAX_BYTES,
            "invalid archive file")
    if re.fullmatch(r"p3d-[\w.-]+\.whl", path.name):
        review = Review("wheel")
        with zipfile.ZipFile(path) as wheel:
            require(not wheel.comment and len(wheel.infolist()) <= MAX_ENTRIES, "wheel metadata or size")
            for info in wheel.infolist():
                require(not info.comment and not info.extra and info.orig_filename == info.filename
                        and not info.flag_bits & 1 and stat.S_IFMT(info.external_attr >> 16) in (0, stat.S_IFREG)
                        and info.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED),
                        "unsupported wheel entry")
                review.member(info.filename, info.file_size, lambda: wheel.read(info))
    else:
        require(re.fullmatch(r"p3d-[\w.]+\.tar\.gz", path.name), "expected p3d wheel or sdist")
        review = Review("sdist")
        prefix = path.name.removesuffix(".tar.gz")
        with path.open("rb") as header:
            require(header.read(4) == b"\x1f\x8b\x08\x00", "unexpected gzip metadata")
        with gzip.open(path, "rb") as stream:
            data = stream.read(MAX_BYTES + 1)
        require(len(data) <= MAX_BYTES, "sdist expanded size")
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as sdist:
            for entry in sdist:
                require(entry.isdir() or entry.isreg(), "unsupported sdist entry")
                require(not entry.linkname and not entry.pax_headers and entry.uid == entry.gid == 0
                        and entry.uname in ("", "root") and entry.gname in ("", "root"), "unexpected sdist metadata")
                if entry.name == prefix and entry.isdir():
                    continue
                require(entry.name.startswith(prefix + "/"), "unexpected sdist root")
                name = entry.name[len(prefix) + 1:]
                review.member(name, entry.size, None if entry.isdir() else lambda: sdist.extractfile(entry).read())
            require(not data[sdist.offset:].strip(b"\0"), "trailing sdist content")
    return review.finish()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", type=Path, help="review every file in a clean export without Git metadata")
    parser.add_argument("archives", nargs="*", type=Path, help="built wheels and source archives")
    args = parser.parse_args()
    if args.tree and args.archives:
        parser.error("check a tree or archives separately")
    try:
        if args.archives:
            for path in args.archives:
                print(f"Reviewed {archive(path)} packaged files.")
        else:
            print(f"Reviewed {source(args.tree or Path('.'), tracked=not args.tree)} source files.")
    except Rejected as exc:
        sys.exit(f"Release check failed ({exc}). Review inputs locally.")
    except (OSError, ValueError, EOFError, RuntimeError, zipfile.BadZipFile, tarfile.TarError, zlib.error,
            subprocess.CalledProcessError):
        sys.exit("Release check failed. Review Git state, encoding and archive integrity locally.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
