"""Install pinned, checksum-verified official AppImages (Bambu Studio, OpenSCAD) without Docker.

``p3d setup bambu-studio --url <official AppImage URL> --sha256 <hash you computed>`` downloads (or takes
``--file``), refuses on any checksum mismatch before the file is ever executed, extracts it with the
AppImage's own ``--appimage-extract`` (no FUSE needed) and records the install in
``<tools_dir>/<tool>/installed.json``. The engine then uses that exact build by default.
Nothing outside ``tools_dir`` is touched; an existing install of the same hash is reused.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path
from typing import Optional

from ..config import Config
from ..fsutil import sha256_file

TOOLS = {"bambu-studio": "Bambu Studio", "openscad": "OpenSCAD"}
SHA256 = re.compile(r"^[0-9a-f]{64}$")


def manifest_path(cfg: Config, tool: str) -> Path:
    return Path(cfg.tools_dir) / tool / "installed.json"


def installed(cfg: Config, tool: str) -> Optional[dict]:
    path = manifest_path(cfg, tool)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if data.get("apprun") and os.access(data["apprun"], os.X_OK) else None


def _download(url: str, dest: Path) -> None:
    with urllib.request.urlopen(url, timeout=120) as resp, open(dest, "wb") as fh:  # noqa: S310 (https URL pinned by hash)
        shutil.copyfileobj(resp, fh, 1 << 20)


def setup(tool: str, sha256: str, url: str = "", file: str = "", version: str = "", cfg: Optional[Config] = None) -> dict:
    cfg = cfg or Config.load()
    if tool not in TOOLS:
        raise ValueError(f"unknown tool {tool!r}; choose from {', '.join(TOOLS)}")
    sha256 = sha256.strip().lower()
    if not SHA256.match(sha256):
        raise ValueError("--sha256 must be the 64-hex SHA-256 you computed from the official release file")
    if bool(url) == bool(file):
        raise ValueError("give exactly one of --url (official release asset) or --file (already downloaded)")
    if url and not url.startswith("https://"):
        raise ValueError("only https:// URLs are accepted")
    root = Path(cfg.tools_dir) / tool
    target = root / sha256[:16]
    apprun = target / "AppRun"
    if os.access(apprun, os.X_OK):
        record = _record(tool, sha256, url or str(Path(file).resolve()), version, target)
        manifest_path(cfg, tool).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        return {**record, "reused_existing_install": True}
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        image = Path(tmp) / "image.AppImage"
        if url:
            _download(url, image)
        else:
            shutil.copyfile(file, image)
        actual = sha256_file(image)
        if actual != sha256:
            raise ValueError(f"checksum mismatch: expected {sha256}, got {actual}; nothing was installed or executed")
        image.chmod(0o700)
        proc = subprocess.run([str(image), "--appimage-extract"], cwd=tmp, capture_output=True, text=True)
        extracted = Path(tmp) / "squashfs-root"
        if proc.returncode != 0 or not (extracted / "AppRun").exists():
            raise RuntimeError(f"AppImage extraction failed ({proc.returncode}): {proc.stderr.strip()[-500:]}")
        extracted.rename(target)
    record = _record(tool, sha256, url or str(Path(file).resolve()), version, target)
    manifest_path(cfg, tool).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return {**record, "reused_existing_install": False}


def _record(tool: str, sha256: str, source: str, version: str, target: Path) -> dict:
    return {"tool": tool, "name": TOOLS[tool], "version": version or "unrecorded", "sha256": sha256,
            "source": source, "path": str(target), "apprun": str(target / "AppRun")}
