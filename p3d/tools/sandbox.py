"""Daemon-free isolation for native tool runs (bubblewrap), replacing what the containers provided.

A sandboxed command has no network (``--unshare-all``), sees the system read-only, gets an empty home
directory and a private ``/tmp``, and can write only to the paths it is given (the task workspace).
Pinned tool installs are bound read-only. Native Bambu Studio / OpenSCAD runs fail closed when
bubblewrap is unavailable unless ``sandbox = "none"`` is set explicitly.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Iterable

from ..config import Config
from .base import ToolUnavailable


def bwrap_bin() -> str:
    return shutil.which("bwrap") or ""


def sandbox_prefix(cfg: Config, writable: Iterable[str], readonly: Iterable[str] = (), cwd: str = "") -> list[str]:
    """Command prefix that runs the rest of the command inside the sandbox ([] when disabled)."""
    if cfg.sandbox == "none":
        return []
    if cfg.sandbox not in ("auto", "bwrap"):
        raise ToolUnavailable(f"unknown sandbox mode {cfg.sandbox!r} (auto | bwrap | none)", 2)
    bwrap = bwrap_bin()
    if not bwrap:
        raise ToolUnavailable(
            "bubblewrap (bwrap) is not installed, so a native tool run would have network and home-directory "
            "access. Install it (apt install bubblewrap) or set sandbox = \"none\" to accept that.", 69)
    cmd = [bwrap, "--die-with-parent", "--new-session", "--unshare-all",
           "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp"]
    home = Path.home().resolve()
    if str(home) != "/":
        cmd += ["--tmpfs", str(home)]              # hide the real home (profiles, keys, sessions)
    for p in sorted({str(Path(r).resolve()) for r in readonly if r}):
        cmd += ["--ro-bind", p, p]
    for p in sorted({str(Path(w).resolve()) for w in writable if w}):
        cmd += ["--bind", p, p]
    cmd += ["--setenv", "HOME", "/tmp", "--setenv", "XDG_CACHE_HOME", "/tmp/.cache"]
    if cwd:
        cmd += ["--chdir", str(Path(cwd).resolve())]
    return cmd


def probe(cfg: Config) -> dict:
    """Whether the sandbox actually works on this machine (user namespaces can be disabled)."""
    if cfg.sandbox == "none":
        return {"mode": "none", "working": False, "note": "native tools run unsandboxed (explicit opt-out)"}
    bwrap = bwrap_bin()
    if not bwrap:
        return {"mode": cfg.sandbox, "working": False, "note": "bwrap not installed"}
    proc = subprocess.run([bwrap, "--unshare-all", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "true"],
                          capture_output=True, text=True)
    note = "" if proc.returncode == 0 else (proc.stderr.strip() or "bwrap failed") + (
        "; unprivileged user namespaces may be restricted (Ubuntu: AppArmor userns restriction)")
    return {"mode": cfg.sandbox, "binary": bwrap, "working": proc.returncode == 0, "note": note}


def headless_display() -> list[str]:
    """xvfb-run prefix when there is no display (Studio/OpenSCAD need GL for thumbnails/PNG)."""
    if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
        return []
    xvfb = shutil.which("xvfb-run")
    return [xvfb, "-a", "-s", "-screen 0 1280x1024x24"] if xvfb else []
