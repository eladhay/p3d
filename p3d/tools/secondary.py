"""Optional secondary tools: PrusaSlicer, CadQuery, PyMeshLab. Corroboration only, never authoritative."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence

from ..config import Config
from .base import RunResult, ToolUnavailable, run


def prusa(args: Sequence[str], datadir: str, cfg: Optional[Config] = None) -> RunResult:
    """Secondary slicer for geometry/toolpath comparison. Never print its G-code on a Bambu printer."""
    cfg = cfg or Config.load()
    binary = cfg.prusaslicer_bin
    if not binary or not os.access(binary, os.X_OK):
        raise ToolUnavailable(f"PrusaSlicer not configured or missing: {binary or '(unset)'}", 1)
    Path(datadir).mkdir(parents=True, exist_ok=True)
    return run([binary, "--datadir", str(datadir), *args])


def automation_python(cfg: Config) -> str:
    return cfg.automation_python or sys.executable


def cadquery(script: str, cache_dir: str, args: Sequence[str] = (), cfg: Optional[Config] = None) -> RunResult:
    """Run a CadQuery script in the configured interpreter with task-local caches."""
    cfg = cfg or Config.load()
    py = automation_python(cfg)
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, XDG_CACHE_HOME=str(cache_dir), MPLCONFIGDIR=str(Path(cache_dir) / "matplotlib"))
    probe = subprocess.run([py, "-c", "import cadquery"], capture_output=True, env=env)
    if probe.returncode != 0:
        raise ToolUnavailable(f"cadquery is not importable in {py}", 1)
    return run([py, script, *args], env=env)


def pymeshlab_report(mesh: str, extra: Sequence[str] = (), cfg: Optional[Config] = None) -> RunResult:
    """Independent, non-repairing MeshLab topology opinion (ported unchanged)."""
    cfg = cfg or Config.load()
    py = automation_python(cfg)
    script = Path(__file__).with_name("pymeshlab_report.py")
    probe = subprocess.run([py, "-c", "import pymeshlab"], capture_output=True)
    if probe.returncode != 0:
        raise ToolUnavailable(f"pymeshlab is not importable in {py}", 1)
    return run([py, str(script), str(mesh), *extra])
