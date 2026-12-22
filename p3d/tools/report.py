"""Live tool status (port of ``tool-report``). Starts nothing."""

from __future__ import annotations

import importlib
import os
import platform
import shutil
import subprocess
import sys

from ..config import Config
from . import openscad as osc
from . import sandbox
from .install import installed


def _version(binary: str, flag: str = "--version") -> str:
    try:
        out = subprocess.run([binary, flag], text=True, capture_output=True, timeout=30)
        return (out.stdout or out.stderr).strip().splitlines()[0] if (out.stdout or out.stderr) else "unknown"
    except (OSError, subprocess.SubprocessError, IndexError):
        return "unknown"


def tool_report(cfg: Config | None = None) -> dict:
    cfg = cfg or Config.load()
    report: dict = {"machine": platform.machine(), "system": platform.system(), "python": sys.version.split()[0]}
    mode = osc.select_mode(cfg)
    report["openscad"] = {"mode": mode, "image": cfg.openscad_image if mode == "container" else None}
    if mode == "container":
        report["openscad"]["version"] = "not_probed (starts nothing)"
    else:
        report["openscad"]["binary"] = cfg.openscad_bin or None
        report["openscad"]["version"] = _version(cfg.openscad_bin) if cfg.openscad_bin else None
    report["openscad"]["pinned_install"] = installed(cfg, "openscad")
    from .bambu_studio import select_runtime
    studio = cfg.bambu_studio_bin
    report["bambu_studio"] = {"runtime": select_runtime(cfg), "path": studio or None,
                              "native_present": bool(studio) and os.access(studio, os.X_OK),
                              "pinned_install": installed(cfg, "bambu-studio"),
                              "container_image": cfg.bambu_image}
    report["sandbox"] = sandbox.probe(cfg)
    report["headless_display"] = {"xvfb_run": shutil.which("xvfb-run"),
                                  "display": os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY") or None}
    if cfg.docker_bin:
        img = subprocess.run([*cfg.docker_prefix(), "image", "inspect", cfg.bambu_image], capture_output=True)
        report["bambu_studio"]["container_image_built"] = img.returncode == 0
    report["project_preparation"] = {"runtime": "in-engine (p3d build-3mf)", "external_tools": []}
    prusa_ready = bool(cfg.prusaslicer_bin) and os.access(cfg.prusaslicer_bin, os.X_OK)
    report["prusaslicer"] = {"path": cfg.prusaslicer_bin or None,
                             "status": "ready" if prusa_ready else "missing_optional_secondary_slicer",
                             "version": _version(cfg.prusaslicer_bin, "--help") if prusa_ready else None}
    libs = {}
    for name in ("numpy", "scipy", "lxml", "networkx", "matplotlib", "trimesh", "manifold3d", "anthropic"):
        try:
            libs[name] = getattr(importlib.import_module(name), "__version__", "present")
        except ImportError:
            libs[name] = None
    report["python_libraries"] = libs
    py = cfg.automation_python or sys.executable
    auto = {}
    for name, module in (("cadquery", "cadquery"), ("cadquery-ocp", "OCP"), ("pymeshlab", "pymeshlab")):
        probe = subprocess.run([py, "-c", f"import importlib.metadata as m, {module}; print(m.version({name!r}))"],
                               capture_output=True, text=True)
        auto[name] = probe.stdout.strip() if probe.returncode == 0 else None
    report["automation_python"] = {"interpreter": py, **auto}
    report["required_core_ok"] = all(libs[k] for k in ("numpy", "scipy"))
    return report
