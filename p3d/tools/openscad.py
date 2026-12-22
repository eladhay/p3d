"""OpenSCAD runner.

``container`` mode is a faithful port of the skill's ``openscad-cli``: the pinned official image, no
network, read-only root, only the workspace root mounted, current directory must be inside it.
``native`` mode runs a Linux ``openscad`` binary inside the bubblewrap sandbox (no network, empty home,
only the workspace writable). The checksum-pinned AppImage from ``p3d setup openscad`` is preferred and is
the default when installed; any other binary is labelled as unpinned.
"""

from __future__ import annotations

import os
import platform
import subprocess
from pathlib import Path
from typing import Mapping, Optional, Sequence

from ..config import Config
from .base import RunResult, ToolUnavailable, run
from .sandbox import headless_display, sandbox_prefix


def _docker_is_engine(docker_bin: str) -> bool:
    try:
        out = subprocess.run([docker_bin, "--version"], text=True, capture_output=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return out.startswith("Docker version ")


def container_command(args: Sequence[str], cwd: str, cfg: Config, *, check_runtime: bool = True) -> list[str]:
    if check_runtime:
        if not cfg.docker_bin or not os.access(cfg.docker_bin, os.X_OK):
            raise ToolUnavailable("Docker CLI not found; the OpenSCAD container cannot run.")
        if not _docker_is_engine(cfg.docker_bin):
            raise ToolUnavailable(f"Not a Docker Engine CLI: {cfg.docker_bin}. Set OPENSCAD_DOCKER_BIN.")
    root = Path(cfg.workspace_root)
    if not root.is_dir():
        raise ToolUnavailable(f"OpenSCAD workspace root does not exist: {root}", 2)
    root_real, cwd_real = root.resolve(), Path(cwd).resolve()
    if cwd_real != root_real and root_real not in cwd_real.parents:
        raise ToolUnavailable(
            f"Current directory is outside the mounted OpenSCAD workspace: {cwd_real}. "
            f"Work from {root_real} or set OPENSCAD_WORKSPACE_ROOT.", 2)
    machine = platform.machine().lower()
    if machine in ("arm64", "aarch64"):
        plat = "linux/arm64"
    elif machine in ("x86_64", "amd64"):
        plat = "linux/amd64"
    else:
        raise ToolUnavailable(f"no pinned OpenSCAD image for architecture {machine!r}", 2)
    uid_gid = f"{os.getuid()}:{os.getgid()}" if hasattr(os, "getuid") else "1000:1000"
    return [
        *cfg.docker_prefix(), "run", "--rm", "--platform", plat,
        "--user", uid_gid, "--network", "none", "--read-only",
        "--tmpfs", "/tmp:rw,noexec,nosuid,size=512m",
        "--env", "HOME=/tmp", "--env", "XDG_CACHE_HOME=/tmp/.cache",
        "--volume", f"{root_real}:{root_real}:rw", "--workdir", str(cwd_real),
        cfg.openscad_image, "openscad", *args,
    ]


def native_command(args: Sequence[str], cfg: Config, cwd: Optional[str] = None) -> list[str]:
    if not cfg.openscad_bin:
        raise ToolUnavailable("No native openscad binary found (run `p3d setup openscad` or set OPENSCAD_BIN).")
    root, cwd_real = Path(cfg.workspace_root).resolve(), Path(cwd or os.getcwd()).resolve()
    if cwd_real != root and root not in cwd_real.parents:
        raise ToolUnavailable(f"Current directory {cwd_real} is outside the workspace {root}; "
                              "set OPENSCAD_WORKSPACE_ROOT.", 2)
    install = str(Path(cfg.openscad_bin).resolve().parent)
    prefix = sandbox_prefix(cfg, writable=[str(root)], readonly=[install], cwd=str(cwd_real))
    display = headless_display() if any(a.lower().endswith(".png") for a in args) else []
    return [*prefix, *display, cfg.openscad_bin, *args]


def select_mode(cfg: Config) -> str:
    """auto: the pinned native install, else the pinned container, else whatever native binary exists."""
    if cfg.openscad_mode in ("container", "native"):
        return cfg.openscad_mode
    if cfg.is_pinned("openscad", cfg.openscad_bin):
        return "native"
    if cfg.docker_bin:
        return "container"
    return "native"


def openscad(args: Sequence[str], cwd: Optional[str] = None, cfg: Optional[Config] = None,
             timeout: Optional[float] = 600) -> RunResult:
    cfg = cfg or Config.load()
    cwd = cwd or os.getcwd()
    mode = select_mode(cfg)
    cmd = container_command(args, cwd, cfg) if mode == "container" else native_command(args, cfg, cwd)
    result = run(cmd, cwd=cwd, timeout=timeout)
    result.extra["mode"] = mode
    if mode == "native":
        result.extra["sandbox"] = cfg.sandbox
        if not cfg.is_pinned("openscad", cfg.openscad_bin):
            result.extra["warning"] = ("native OpenSCAD is not a pinned install (p3d setup openscad); "
                                       "corroborate version-sensitive output")
    return result


def export(scad: str, output: str, workdir: str, cfg: Optional[Config] = None,
           defines: Optional[Mapping] = None, hardwarnings: bool = True, extra: Sequence[str] = ()) -> RunResult:
    """Export STL/3MF/PNG/etc. chosen by the output extension. Empty geometry fails."""
    args = ["-o", str(output)]
    if hardwarnings:
        args.append("--hardwarnings")
    for key, value in (defines or {}).items():
        args += ["-D", f"{key}={value}"]
    args += list(extra)
    return openscad([*args, str(scad)], cwd=workdir, cfg=cfg)
