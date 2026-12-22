"""Bambu Studio CLI runner (port of ``bambu-cli``) plus native slice validation.

Linux only, official Bambu Studio Linux AppImage, used purely as the G-code generator for a project the
engine prepared (``p3d build-3mf``). Default runtime: the checksum-pinned AppImage installed by
``p3d setup bambu-studio``, run natively inside a bubblewrap sandbox (no network, empty home, only the
workspace writable) under a virtual display when headless. The ``docker/bambu-studio`` image remains an
alternative. Studio never opens its GUI and always gets a task-local data directory.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional, Sequence

from ..config import Config
from ..gcode.evidence import slice_result_problems
from .base import RunResult, ToolUnavailable, run
from .sandbox import headless_display, sandbox_prefix


def select_runtime(cfg: Config) -> str:
    """auto: a native Studio (pinned install first) when present, else the container."""
    if cfg.bambu_runtime in ("native", "container"):
        return cfg.bambu_runtime
    if cfg.bambu_studio_bin and os.access(cfg.bambu_studio_bin, os.X_OK):
        return "native"
    return "container" if cfg.docker_bin else "native"


def _confine(args: Sequence[str], datadir: Optional[str], cfg: Config, cwd: Optional[str]) -> tuple[Path, Path]:
    """Working dir, data dir and absolute path arguments must lie inside the workspace (all that is writable)."""
    root = Path(cfg.workspace_root).resolve()
    cwd_p = Path(cwd or os.getcwd()).resolve()
    for label, p in (("working directory", cwd_p), ("data directory", Path(datadir).resolve() if datadir else root)):
        if p != root and root not in p.parents:
            raise ToolUnavailable(f"{label} {p} is outside the workspace {root}; set workspace_root.", 2)
    for a in args:
        if os.sep in a and Path(a).is_absolute() and root not in Path(a).resolve().parents:
            raise ToolUnavailable(f"path {a} is outside the workspace {root}", 2)
    if datadir:
        Path(datadir).mkdir(parents=True, exist_ok=True)
    return root, cwd_p


def container_command(args: Sequence[str], datadir: Optional[str], cfg: Config, cwd: Optional[str] = None) -> list[str]:
    """Official Linux Bambu Studio in Docker: no network, only the workspace mounted, runs as the caller."""
    if not args:
        raise ToolUnavailable("Refusing to launch the Bambu Studio GUI. Supply CLI arguments.", 64)
    if not cfg.docker_bin:
        raise ToolUnavailable("Docker CLI not found; the Bambu Studio container cannot run.")
    root, cwd_p = _confine(args, datadir, cfg, cwd)
    uid = f"{os.getuid()}:{os.getgid()}" if hasattr(os, "getuid") else "1000:1000"
    cmd = cfg.docker_prefix()
    cmd += ["run", "--rm", "--pull=never", "--network", "none", "--user", uid, "--tmpfs", "/tmp:rw,size=4g",
            "--env", "HOME=/tmp", "--volume", f"{root}:{root}:rw", "--workdir", str(cwd_p), cfg.bambu_image]
    if datadir:
        cmd += ["--datadir", str(Path(datadir).resolve())]
    return cmd + list(args)


def native_command(args: Sequence[str], datadir: Optional[str], cfg: Config, cwd: Optional[str] = None) -> list[str]:
    binary = cfg.bambu_studio_bin
    if not binary or not os.access(binary, os.X_OK):
        raise ToolUnavailable(f"Bambu Studio executable not found: {binary or '(unset)'}; run `p3d setup bambu-studio`")
    if not args:
        raise ToolUnavailable("Refusing to launch the Bambu Studio GUI. Supply CLI arguments.", 64)
    root, cwd_p = _confine(args, datadir, cfg, cwd)
    install = str(Path(binary).resolve().parent)
    cmd = sandbox_prefix(cfg, writable=[str(root)], readonly=[install], cwd=str(cwd_p))
    cmd += headless_display() + [binary]
    if datadir:
        cmd += ["--datadir", str(Path(datadir).resolve())]
    return cmd + list(args)


def studio_command(args: Sequence[str], datadir: Optional[str], cfg: Config, cwd: Optional[str] = None) -> list[str]:
    if select_runtime(cfg) == "container":
        return container_command(args, datadir, cfg, cwd)
    return native_command(args, datadir, cfg, cwd)


def _studio_cwd(cfg: Config) -> str:
    """Studio runs in the current directory when that is inside the workspace, else in the workspace root."""
    root, here = Path(cfg.workspace_root).resolve(), Path.cwd().resolve()
    return str(here) if (here == root or root in here.parents) else str(root)


def studio(args: Sequence[str], datadir: Optional[str], cfg: Optional[Config] = None,
           timeout: Optional[float] = 1800) -> RunResult:
    cfg = cfg or Config.load()
    cwd = _studio_cwd(cfg)
    result = run(studio_command(args, datadir, cfg, cwd), cwd=cwd, timeout=timeout)
    runtime = select_runtime(cfg)
    result.extra["runtime"] = runtime
    if runtime == "native":
        result.extra["pinned_install"] = cfg.is_pinned("bambu-studio", cfg.bambu_studio_bin)
        result.extra["sandbox"] = cfg.sandbox
    return result


def info(project: str, datadir: str, cfg: Optional[Config] = None) -> RunResult:
    return studio(["--info", str(project)], datadir, cfg)


# the only G-code artifacts a slice can be accepted on (``*.gcode*`` would also match ``plate_1.gcode.md5``)
GCODE_SUFFIXES = (".gcode", ".gcode.3mf")


def _gcode_outputs(out: Path) -> list[Path]:
    """Top-level .gcode / .gcode.3mf files plus nested plate_N.gcode files in a slice output directory."""
    top = [p for p in out.glob("*.gcode*") if p.name.endswith(GCODE_SUFFIXES)]
    return sorted(set(top + list(out.glob("**/plate_*.gcode"))))


def clear_slice_outputs(outdir: str, keep: Sequence[str] = ()) -> list[str]:
    """Remove what an earlier slice left in ``outdir`` (result.json, G-code, packages and their .md5 files).

    A reused output directory could otherwise validate a stale result.json or G-code. Only these known
    artifact types are removed; other files, and any path in ``keep`` (e.g. the input project), stay.
    """
    out = Path(outdir)
    kept = {Path(k).resolve() for k in keep}
    stale = _gcode_outputs(out)
    stale += [p.with_name(p.name + ".md5") for p in stale] + list(out.glob("*.gcode.md5")) + [out / "result.json"]
    removed = []
    for p in dict.fromkeys(stale):
        if (p.is_file() or p.is_symlink()) and p.resolve() not in kept:
            p.unlink()
            removed.append(str(p))
    return removed


def validate_slice_output(outdir: str, exclude: Sequence[str] = ()) -> dict:
    """Skill acceptance rule: result.json return_code 0 and error_string 'Success.', G-code present.
    ``exclude``: files that are not outputs of this slice (the input project itself when it lives in outdir)."""
    out = Path(outdir)
    result_path = out / "result.json"
    problems: list[str] = []
    payload: dict = {}
    if not result_path.is_file():
        problems.append("result.json is missing")
    else:
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        problems += slice_result_problems(payload)
    skip = {Path(p).resolve() for p in exclude}
    gcode = sorted(str(p) for p in _gcode_outputs(out) if p.is_file() and p.resolve() not in skip)
    if not gcode:
        problems.append("no G-code output found")
    plates = payload.get("sliced_plates", []) if isinstance(payload, dict) else []
    plates = [pl for pl in plates if isinstance(pl, dict)] if isinstance(plates, list) else []
    warnings = [pl.get("warning_message") for pl in plates if pl.get("warning_message")]
    return {"ok": not problems, "problems": problems, "gcode_files": gcode,
            "warnings": warnings, "result_path": str(result_path),
            "evidence_label": "native slicer validation" if not problems else "native slice failed"}


def slice_project(project: str, outdir: str, datadir: str, plate: int = 0, cfg: Optional[Config] = None) -> dict:
    """Isolated native slice of one project plus acceptance validation. Warnings are retained, not hidden."""
    cfg = cfg or Config.load()
    args = ["--slice", str(plate), "--outputdir", str(outdir), str(project)]
    # every path is confined (symlinks resolved) and the runtime found before anything is created or deleted:
    # a rejected output directory keeps whatever an earlier slice (or anything else) left in it
    root = Path(cfg.workspace_root).resolve()
    for label, p in (("output directory", outdir), ("project", project)):
        rp = Path(p).resolve()
        if rp != root and root not in rp.parents:
            raise ToolUnavailable(f"{label} {rp} is outside the workspace {root}; set workspace_root.", 2)
    studio_command(args, datadir, cfg, _studio_cwd(cfg))
    Path(outdir).mkdir(parents=True, exist_ok=True)
    removed = clear_slice_outputs(outdir, keep=[project])
    proc = studio(args, datadir, cfg)
    validation = validate_slice_output(outdir, exclude=[project])
    validation["process"] = proc.summary()
    validation["removed_stale_outputs"] = removed
    if not proc.ok:
        validation["ok"] = False
        validation["problems"].append(f"Studio exited {proc.returncode}")
    return validation
