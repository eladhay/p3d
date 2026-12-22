"""Configuration: replaces every machine-specific path that the skill hard-coded.

Resolution order: explicit environment variable > ``$P3D_CONFIG`` / ``~/.config/p3d/config.toml``
> platform default. Nothing here touches the network or the filesystem beyond reading config.
"""

from __future__ import annotations

import os
import platform
import shutil
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Optional

# Pinned official OpenSCAD 2026.01.19 image digests, carried over from the skill.
OPENSCAD_IMAGE_ARM64 = "openscad/openscad@sha256:3b2afd92f0bb41b2d3455dccdbc3b4ccc3b1647117d2f585cef5f20712efe220"
OPENSCAD_IMAGE_AMD64 = "openscad/openscad@sha256:bcad1fa4c87ff8dc22c2b336b901675990b683fc16df1ab21f628425111a221a"

# Where the official Linux AppImage is extracted (docker/bambu-studio uses the same path inside the image).
LINUX_BAMBU = "/opt/bambu-studio/AppRun"
HMS_CANDIDATES = ("/opt/bambu-studio/resources/hms", "~/.local/share/p3d/hms")


def _config_path() -> Path:
    explicit = os.environ.get("P3D_CONFIG")
    if explicit:
        return Path(explicit)
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "p3d" / "config.toml"


@dataclass
class Config:
    workspace_root: str = ""            # OpenSCAD container mount root; defaults to CWD
    bambu_studio_bin: str = ""          # native Linux Bambu Studio executable (extracted AppImage)
    bambu_runtime: str = "auto"         # auto (native when installed, else container) | native | container
    bambu_image: str = "p3d/bambu-studio:02.08.02.61"
    prusaslicer_bin: str = ""           # optional secondary slicer
    openscad_mode: str = "auto"         # auto (pinned native install, else container) | native | container
    sandbox: str = "auto"               # auto | bwrap | none - isolation for native tool runs
    tools_dir: str = ""                 # where `p3d setup` installs pinned AppImages
    openscad_bin: str = ""
    docker_bin: str = ""
    docker_host: str = ""               # optional remote/rootless Docker Engine endpoint
    openscad_image: str = ""
    automation_python: str = ""         # interpreter with cadquery / pymeshlab, if any
    hms_catalog_dir: str = ""
    anthropic_model: str = "claude-sonnet-5-5"
    extra: dict = field(default_factory=dict)

    @classmethod
    def load(cls) -> "Config":
        data: dict = {}
        path = _config_path()
        if path.is_file():
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        cfg = cls()
        known = {f.name for f in fields(cls)}
        for key, value in data.items():
            if key in known and key != "extra":
                setattr(cfg, key, value)
            else:
                cfg.extra[key] = value
        env = {
            "P3D_WORKSPACE_ROOT": "workspace_root", "BAMBU_STUDIO_BIN": "bambu_studio_bin", "P3D_BAMBU_RUNTIME": "bambu_runtime", "P3D_BAMBU_IMAGE": "bambu_image",
            "P3D_PRUSA_BIN": "prusaslicer_bin", "P3D_OPENSCAD_MODE": "openscad_mode",
            "OPENSCAD_BIN": "openscad_bin", "OPENSCAD_DOCKER_BIN": "docker_bin",
            "OPENSCAD_DOCKER_HOST": "docker_host", "P3D_DOCKER_HOST": "docker_host",
            "OPENSCAD_IMAGE": "openscad_image", "OPENSCAD_WORKSPACE_ROOT": "workspace_root",
            "P3D_AUTOMATION_PYTHON": "automation_python", "P3D_HMS_CATALOG_DIR": "hms_catalog_dir",
            "P3D_MODEL": "anthropic_model", "P3D_SANDBOX": "sandbox", "P3D_TOOLS_DIR": "tools_dir",
        }
        for var, attr in env.items():
            if os.environ.get(var):
                setattr(cfg, attr, os.environ[var])
        cfg._fill_defaults()
        return cfg

    # -- defaults (Linux; no platform-specific branches) -----------------------------------
    def _fill_defaults(self) -> None:
        for key in ("workspace_root", "bambu_studio_bin", "prusaslicer_bin", "openscad_bin", "docker_bin",
                    "automation_python", "hms_catalog_dir", "tools_dir"):
            if getattr(self, key):
                setattr(self, key, os.path.expanduser(getattr(self, key)))
        if not self.workspace_root:
            self.workspace_root = os.getcwd()
        if not self.tools_dir:
            self.tools_dir = str(Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "p3d" / "tools")
        if not self.bambu_studio_bin:
            self.bambu_studio_bin = (self.pinned_install("bambu-studio") or shutil.which("bambu-studio")
                                     or shutil.which("BambuStudio")
                                     or (LINUX_BAMBU if os.access(LINUX_BAMBU, os.X_OK) else ""))
        if not self.docker_bin:
            local = Path.home() / ".local" / "bin" / "docker"
            self.docker_bin = str(local) if local.is_file() else (shutil.which("docker") or "")
        if not self.openscad_image:
            self.openscad_image = (
                OPENSCAD_IMAGE_ARM64 if platform.machine() in ("arm64", "aarch64") else OPENSCAD_IMAGE_AMD64
            )
        if not self.openscad_bin:
            self.openscad_bin = self.pinned_install("openscad") or shutil.which("openscad") or ""
        if not self.hms_catalog_dir:
            studio = self.pinned_install("bambu-studio")
            for cand in ((str(Path(studio).parent / "resources" / "hms"),) if studio else ()) + HMS_CANDIDATES:
                if Path(cand).expanduser().is_dir():
                    self.hms_catalog_dir = str(Path(cand).expanduser())
                    break

    def pinned_install(self, tool: str) -> str:
        """AppRun of the checksum-verified install made by `p3d setup <tool>`, or ''."""
        try:
            import json
            data = json.loads((Path(self.tools_dir) / tool / "installed.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return ""
        apprun = data.get("apprun", "")
        return apprun if apprun and os.access(apprun, os.X_OK) else ""

    def is_pinned(self, tool: str, binary: str) -> bool:
        pinned = self.pinned_install(tool)
        return bool(pinned) and os.path.realpath(pinned) == os.path.realpath(binary or "")

    def docker_prefix(self) -> list[str]:
        """``docker`` plus ``--host`` when a non-default Engine endpoint is configured."""
        return [self.docker_bin, *(["--host", self.docker_host] if self.docker_host else [])]
