"""Source-freshness primitives (verification-ladder level 1) and small I/O helpers."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional


def sha256_file(path: os.PathLike | str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def source_record(path: os.PathLike | str) -> dict[str, Any]:
    """Absolute path, mtime, size and SHA-256: the skill's 'freshness' record."""
    absolute = os.path.abspath(path)
    stat = os.stat(absolute)
    return {
        "path": absolute,
        "size_bytes": stat.st_size,
        "modified_ns": stat.st_mtime_ns,
        "sha256": sha256_file(absolute),
    }


def json_dumps(value: Any, compact: bool = False) -> str:
    return json.dumps(value, indent=None if compact else 2, sort_keys=True, default=_default)


def _default(obj: Any):
    try:
        import numpy as np

        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except ImportError:  # pragma: no cover
        pass
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serialisable: {type(obj).__name__}")


def emit_json(value: Any, target: Optional[os.PathLike | str] = None, compact: bool = False) -> None:
    text = json_dumps(value, compact) + "\n"
    if target:
        write_atomic(target, text)
    else:
        sys.stdout.write(text)


def write_atomic(target: os.PathLike | str, text: str) -> None:
    """Write via a temporary file and a rename: a run killed mid-write leaves the previous file whole, never a
    truncated one."""
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
