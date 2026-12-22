"""Committing a file written beside its target: never over a file that is already there."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path


def temp_beside(out: Path, suffix: str) -> Path:
    """A new, uniquely named empty file in ``out``'s directory (two writers never share one)."""
    fd, tmp = tempfile.mkstemp(dir=out.parent, prefix=f".{out.name}.", suffix=suffix)
    os.close(fd)
    return Path(tmp)


def commit_new(tmp: Path, out: Path) -> None:
    """Move the finished ``tmp`` to ``out``, failing with FileExistsError instead of overwriting a file that
    appeared there meanwhile: a hard link is atomic and refuses an existing target; on a filesystem without hard
    links the target is first claimed by creating it exclusively (O_EXCL, atomic too), then ``tmp`` renamed over
    that claim, and the claim removed again if that rename fails. ``tmp`` is gone afterwards either way."""
    try:
        os.link(tmp, out)
    except FileExistsError:
        os.unlink(tmp)
        raise
    except OSError:                                     # filesystems without hard links
        try:
            os.close(os.open(out, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644))
        except FileExistsError:
            os.unlink(tmp)
            raise
        try:
            os.replace(tmp, out)                        # over our own empty claim, never another writer's file
        except BaseException:
            for f in (out, tmp):                        # our claim and the temp file: nothing half-done is left
                try:
                    os.unlink(f)
                except FileNotFoundError:
                    pass
            raise
        return
    os.unlink(tmp)
