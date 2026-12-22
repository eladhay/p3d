"""Mesh-only 3MF edit that preserves everything else byte-for-byte (skill: 'Learned defaults').

Only the named ``.model`` member is rewritten, and only inside ``<vertex .../>`` tags. Every other archive
member (Metadata/, thumbnails, other objects) is copied with its original bytes, name order, compression and
timestamp. The source is never modified and the destination must be new. A change-scope comparison is returned.
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path
from typing import Sequence

from ..fsutil import source_record
from .numbers import number as _fmt
from .report import compare, inspect

VERTEX = re.compile(r"<vertex\b[^>]*?/>")
ATTR = re.compile(r'\b([xyz])="([^"]*)"')


def move_vertices(src: str, dst: str, member: str, box_min: Sequence[float], box_max: Sequence[float],
                  delta: Sequence[float]) -> dict:
    src_p, dst_p = Path(src).resolve(), Path(dst).resolve()
    if dst_p == src_p:
        raise ValueError("destination must differ from the source")
    if dst_p.exists():
        raise FileExistsError(f"{dst} exists; the source and prior versions are preserved")
    lo, hi, d = list(map(float, box_min)), list(map(float, box_max)), list(map(float, delta))
    moved = 0

    def rewrite(match: re.Match) -> str:
        nonlocal moved
        tag = match.group(0)
        coords = {k: float(v) for k, v in ATTR.findall(tag)}
        if set(coords) != {"x", "y", "z"}:
            return tag
        p = [coords["x"], coords["y"], coords["z"]]
        if all(lo[i] <= p[i] <= hi[i] for i in range(3)):
            moved += 1
            new = {axis: _fmt(p[i] + d[i]) for i, axis in enumerate("xyz")}
            return ATTR.sub(lambda m: f'{m.group(1)}="{new[m.group(1)]}"', tag)
        return tag

    with zipfile.ZipFile(src_p) as zin:
        if member not in zin.namelist():
            raise KeyError(f"archive member not found: {member}")
        with zipfile.ZipFile(dst_p, "w") as zout:
            for info in zin.infolist():
                data = zin.read(info.filename)
                if info.filename == member:
                    data = VERTEX.sub(rewrite, data.decode("utf-8")).encode("utf-8")
                clone = zipfile.ZipInfo(info.filename, info.date_time)
                clone.compress_type, clone.external_attr, clone.create_system = info.compress_type, info.external_attr, info.create_system
                zout.writestr(clone, data)
    comparison = compare(inspect(src_p), inspect(dst_p), [])
    return {
        "source": source_record(src_p), "output": source_record(dst_p), "member": member,
        "moved_vertex_count": moved, "region": {"min": lo, "max": hi}, "delta_mm": d,
        "change_scope": comparison,
        "only_target_member_changed": comparison["changed"] == [member] and comparison["same_member_set"],
        "protected_metadata_unchanged": not (comparison["metadata_changed_unallowed"] or comparison["metadata_added"]
                                             or comparison["metadata_removed"]),
        "note": "vertex coordinates are in the member's own object frame, not the build/plate frame",
    }
