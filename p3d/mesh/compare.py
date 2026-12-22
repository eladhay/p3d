"""Ladder level 4 (mesh part): quantify change between two meshes."""

from __future__ import annotations

import argparse
import sys

import numpy as np

from ..fsutil import emit_json, source_record
from .io import load_combined


def compare_meshes(before_path, after_path, vertex_tolerance: float = 1e-9) -> dict:
    before, after = load_combined(before_path), load_combined(after_path)
    same_v = before.vertices.shape == after.vertices.shape
    same_f = before.faces.shape == after.faces.shape
    same_conn = bool(same_f and np.array_equal(before.faces, after.faces))
    vertex_change = None
    if same_v:
        delta = np.abs(after.vertices - before.vertices)
        disp = np.linalg.norm(delta, axis=1)
        changed = disp > vertex_tolerance
        vertex_change = {
            "changed_vertex_count": int(changed.sum()),
            "unchanged_vertex_count": int(len(disp) - changed.sum()),
            "maximum_displacement": float(disp.max()) if len(disp) else 0.0,
            "mean_displacement": float(disp.mean()) if len(disp) else 0.0,
            "maximum_axis_delta": [float(x) for x in delta.max(axis=0)] if len(delta) else [0.0] * 3,
        }
        if changed.any():
            vertex_change["changed_bounds"] = [
                [float(x) for x in before.vertices[changed].min(axis=0)],
                [float(x) for x in before.vertices[changed].max(axis=0)],
            ]
    b = {k: source_record(before_path)[k] for k in ("path", "sha256")}
    a = {k: source_record(after_path)[k] for k in ("path", "sha256")}
    b.update(vertices=len(before.vertices), faces=len(before.faces))
    a.update(vertices=len(after.vertices), faces=len(after.faces))
    return {
        "before": b, "after": a,
        "same_vertex_shape": same_v, "same_face_shape": same_f, "same_connectivity": same_conn,
        "bounds_delta": (after.bounds - before.bounds).tolist(),
        "extents_delta": (after.extents - before.extents).tolist(),
        "volume_delta": float(after.volume - before.volume),
        "surface_area_delta": float(after.area - before.area),
        "vertex_change": vertex_change,
        "evidence_label": "mesh/topology check",
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="p3d compare-meshes", description="Quantify changes between two meshes.")
    p.add_argument("before"); p.add_argument("after")
    p.add_argument("--vertex-tolerance", type=float, default=1e-9)
    p.add_argument("--require-same-topology", action="store_true")
    args = p.parse_args(argv)
    report = compare_meshes(args.before, args.after, args.vertex_tolerance)
    emit_json(report)
    if args.require_same_topology and not (report["same_vertex_shape"] and report["same_connectivity"]):
        print("ERROR: mesh topology differs", file=sys.stderr)
        return 2
    return 0
