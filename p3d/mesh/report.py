"""Ladder levels 2-3: dimensions and topology. Reports only; never repairs the source."""

from __future__ import annotations

import argparse
import sys

import numpy as np

from ..fsutil import emit_json, source_record
from .io import load_parts
from .model import Mesh


def _floats(values) -> list[float]:
    return [float(v) for v in np.asarray(values).reshape(-1)]


def mesh_metrics(mesh: Mesh, name: str) -> dict:
    merged = mesh.merged()
    degenerate = int(merged.degenerate_mask().sum())
    duplicate = int(merged.duplicate_mask().sum())
    analysis = mesh.processed()
    topo = analysis.topology()
    volume = analysis.volume
    referenced = len(np.unique(mesh.faces)) if len(mesh.faces) else 0
    return {
        "name": name,
        "source_vertices": int(len(mesh.vertices)),
        "source_faces": int(len(mesh.faces)),
        "vertices": int(len(analysis.vertices)),
        "faces": int(len(analysis.faces)),
        "bounds": [_floats(r) for r in analysis.bounds],
        "extents": _floats(analysis.extents),
        "centroid": _floats(analysis.centroid),
        "surface_area": float(analysis.area),
        "volume": float(volume),
        "is_watertight": topo["is_watertight"],
        "is_winding_consistent": topo["is_winding_consistent"],
        "is_volume": bool(topo["is_watertight"] and topo["is_winding_consistent"] and volume > 0),
        "euler_number": topo["euler_number"],
        "body_count": topo["body_count"],
        "vertex_connected_body_count": topo["vertex_connected_body_count"],
        "broken_face_count": topo["broken_face_count"],
        "boundary_edge_count": topo["boundary_edge_count"],
        "nonmanifold_edge_count": topo["nonmanifold_edge_count"],
        # counted after coincident-vertex merge; an unmerged STL has no shared indices to compare
        "degenerate_face_count": degenerate,
        "duplicate_face_count": duplicate,
        "unreferenced_vertex_count": int(len(mesh.vertices) - referenced),
    }


def build_report(path) -> dict:
    parts = load_parts(path)
    reports = [mesh_metrics(p.mesh, p.name) for p in parts]
    combined = Mesh.concatenate([p.mesh for p in parts])
    return {
        **{k: v for k, v in source_record(path).items()},
        "source": source_record(path)["path"],
        "part_count": len(reports),
        "parts": reports,
        "combined": mesh_metrics(combined, "combined"),
        "evidence_label": "mesh/topology check",
        "engine": "p3d-native",
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="p3d mesh-report",
                                     description="Report mesh dimensions and topology without modifying the source.")
    parser.add_argument("mesh")
    parser.add_argument("--require-watertight", action="store_true")
    parser.add_argument("--require-volume", action="store_true")
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args(argv)
    report = build_report(args.mesh)
    emit_json(report, compact=args.compact)
    failures = []
    if args.require_watertight and any(not p["is_watertight"] for p in report["parts"]):
        failures.append("one or more parts are not watertight")
    if args.require_volume and any(not p["is_volume"] for p in report["parts"]):
        failures.append("one or more parts are not valid positive volumes")
    for failure in failures:
        print(f"ERROR: {failure}", file=sys.stderr)
    return 2 if failures else 0
