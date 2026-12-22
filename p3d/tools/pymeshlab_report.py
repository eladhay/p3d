#!/usr/bin/env python3
"""Independent, non-repairing mesh report using the MeshLab geometry stack."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path
import sys

import numpy as np
import pymeshlab


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mesh_report(path: Path) -> dict:
    mesh_set = pymeshlab.MeshSet()
    mesh_set.load_new_mesh(str(path))
    mesh = mesh_set.current_mesh()
    vertices = np.asarray(mesh.vertex_matrix(), dtype=np.float64)
    faces = np.asarray(mesh.face_matrix(), dtype=np.int64)

    topology = dict(mesh_set.apply_filter("get_topological_measures"))
    geometry = dict(mesh_set.apply_filter("get_geometric_measures"))

    triangles = vertices[faces] if len(faces) else np.empty((0, 3, 3))
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    doubled_areas = np.linalg.norm(cross, axis=1)
    repeated_index = np.any(
        np.stack(
            [
                faces[:, 0] == faces[:, 1],
                faces[:, 1] == faces[:, 2],
                faces[:, 2] == faces[:, 0],
            ],
            axis=1,
        ),
        axis=1,
    ) if len(faces) else np.array([], dtype=bool)
    degenerate = repeated_index | (doubled_areas <= 1e-12)

    canonical_faces = np.sort(faces, axis=1) if len(faces) else faces
    duplicate_faces = int(len(canonical_faces) - len(np.unique(canonical_faces, axis=0)))

    edge_directions: dict[tuple[int, int], list[int]] = {}
    for a, b, c in faces:
        for start, end in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            key = (min(start, end), max(start, end))
            edge_directions.setdefault(key, []).append(1 if start < end else -1)
    inconsistent_two_face_edges = sum(
        1 for directions in edge_directions.values()
        if len(directions) == 2 and directions[0] == directions[1]
    )

    signed_volume = float(
        np.einsum(
            "ij,ij->i",
            triangles[:, 0],
            np.cross(triangles[:, 1], triangles[:, 2]),
        ).sum() / 6.0
    ) if len(faces) else 0.0

    bounds_min = vertices.min(axis=0) if len(vertices) else np.zeros(3)
    bounds_max = vertices.max(axis=0) if len(vertices) else np.zeros(3)
    is_closed = int(topology["boundary_edges"]) == 0
    is_two_manifold = bool(topology["is_mesh_two_manifold"])
    winding_consistent = inconsistent_two_face_edges == 0

    stat = path.stat()
    return {
        "tool": "PyMeshLab",
        "tool_version": importlib.metadata.version("pymeshlab"),
        "runtime_arch": platform.machine(),
        "source": {
            "path": str(path.resolve()),
            "mtime_ns": stat.st_mtime_ns,
            "size_bytes": stat.st_size,
            "sha256": sha256(path),
        },
        "mesh": {
            "vertices": int(len(vertices)),
            "faces": int(len(faces)),
            "bounds_mm": [bounds_min.tolist(), bounds_max.tolist()],
            "extents_mm": (bounds_max - bounds_min).tolist(),
            "surface_area_mm2": float(geometry.get("surface_area", 0.0)),
            "absolute_volume_mm3": float(abs(geometry.get("mesh_volume", 0.0))),
            "signed_volume_mm3": signed_volume,
            "connected_components": int(topology["connected_components_number"]),
            "boundary_edges": int(topology["boundary_edges"]),
            "non_two_manifold_edges": int(topology["non_two_manifold_edges"]),
            "non_two_manifold_vertices": int(topology["non_two_manifold_vertices"]),
            "degenerate_faces": int(np.count_nonzero(degenerate)),
            "duplicate_faces": duplicate_faces,
            "inconsistent_two_face_edges": inconsistent_two_face_edges,
            "is_closed": is_closed,
            "is_two_manifold": is_two_manifold,
            "winding_consistent": winding_consistent,
            "positive_signed_volume": signed_volume > 0,
        },
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mesh", type=Path)
    parser.add_argument("--require-closed", action="store_true")
    parser.add_argument("--require-two-manifold", action="store_true")
    parser.add_argument("--require-positive-volume", action="store_true")
    args = parser.parse_args(argv)

    if not args.mesh.is_file():
        parser.error(f"mesh not found: {args.mesh}")

    report = mesh_report(args.mesh)
    mesh = report["mesh"]
    failures = []
    if args.require_closed and not mesh["is_closed"]:
        failures.append("mesh is not closed")
    if args.require_two_manifold and not mesh["is_two_manifold"]:
        failures.append("mesh is not two-manifold")
    if args.require_positive_volume and not mesh["positive_signed_volume"]:
        failures.append("mesh does not have positive signed volume")
    report["requirements"] = {"passed": not failures, "failures": failures}
    json.dump(report, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
