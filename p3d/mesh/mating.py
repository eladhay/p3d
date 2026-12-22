#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from ..fsutil import sha256_file as sha256
from .io import load_combined, parse_transform


def floats(values):
    return [float(value) for value in np.asarray(values).reshape(-1)]


def weighted_quantile(values, weights, quantiles):
    order = np.argsort(values)
    values = values[order]
    weights = weights[order]
    cumulative = np.cumsum(weights) - 0.5 * weights
    cumulative /= weights.sum()
    return np.interp(quantiles, cumulative, values)


def densest_plane_cluster(coordinates, areas, tolerance, requested_coordinate=None):
    if requested_coordinate is not None:
        center = float(requested_coordinate)
        keep = np.abs(coordinates - center) <= tolerance
        return keep, center

    order = np.argsort(coordinates)
    sorted_coordinates = coordinates[order]
    sorted_areas = areas[order]
    cumulative = np.r_[0.0, np.cumsum(sorted_areas)]
    best = (0.0, 0, 0)
    right = 0
    for left in range(len(order)):
        right = max(right, left)
        while right + 1 < len(order) and (
            sorted_coordinates[right + 1] - sorted_coordinates[left] <= 2.0 * tolerance
        ):
            right += 1
        area = cumulative[right + 1] - cumulative[left]
        if area > best[0]:
            best = (float(area), left, right)
    _, left, right = best
    window = slice(left, right + 1)
    center = float(weighted_quantile(
        sorted_coordinates[window], sorted_areas[window], [0.5]
    )[0])
    keep = np.abs(coordinates - center) <= tolerance
    return keep, center


def plane_report(mesh, target_normal, axis, angle_deg, cluster_tolerance, requested_coordinate):
    face_normals = np.asarray(mesh.face_normals)
    face_areas = np.asarray(mesh.area_faces)
    centers = np.asarray(mesh.triangles_center)
    aligned = (face_normals @ target_normal) >= np.cos(np.deg2rad(angle_deg))
    face_ids = np.flatnonzero(aligned)
    if not len(face_ids):
        raise ValueError("No faces matched the requested mating-face normal")
    coordinates = centers[face_ids] @ axis
    areas = face_areas[face_ids]
    clustered, _ = densest_plane_cluster(
        coordinates, areas, cluster_tolerance, requested_coordinate
    )
    face_ids = face_ids[clustered]
    if not len(face_ids):
        raise ValueError("No faces remained in the requested plane cluster")
    coordinates = centers[face_ids] @ axis
    areas = face_areas[face_ids]
    normal = np.average(face_normals[face_ids], axis=0, weights=areas)
    normal /= np.linalg.norm(normal)
    quantiles = weighted_quantile(coordinates, areas, [0.05, 0.5, 0.95])
    return {
        "face_count": int(len(face_ids)),
        "area_mm2": float(areas.sum()),
        "normal": floats(normal),
        "plane_coordinate_mm": float(quantiles[1]),
        "coordinate_q05_q50_q95_mm": floats(quantiles),
        "coordinate_spread_q05_q95_mm": float(quantiles[2] - quantiles[0]),
    }


def source_report(path):
    stat = os.stat(path)
    return {
        "path": os.path.abspath(path),
        "size_bytes": stat.st_size,
        "modified_ns": stat.st_mtime_ns,
        "sha256": sha256(path),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="p3d mating-plane",
        description=(
            "Measure signed separation or overlap between dominant opposing mating planes. "
            "Positive separation means the child remains short of the parent plane; negative "
            "separation means overlap."
        )
    )
    parser.add_argument("parent")
    parser.add_argument("child")
    parser.add_argument("--axis", type=float, nargs=3, required=True,
                        metavar=("X", "Y", "Z"),
                        help="World-space seating direction from child toward parent")
    parser.add_argument("--parent-transform",
                        help="Quoted 12-value 3MF transform or 16-value row-major matrix")
    parser.add_argument("--child-transform",
                        help="Quoted 12-value 3MF transform or 16-value row-major matrix")
    parser.add_argument("--parent-translate", type=float, nargs=3, default=(0.0, 0.0, 0.0))
    parser.add_argument("--child-translate", type=float, nargs=3, default=(0.0, 0.0, 0.0))
    parser.add_argument("--angle-deg", type=float, default=5.0)
    parser.add_argument("--plane-cluster-tol", type=float, default=0.25)
    parser.add_argument("--parent-plane-coordinate", type=float)
    parser.add_argument("--child-plane-coordinate", type=float)
    parser.add_argument("--target-overlap", type=float)
    parser.add_argument("--max-separation", type=float)
    parser.add_argument("--max-overlap", type=float)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args(argv)

    axis = np.asarray(args.axis, dtype=float)
    length = np.linalg.norm(axis)
    if length <= np.finfo(float).eps:
        parser.error("--axis must be non-zero")
    axis /= length

    parent = load_combined(args.parent)
    child = load_combined(args.child)
    parent.apply_transform(parse_transform(args.parent_transform))
    child.apply_transform(parse_transform(args.child_transform))
    parent.apply_translation(args.parent_translate)
    child.apply_translation(args.child_translate)

    parent_plane = plane_report(
        parent, -axis, axis, args.angle_deg, args.plane_cluster_tol,
        args.parent_plane_coordinate,
    )
    child_plane = plane_report(
        child, axis, axis, args.angle_deg, args.plane_cluster_tol,
        args.child_plane_coordinate,
    )
    separation = (
        parent_plane["plane_coordinate_mm"] - child_plane["plane_coordinate_mm"]
    )
    report = {
        "parent_source": source_report(args.parent),
        "child_source": source_report(args.child),
        "axis_child_toward_parent": floats(axis),
        "normal_angle_tolerance_deg": args.angle_deg,
        "plane_cluster_tolerance_mm": args.plane_cluster_tol,
        "parent_plane": parent_plane,
        "child_plane": child_plane,
        "signed_separation_mm": float(separation),
        "interpretation": (
            "separated" if separation > 0.0 else "overlapping" if separation < 0.0 else "coplanar"
        ),
    }
    if args.target_overlap is not None:
        report["target_overlap_mm"] = float(args.target_overlap)
        report["recommended_child_shift_along_axis_mm"] = float(
            separation + args.target_overlap
        )

    failures = []
    if args.max_separation is not None and separation > args.max_separation:
        failures.append(
            f"separation {separation:.6f} mm exceeds {args.max_separation:.6f} mm"
        )
    overlap = max(0.0, -separation)
    if args.max_overlap is not None and overlap > args.max_overlap:
        failures.append(
            f"overlap {overlap:.6f} mm exceeds {args.max_overlap:.6f} mm"
        )
    report["passed_requested_limits"] = not failures
    report["failures"] = failures
    print(json.dumps(report, indent=None if args.compact else 2, sort_keys=True))
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
