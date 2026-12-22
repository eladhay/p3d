"""Ladder level 6 (geometry half): real horizontal bed-contact area per volume.

A bounding-box minimum at Z=0 is not bed support. This measures downward-facing, near-horizontal
facet area lying on the bed plane, per model volume.
"""

from __future__ import annotations

import numpy as np

from ..mesh.io import Part


def bed_contact(parts: list[Part], bed_z: float = 0.0, tolerance: float = 0.05,
                angle_deg: float = 5.0, first_layer_height: float = 0.2) -> list[dict]:
    result = []
    cos_limit = np.cos(np.deg2rad(angle_deg))
    for part in parts:
        mesh = part.mesh.processed()
        if not len(mesh.faces):
            result.append({"name": part.name, "contact_area_mm2": 0.0})
            continue
        normals, areas, centers = mesh.face_normals, mesh.area_faces, mesh.triangles_center
        down = normals[:, 2] <= -cos_limit
        on_bed = down & (np.abs(centers[:, 2] - bed_z) <= tolerance)
        in_first_layer = down & (centers[:, 2] >= bed_z - tolerance) & (centers[:, 2] <= bed_z + first_layer_height)
        lo, hi = mesh.bounds
        footprint = float((hi[0] - lo[0]) * (hi[1] - lo[1]))
        contact = float(areas[on_bed].sum())
        result.append({
            "name": part.name,
            "min_z": float(lo[2]),
            "bbox_min_touches_bed": bool(abs(lo[2] - bed_z) <= tolerance),
            "contact_area_mm2": contact,
            "first_layer_downfacing_area_mm2": float(areas[in_first_layer].sum()),
            "bbox_footprint_mm2": footprint,
            "contact_fraction_of_footprint": contact / footprint if footprint > 0 else 0.0,
            "starts_above_bed": bool(lo[2] > bed_z + first_layer_height),
            "note": "bbox contact alone is not bed support" if (abs(lo[2] - bed_z) <= tolerance and contact == 0) else "",
        })
    return result
