"""Native geometric slicing: exact planar cross-sections per layer, rasterised, for print-readiness analysis.

This is the geometry half of verification-ladder level 6. It does NOT generate G-code, walls, infill or
supports and never replaces Bambu Studio (the authoritative slicer). It answers, per printed volume:
  * real first-layer contact area (not bounding-box contact);
  * where the part starts new islands in mid-air (needs support, or it will fail);
  * overhang area beyond the configured support threshold angle, per layer;
  * regions narrower than one extrusion line (will not print as modelled).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from ..mesh.model import Mesh


@dataclass
class SliceSettings:
    layer_height: float = 0.2
    first_layer_height: float = 0.2
    pixel: float = 0.2                    # raster resolution (mm)
    threshold_angle_deg: float = 30.0     # Bambu support_threshold_angle (from horizontal)
    line_width: float = 0.42
    min_island_mm2: float = 0.5           # ignore raster specks smaller than this


def layer_heights(zmax: float, s: SliceSettings) -> np.ndarray:
    """Slice plane at the middle of every layer."""
    tops = [s.first_layer_height]
    while tops[-1] < zmax - 1e-9:
        tops.append(tops[-1] + s.layer_height)
    tops = np.array(tops)
    bottoms = np.concatenate([[0.0], tops[:-1]])
    return (tops + bottoms) / 2


def _segments_by_layer(mesh: Mesh, zs: np.ndarray):
    tri = mesh.triangles
    zmin, zmax = tri[:, :, 2].min(axis=1), tri[:, :, 2].max(axis=1)
    k0 = np.searchsorted(zs, zmin, "left")
    k1 = np.searchsorted(zs, zmax, "right")
    n = np.maximum(k1 - k0, 0)
    tid = np.repeat(np.arange(len(tri)), n)
    lid = np.repeat(k0, n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
    order = np.argsort(lid, kind="stable")
    return tid[order], lid[order]


def _layer_segments(tri: np.ndarray, z: float) -> np.ndarray:
    d = tri[:, :, 2] - z
    pts, ok = [], []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        di, dj = d[:, i], d[:, j]
        hit = (di < 0) != (dj < 0)
        t = np.where(hit, di / np.where(hit, di - dj, 1.0), 0.0)
        pts.append(tri[:, i, :2] + (tri[:, j, :2] - tri[:, i, :2]) * t[:, None])
        ok.append(hit)
    pts, ok = np.stack(pts, 1), np.stack(ok, 1)
    two = ok.sum(1) == 2
    order = np.argsort(~ok[two], axis=1, kind="stable")[:, :2]
    return np.take_along_axis(pts[two], order[:, :, None], axis=1)


def rasterise(seg: np.ndarray, origin, shape, px: float) -> np.ndarray:
    """Even-odd scanline fill of a closed segment soup. Returns bool[rows, cols]."""
    grid = np.zeros(shape, dtype=bool)
    if not len(seg):
        return grid
    y1, y2 = seg[:, 0, 1], seg[:, 1, 1]
    x1, x2 = seg[:, 0, 0], seg[:, 1, 0]
    lo, hi = np.minimum(y1, y2), np.maximum(y1, y2)
    r0 = np.ceil((lo - origin[1]) / px - 0.5).astype(np.int64)
    r1 = np.ceil((hi - origin[1]) / px - 0.5).astype(np.int64)        # half-open [lo, hi)
    n = np.clip(r1 - r0, 0, None)
    sid = np.repeat(np.arange(len(seg)), n)
    row = np.repeat(r0, n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
    yc = origin[1] + (row + 0.5) * px
    t = (yc - y1[sid]) / (y2[sid] - y1[sid])
    xc = x1[sid] + t * (x2[sid] - x1[sid])
    col = np.ceil((xc - origin[0]) / px - 0.5).astype(np.int64)
    valid = (row >= 0) & (row < shape[0])
    row, col = row[valid], np.clip(col[valid], 0, shape[1])
    toggles = np.zeros((shape[0], shape[1] + 1), dtype=np.int32)
    np.add.at(toggles, (row, col), 1)
    grid = (np.cumsum(toggles, axis=1)[:, :-1] % 2).astype(bool)
    return grid


def analyse_volume(mesh: Mesh, s: SliceSettings, name: str = "") -> dict:
    """Slice one printed volume in its plate pose (Z up, bed at Z=0)."""
    lo, hi = mesh.bounds
    px = s.pixel
    origin = lo[:2] - 2 * px
    shape = (int(math.ceil((hi[1] - lo[1]) / px)) + 5, int(math.ceil((hi[0] - lo[0]) / px)) + 5)
    zs = layer_heights(hi[2], s)
    tid, lid = _segments_by_layer(mesh, zs)
    bounds = np.searchsorted(lid, np.arange(len(zs) + 1))
    tri = mesh.triangles
    reach = s.layer_height / math.tan(math.radians(s.threshold_angle_deg))
    struct = ndimage.generate_binary_structure(2, 1)
    dil_iter = max(1, int(round(reach / px)))
    pix_area = px * px
    min_pix = max(1, int(s.min_island_mm2 / pix_area))
    prev = np.zeros(shape, dtype=bool)
    first_area = None
    floating, overhang_by_layer, thin_layers = [], [], 0
    thin_area_total, overhang_total, max_area = 0.0, 0.0, 0.0
    for k, z in enumerate(zs):
        a, b = bounds[k], bounds[k + 1]
        occ = rasterise(_layer_segments(tri[tid[a:b]], z), origin, shape, px)
        area = occ.sum() * pix_area
        max_area = max(max_area, area)
        if k == 0:
            first_area = area
        supported_zone = ndimage.binary_dilation(prev, struct, iterations=dil_iter) if k else np.ones(shape, bool)
        unsupported = occ & ~supported_zone
        if k:
            ua = unsupported.sum() * pix_area
            if ua >= s.min_island_mm2:
                overhang_by_layer.append((k, float(z), float(ua)))
                overhang_total += ua
            labels, count = ndimage.label(occ)
            if count:
                touched = np.unique(labels[occ & prev])
                sizes = np.bincount(labels.ravel(), minlength=count + 1)
                for lab in range(1, count + 1):
                    if lab not in touched and sizes[lab] >= min_pix:
                        ys, xs = np.nonzero(labels == lab)
                        floating.append({"layer": k + 1, "z_mm": round(float(z), 3),
                                         "area_mm2": round(float(sizes[lab] * pix_area), 2),
                                         "centre_xy_mm": [round(float(origin[0] + (xs.mean() + .5) * px), 2),
                                                          round(float(origin[1] + (ys.mean() + .5) * px), 2)]})
        if area:
            core = ndimage.binary_opening(occ, struct, iterations=max(1, int(round(s.line_width / 2 / px))))
            thin = occ & ~ndimage.binary_dilation(core, struct, iterations=max(1, int(round(s.line_width / 2 / px))))
            ta = thin.sum() * pix_area
            if ta >= s.min_island_mm2:
                thin_layers += 1
                thin_area_total += ta
        prev = occ
    worst = sorted(overhang_by_layer, key=lambda r: -r[2])[:5]
    return {
        "name": name,
        "height_mm": round(float(hi[2]), 3),
        "min_z_mm": round(float(lo[2]), 4),
        "layers": int(len(zs)),
        "first_layer_area_mm2": round(float(first_area or 0.0), 2),
        "max_layer_area_mm2": round(float(max_area), 2),
        "floating_island_starts": floating,
        "floating_island_count": len(floating),
        "overhang_area_mm2_beyond_threshold": round(overhang_total, 1),
        "overhang_layers": len(overhang_by_layer),
        "worst_overhang_layers": [{"layer": k + 1, "z_mm": round(z, 2), "area_mm2": round(a, 2)} for k, z, a in worst],
        "thin_feature_layers": thin_layers,
        "thin_feature_area_mm2": round(thin_area_total, 1),
        "settings": s.__dict__,
    }


def verdict(r: dict) -> str:
    if r["first_layer_area_mm2"] <= 0 or r["min_z_mm"] > 0.1:
        return "NO BED CONTACT - starts in mid-air"
    notes = []
    if r["first_layer_area_mm2"] < 20:
        notes.append("small first layer (adhesion/tipping risk)")
    if r["floating_island_count"]:
        notes.append(f"{r['floating_island_count']} mid-air island start(s): support required")
    if r["overhang_area_mm2_beyond_threshold"] > 0:
        notes.append("overhangs beyond threshold: support required")
    if r["thin_feature_area_mm2"] > 0:
        notes.append("sub-line-width regions")
    return "; ".join(notes) or "self-supporting, no issues found geometrically"
