"""Seven-view renderer (front, rear, left, right, top, bottom, isometric) without any GUI or GPU.

Painter's-algorithm flat shading through matplotlib's Agg backend. This produces *visual fit check*
evidence only. It is never proof of clearance or collision-freedom (skill: 'Evidence language').
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ..fsutil import sha256_file
from ..mesh.io import Part

# camera looks along `forward`; `up` is the screen-up hint
VIEWS = {
    "front": ((0, 1, 0), (0, 0, 1)),     # camera at -Y
    "rear": ((0, -1, 0), (0, 0, 1)),     # camera at +Y
    "left": ((1, 0, 0), (0, 0, 1)),      # camera at -X
    "right": ((-1, 0, 0), (0, 0, 1)),    # camera at +X
    "top": ((0, 0, -1), (0, 1, 0)),      # camera at +Z
    "bottom": ((0, 0, 1), (0, 1, 0)),    # camera at -Z
    "isometric": ((1, 1, -0.8), (0, 0, 1)),
}
# loud, distinguishable diagnostic palette (skill: identification atlas)
PALETTE = ["#e53935", "#1e88e5", "#43a047", "#fdd835", "#8e24aa", "#00acc1", "#fb8c00", "#6d4c41",
           "#ec407a", "#7cb342"]
MAX_FACES = 250_000


def _basis(forward, up):
    f = np.asarray(forward, float)
    f /= np.linalg.norm(f)
    right = np.cross(f, np.asarray(up, float))
    right /= np.linalg.norm(right)
    true_up = np.cross(right, f)
    return f, right, true_up


def render_view(parts: list[Part], view: str, path: str, size_px: int = 700, color_by_part: bool = True,
                colors: list | None = None, max_faces: int = MAX_FACES, clip: tuple | None = None) -> dict:
    """``clip`` = ((xmin,ymin,zmin),(xmax,ymax,zmax)) keeps only faces whose centre lies inside (close-ups)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    f, right, up = _basis(*VIEWS[view])
    polys, shades, depth = [], [], []
    total_faces = sum(len(p.mesh.faces) for p in parts)
    stride = max(1, total_faces // max_faces)
    for index, part in enumerate(parts):
        mesh = part.mesh
        tri = mesh.triangles[::stride]
        normals = mesh.face_normals[::stride]
        if clip is not None:
            centre = tri.mean(axis=1)
            keep = np.all((centre >= np.asarray(clip[0])) & (centre <= np.asarray(clip[1])), axis=1)
            tri, normals = tri[keep], normals[keep]
        facing = normals @ f < 0                       # cull back faces
        tri, normals = tri[facing], normals[facing]
        if not len(tri):
            continue
        uv = np.stack([tri @ right, tri @ up], axis=-1)
        light = np.clip(-(normals @ f), 0, 1) * 0.7 + 0.3
        chosen = colors[index] if colors else (PALETTE[index % len(PALETTE)] if color_by_part else "#b0b7c3")
        base = np.array(matplotlib.colors.to_rgb(chosen))
        if base.max() < 0.12:  # keep black filament readable under flat shading
            base = np.array([0.16, 0.16, 0.18])
        polys.append(uv)
        shades.append(np.clip(base[None, :] * light[:, None], 0, 1))
        depth.append((tri @ f).mean(axis=1))
    fig, ax = plt.subplots(figsize=(size_px / 100, size_px / 100), dpi=100)
    if polys:
        polys, shades, depth = np.concatenate(polys), np.concatenate(shades), np.concatenate(depth)
        order = np.argsort(-depth)                    # far to near
        ax.add_collection(PolyCollection(polys[order], facecolors=shades[order], edgecolors=shades[order],
                                         linewidths=0.35, antialiased=False))
        lo, hi = polys.reshape(-1, 2).min(axis=0), polys.reshape(-1, 2).max(axis=0)
        pad = 0.05 * max((hi - lo).max(), 1e-6)
        ax.set_xlim(lo[0] - pad, hi[0] + pad)
        ax.set_ylim(lo[1] - pad, hi[1] + pad)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(view, fontsize=10)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=100)
    plt.close(fig)
    return {"view": view, "path": os.path.abspath(path), "sha256": sha256_file(path), "faces_drawn_stride": stride}


def render_all(parts: list[Part], outdir: str, prefix: str = "view", size_px: int = 700) -> dict:
    results = [render_view(parts, v, str(Path(outdir) / f"{prefix}-{v}.png"), size_px) for v in VIEWS]
    return {"views": results, "evidence_label": "visual fit check",
            "legend": [{"part": p.name, "color": PALETTE[i % len(PALETTE)]} for i, p in enumerate(parts)],
            "caution": "Renders are visual evidence only; do not report them as collision or clearance validation."}
