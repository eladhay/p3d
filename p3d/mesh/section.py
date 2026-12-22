"""Planar cross-sections of triangle meshes (segment soup), for fit/clearance evidence and inspection."""

from __future__ import annotations

import numpy as np

from .model import Mesh


def section_segments(mesh: Mesh, origin, normal) -> np.ndarray:
    """Return (k, 2, 3) world-space segments where ``mesh`` crosses the plane.

    Half-open: a vertex on the plane counts as below it. A face crosses when it has a vertex above and one on or
    below; it then has exactly two edges that change side, each giving one endpoint (an on-plane vertex itself, not
    an interpolation). So a plane through a vertex or along an edge keeps that face's segment once (an edge in the
    plane comes from the face above it), and a face that only touches the plane at a vertex gives no segment."""
    n = np.asarray(normal, float)
    length = float(np.linalg.norm(n)) if n.shape == (3,) else 0.0
    if not np.isfinite(length) or length == 0.0:
        raise ValueError(f"section normal {normal!r} is not a finite nonzero 3-vector")
    n = n / length
    tri = mesh.triangles
    d = (tri - np.asarray(origin, float)) @ n
    up = d > 0
    crosses = up.any(axis=1) & ~up.all(axis=1)
    tri, d, up = tri[crosses], d[crosses], up[crosses]
    pts, ok = [], []
    for (i, j) in ((0, 1), (1, 2), (2, 0)):
        di, dj = d[:, i], d[:, j]
        hit = up[:, i] != up[:, j]                    # one side strictly above, the other on or below: di != dj
        tt = np.where(hit, di / np.where(hit, di - dj, 1), 0)
        p = tri[:, i] + (tri[:, j] - tri[:, i]) * tt[:, None]
        p = np.where((dj == 0)[:, None], tri[:, j], np.where((di == 0)[:, None], tri[:, i], p))
        pts.append(p); ok.append(hit)
    pts, ok = np.stack(pts, 1), np.stack(ok, 1)
    order = np.argsort(~ok, axis=1, kind="stable")[:, :2]     # exactly two edges change side
    chosen = np.take_along_axis(pts, order[:, :, None], axis=1)
    chosen = chosen[(chosen[:, 0] != chosen[:, 1]).any(axis=1)]    # a touch at one vertex is no segment
    # an edge in the plane with both its faces above (a ridge resting on the plane) comes from each: keep it once
    key = np.where(_before(chosen[:, 0], chosen[:, 1])[:, None, None], chosen, chosen[:, ::-1])
    _, first = np.unique(key.reshape(len(key), 6), axis=0, return_index=True)
    return chosen[np.sort(first)]


def _before(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise lexicographic a <= b, so a segment and its reverse share one key."""
    out = np.ones(len(a), bool)
    decided = np.zeros(len(a), bool)
    for k in range(a.shape[1]):
        lt, gt = a[:, k] < b[:, k], a[:, k] > b[:, k]
        out = np.where(~decided & gt, False, out)
        decided |= lt | gt
    return out


def plot_sections(named_meshes, origin, normal, path, axes=(0, 2), xlim=None, ylim=None, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    fig, ax = plt.subplots(figsize=(7, 7), dpi=110)
    colors = ["#e53935", "#1e88e5", "#43a047", "#fb8c00", "#8e24aa", "#00acc1", "#6d4c41", "#ec407a"]
    for i, (name, mesh) in enumerate(named_meshes):
        seg = section_segments(mesh, origin, normal)
        if len(seg):
            ax.add_collection(LineCollection(seg[:, :, list(axes)], colors=colors[i % len(colors)], linewidths=0.8, label=name))
    ax.autoscale(); ax.set_aspect("equal")
    if xlim: ax.set_xlim(*xlim)
    if ylim: ax.set_ylim(*ylim)
    ax.legend(loc="upper right", fontsize=7); ax.set_title(title, fontsize=9); ax.grid(alpha=0.3)
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)
