"""Point-in-mesh by +Z ray parity, binned on an XY grid (pure numpy, handles millions of triangles).

Used to separate *intended contact* from *unexpected interpenetration*: a small nearest-point distance cannot
tell a seated joint from a collision (skill: geometry-verification 'Assemblies'). Requires a closed mesh; points
exactly on the surface are ambiguous, so callers should offset or ignore sub-tolerance depths.
"""

from __future__ import annotations

import threading
from collections import OrderedDict

import numpy as np

from .model import Mesh, content_key

PAIR_BATCH = 500_000       # (point, triangle) pairs tested at once: about 80 MB of temporaries
# rays are nudged off shared edges/vertices by a tiny irrational XY offset (classic parity degeneracy)
NUDGE = np.array([1.2345e-7 * np.pi, 2.3456e-7 * np.e, 0.0])


class InsideTester:
    def __init__(self, mesh: Mesh, cell: float = 1.0):
        tri = mesh.triangles
        self.a, self.b, self.c = tri[:, 0], tri[:, 1], tri[:, 2]
        self.cell = cell
        lo = tri[:, :, :2].min(axis=1)
        hi = tri[:, :, :2].max(axis=1)
        self.origin = lo.min(axis=0)
        i0 = np.floor((lo - self.origin) / cell).astype(np.int64)
        i1 = np.floor((hi - self.origin) / cell).astype(np.int64)
        self.ny = int(i1[:, 1].max()) + 1
        spans = (i1 - i0 + 1)
        counts = spans[:, 0] * spans[:, 1]
        tri_ids = np.repeat(np.arange(len(tri)), counts)
        # enumerate every covered cell per triangle
        offs = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
        sx = np.repeat(spans[:, 1], counts)
        cx = np.repeat(i0[:, 0], counts) + offs // sx
        cy = np.repeat(i0[:, 1], counts) + offs % sx
        keys = cx * self.ny + cy
        # within a cell, triangles by their top descending: a +Z ray meets only those whose top is above the
        # point, a prefix of its cell's list (found by one search on a key that orders cells, then tops)
        top = tri[:, :, 2].max(axis=1)
        order = np.lexsort((-top[tri_ids], keys))
        self.keys, self.tris = keys[order], tri_ids[order]
        self.bounds = mesh.bounds
        self.zlo, zhi = float(top.min()) if len(top) else 0.0, float(top.max()) if len(top) else 0.0
        self.zspan = (zhi - self.zlo) * (1 + 1e-9) + 1e-12
        self.zhi = zhi
        self.rank = self.keys + self._depth(top[self.tris])
        # a triangle whose top is below the point by more than this cannot be crossed above it (its crossing
        # height is a convex mix of its corners'); far above the key's rounding at any grid size used here
        self.margin = 1e-6 * self.zspan + 1e-6

    def _depth(self, z):
        """Position within a cell's list for top height ``z``: 0 at the highest top, rising as ``z`` falls."""
        return np.clip((self.zhi - z) / self.zspan, -0.25, 1.25) * 0.5

    def contains(self, points: np.ndarray, chunk: int = 20000, below: bool = False) -> np.ndarray:
        """Odd number of the mesh's triangles above each point (``NUDGE``d); a point outside the mesh's box is
        outside. ``below``: a point under the box (within its XY extent) is tested too, its ray crossing the whole
        mesh - the parity of each triangle crossed, which an open mesh can leave odd there; what one part of a
        soup adds to the parity of the whole (``graph.ports``: a piece's siblings as the whole less the piece)."""
        points = np.asarray(points, float) + NUDGE
        out = np.zeros(len(points), dtype=bool)
        lo, hi = self.bounds
        if below:
            lo = np.array([lo[0], lo[1], -np.inf])
        maybe = np.all((points >= lo) & (points <= hi), axis=1)
        idx_all = np.flatnonzero(maybe)
        for s in range(0, len(idx_all), chunk):
            idx = idx_all[s:s + chunk]
            p = points[idx]
            cell = np.floor((p[:, :2] - self.origin) / self.cell).astype(np.int64)
            k = cell[:, 0] * self.ny + cell[:, 1]
            start = np.searchsorted(self.keys, k, "left")
            stop = np.searchsorted(self.keys, k, "right")
            # only the triangles whose top is above the point (less the margin): the rest cannot be crossed
            stop = np.clip(np.searchsorted(self.rank, k + self._depth(p[:, 2] - self.margin), "right"), start, stop)
            n = stop - start
            # points in a dense cell each meet many triangles: the (point, triangle) pairs are tested in batches of
            # at most PAIR_BATCH (a point meeting more is split), so memory stays bounded however fine the mesh
            ends = np.cumsum(n)
            s0 = 0
            while s0 < len(p):
                base = ends[s0 - 1] if s0 else 0
                s1 = max(s0 + 1, int(np.searchsorted(ends, base + PAIR_BATCH, "right")))
                if n[s0] > PAIR_BATCH:
                    # one point meeting more triangles than a batch: its triangles in parts, parities combined
                    odd = False
                    for off in range(0, int(n[s0]), PAIR_BATCH):
                        part = np.array([min(PAIR_BATCH, int(n[s0]) - off)])
                        odd ^= bool(self._parity(p[s0:s0 + 1], start[s0:s0 + 1] + off, part)[0])
                    out[idx[s0]] = odd
                elif ends[s1 - 1] > base:
                    out[idx[s0:s1]] = self._parity(p[s0:s1], start[s0:s1], n[s0:s1])
                s0 = s1
        return out

    def _parity(self, p: np.ndarray, start: np.ndarray, n: np.ndarray) -> np.ndarray:
        """Odd number of triangles above each point (``n`` candidate triangles from ``start`` in the cell list)."""
        pid = np.repeat(np.arange(len(p)), n)
        tid = self.tris[np.repeat(start, n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))]
        P = p[pid]
        A, B, C = self.a[tid], self.b[tid], self.c[tid]
        v0, v1, v2 = C[:, :2] - A[:, :2], B[:, :2] - A[:, :2], P[:, :2] - A[:, :2]
        den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            u = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
            v = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
            # vertical faces (den == 0) give inf/nan here and are excluded by the first term
            hit = (den != 0) & (u >= 0) & (v >= 0) & (u + v < 1)
        u, v = np.where(hit, u, 0.0), np.where(hit, v, 0.0)
        z = A[:, 2] + u * (C[:, 2] - A[:, 2]) + v * (B[:, 2] - A[:, 2])
        hit &= z > P[:, 2]
        crossings = np.bincount(pid[hit], minlength=len(p))
        return crossings % 2 == 1


def fitted_cell(mesh: Mesh, coarsest: float = 1.0, finest: float = 0.25) -> float:
    """A grid cell for an ``InsideTester`` of ``mesh`` sized to its triangles: three times the side of its mean
    triangle, within [``finest``, ``coarsest``]. A point's ray tests every triangle listed in its cell above it, so
    a 1 mm cell over a dense mesh (triangles 0.1 mm across) tests a hundred triangles per surface it passes for the
    one it crosses. The answer does not depend on the cell (every triangle a ray can cross is listed in its
    cell); a finer one costs a little memory (a triangle is listed in each cell it covers) for each test."""
    mean = float(mesh.area) / max(len(mesh.faces), 1)
    return float(np.clip(3.0 * np.sqrt(mean), finest, coarsest))


_TESTERS: OrderedDict = OrderedDict()     # (mesh content, cell) -> tester, least recently used first
_TESTER_BYTES: dict = {}
_TESTER_LOCK = threading.Lock()           # the cache is shared by worker threads (pmap)
TESTER_BYTES = 512 << 20     # bound on the testers held (a 1M-face mesh's is about 0.2 GB)


def inside_tester(mesh: Mesh, cell: float = 1.0) -> InsideTester:
    """An ``InsideTester`` for ``mesh`` at ``cell``, shared by content: the same piece (a cutter, a cavity, a
    member) is gridded once however many callers test against it. The tester is read-only once built, so sharing
    it changes no answer. Bounded in bytes, least recently used dropped first; cleared with the surface indexes
    (``distance.clear_index_cache``)."""
    from ..telemetry import nbytes
    key = (content_key(mesh), float(cell))
    with _TESTER_LOCK:
        tester = _TESTERS.get(key)
        if tester is not None:
            _TESTERS.move_to_end(key)
            return tester
    tester = InsideTester(mesh, cell=cell)        # built outside the lock: other threads keep going
    size = nbytes(tester)
    if size > TESTER_BYTES:                       # larger than the whole bound: used by this caller only, not held
        return tester
    with _TESTER_LOCK:
        if key in _TESTERS:                       # another thread built it meanwhile: share that one
            _TESTERS.move_to_end(key)
            return _TESTERS[key]
        _TESTERS[key], _TESTER_BYTES[key] = tester, size
        while sum(_TESTER_BYTES.values()) > TESTER_BYTES:
            oldest = next(iter(_TESTERS))
            del _TESTERS[oldest], _TESTER_BYTES[oldest]
    return tester


def tester_cache_bytes() -> int:
    with _TESTER_LOCK:
        return sum(_TESTER_BYTES.values())


def clear_tester_cache() -> None:
    with _TESTER_LOCK:
        _TESTERS.clear()
        _TESTER_BYTES.clear()


def penetration(moving: Mesh, fixed: Mesh, samples: int = 40000, seed: int = 0, contact_tol: float = 0.3) -> dict:
    """Fraction of ``moving`` surface samples lying inside ``fixed`` deeper than ``contact_tol``.

    Samples on a shared (glued) surface are ambiguous for ray parity, so points within ``contact_tol`` of the
    fixed surface count as contact, not penetration.
    """
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(seed)
    k = min(samples, len(moving.faces))
    idx = rng.choice(len(moving.faces), k, replace=False)
    pts = moving.triangles_center[idx]
    inside = inside_tester(fixed).contains(pts)
    tree = cKDTree(fixed.triangles_center)
    surf, _ = tree.query(pts)              # to the nearest face centre: an upper bound on the surface distance
    if inside.any():
        # inside points are judged on the true distance to the surface (a coarse face's centre can lie far to
        # the side of a shallow overlap)
        from .distance import surface_index
        surf = surf.copy()
        surf[inside] = surface_index(fixed)(pts[inside])
    contact = surf <= contact_tol
    deep = inside & ~contact
    depth = surf[deep]
    return {"samples": int(k), "contact_tol_mm": contact_tol,
            "contact_fraction": float(contact.mean()),
            "inside_fraction": float(deep.mean()),
            "inside_count": int(deep.sum()),
            "depth_p50_mm": float(np.median(depth)) if len(depth) else 0.0,
            "depth_p95_mm": float(np.quantile(depth, 0.95)) if len(depth) else 0.0,
            "depth_max_mm": float(depth.max()) if len(depth) else 0.0}
