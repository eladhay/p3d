"""Exact point-to-triangle distances (vectorised), for measuring overlaps and gaps without voxel or sample-spacing
error."""

from __future__ import annotations

import threading
from collections import OrderedDict

import numpy as np

from .model import Mesh, content_key, cross


def closest_on_triangles(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Closest point on triangle (a, b, c) to p, row-wise (all arrays (n, 3)). Ericson, Real-Time Collision
    Detection, 5.1.5: region tests on barycentric coordinates."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    out = np.empty_like(p)
    done = np.zeros(len(p), dtype=bool)

    def put(mask, val):
        m = mask & ~done
        out[m] = val[m] if np.ndim(val) == 2 else val
        done[:] |= m

    eps = 1e-30
    put((d1 <= 0) & (d2 <= 0), a)                                                         # vertex a
    put((d3 >= 0) & (d4 <= d3), b)                                                        # vertex b
    put((d6 >= 0) & (d5 <= d6), c)                                                        # vertex c
    v = d1 / np.where(np.abs(d1 - d3) > eps, d1 - d3, eps)
    put((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + ab * v[:, None])                           # edge ab
    w = d2 / np.where(np.abs(d2 - d6) > eps, d2 - d6, eps)
    put((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + ac * w[:, None])                           # edge ac
    w2 = (d4 - d3) / np.where(np.abs((d4 - d3) + (d5 - d6)) > eps, (d4 - d3) + (d5 - d6), eps)
    put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), b + (c - b) * w2[:, None])       # edge bc
    den = va + vb + vc
    den = np.where(np.abs(den) > eps, den, eps)
    put(np.ones(len(p), dtype=bool), a + ab * (vb / den)[:, None] + ac * (vc / den)[:, None])  # face interior
    return out


def surface_distance(points: np.ndarray, triangles: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """Exact distance from each point to the nearest of its candidate triangles. ``candidates``: (n, k) triangle
    indices per point (e.g. the faces of its k nearest surface samples)."""
    n, k = candidates.shape
    tri = triangles[candidates.ravel()]
    q = np.repeat(points, k, axis=0)
    d = np.linalg.norm(closest_on_triangles(q, tri[:, 0], tri[:, 1], tri[:, 2]) - q, axis=1)
    return d.reshape(n, k).min(1)


class SurfaceDistance:
    """Exact distance (and nearest point) to a mesh surface, provably over every face that can be nearest.

    Every face is sampled with spacing s (rows along its longest edge, see ``sdf.surface_points``), so any
    surface point lies within c = 1.2 s of a sample (the sampler's worst case is about 1.12 s). The nearest
    sample bounds the true distance from above by d; a face with a point within d of the query has a sample
    within d + c, so the faces of the samples in that ball are all the candidates. Cost follows the local
    sample density, not the size or shape of the triangles."""

    def __init__(self, mesh, max_samples: int = 1_000_000):
        from scipy.spatial import cKDTree
        from .sdf import surface_points
        self.tri = np.asarray(mesh.triangles, float)
        if not len(self.tri):
            self.tree = None
            return
        e1, e2 = self.tri[:, 1] - self.tri[:, 0], self.tri[:, 2] - self.tri[:, 0]
        area2 = np.linalg.norm(cross(e1, e2), axis=1)              # twice each face's area
        area = float(area2.sum() / 2)
        # sample budget: enough to keep candidate sets small (a few per face), never more than max_samples
        budget = min(max_samples, max(2000, 4 * len(self.tri)))
        self.s = max(1e-3, float(np.sqrt(2 * area / budget)))
        # a face no longer than s is covered by its centroid alone (every point of it within s); larger faces
        # get rows of samples (every point within about 1.12 s)
        longest = np.maximum.reduce([np.linalg.norm(self.tri[:, i] - self.tri[:, (i + 1) % 3], axis=1)
                                     for i in range(3)])
        # the row sampler costs about (L/s + 1)(h/s + 1) per face; widen s until the whole mesh fits the cap
        # (a long skinny face would otherwise take L/s points however small its area)
        h = area2 / np.maximum(longest, 1e-12)
        # every face needs at least its centroid, and the faces longer than s some room on top (half the budget):
        # without it a mesh of more faces than max_samples could not afford one long sliver - s would grow until
        # no face is longer, and the coverage radius, so every ball searched, with it
        cap = max(max_samples, len(self.tri) + max_samples // 2)
        for _ in range(200):
            big_ = longest > self.s
            count = int((~big_).sum() + ((np.ceil(longest[big_] / self.s) + 1) * (np.ceil(h[big_] / self.s) + 2)).sum())
            if count <= cap:
                break
            self.s *= 1.25
        small = longest <= self.s
        pts, faces = [self.tri[small].mean(1)], [np.flatnonzero(small)]
        big = np.flatnonzero(~small)
        if len(big):
            sub = Mesh(self.tri[big].reshape(-1, 3), np.arange(3 * len(big)).reshape(-1, 3))
            p, f = surface_points(sub, self.s, with_faces=True)
            pts.append(p)
            faces.append(big[f])
        self.faces = np.concatenate(faces)
        self.tree = cKDTree(np.vstack(pts))
        self.c = 1.2 * self.s

    def lower_bound(self, points: np.ndarray, reach: float = 8.0) -> np.ndarray:
        """A proven lower bound on the distance (nearest sample minus the coverage radius). The sample search
        stops at ``reach``: farther points get ``reach - c``, still a valid bound, at almost no cost."""
        if self.tree is None:
            return np.full(len(points), np.inf)
        d = self.tree.query(points, distance_upper_bound=reach)[0]
        return np.maximum(np.where(np.isfinite(d), d, reach) - self.c, 0.0)

    def box_bound(self, points: np.ndarray, reach: float = 8.0) -> np.ndarray:
        """``lower_bound``, with the sample search skipped for points at least ``reach`` from the mesh's bounding
        box: their distance to that box bounds the distance to the surface, at no search cost (a body of many
        pieces asks every piece, and most are far from any one point)."""
        if self.tree is None:
            return np.full(len(points), np.inf)
        if not hasattr(self, "box"):
            self.box = (self.tri.min((0, 1)), self.tri.max((0, 1)))
        lo, hi = self.box
        out = np.linalg.norm(np.maximum(np.maximum(lo - points, points - hi), 0.0), axis=1)
        near = np.flatnonzero(out < reach)
        if len(near):
            out[near] = self.lower_bound(points[near], reach)
        return out

    def nearest(self, points: np.ndarray, cap: np.ndarray = None, exact: bool = True,
                bound: np.ndarray = None) -> tuple:
        """(closest surface points, distances) for each query point. With ``cap``, points whose distance
        provably exceeds their cap are not searched (returned as inf). ``exact=False`` stops after the faces of
        the 16 nearest samples: every face is sampled, so the answer is exact unless another face is closer
        than its own nearest sample, and then it is too long by less than the coverage radius c - the mode for
        search loops; final verdicts use the exact default. ``bound``: the caller's own lower bounds for the points,
        when it has them (not searched again)."""
        points = np.asarray(points, float).reshape(-1, 3)
        n = len(points)
        out_d, out_c = np.full(n, np.inf), np.zeros((n, 3))
        if not n or self.tree is None:
            return out_c, out_d
        live = np.arange(n)
        if cap is not None:
            live = np.flatnonzero((self.lower_bound(points) if bound is None else bound) < cap)
            if not len(live):
                return out_c, out_d
        c_live, d_live = self._nearest(points[live], exact)
        out_c[live], out_d[live] = c_live, d_live
        return out_c, out_d

    def _nearest(self, points: np.ndarray, exact: bool = True) -> tuple:
        n = len(points)
        # an exact upper bound first: the faces of the 16 nearest samples. When every sample within that bound
        # + c is among those 16, no other face can be closer and the bound is the answer; only the remaining
        # points need the ball search for every face with a sample inside bound + c
        k = min(16, self.tree.n)
        dk, near = self.tree.query(points, k=k)
        dk, near = dk.reshape(n, k), near.reshape(n, k)
        q = np.repeat(points, k, axis=0)
        t = self.tri[self.faces[near.ravel()]]
        cq = closest_on_triangles(q, t[:, 0], t[:, 1], t[:, 2])
        dq = np.linalg.norm(cq - q, axis=1).reshape(n, k)
        j = dq.argmin(1)
        u = dq[np.arange(n), j]
        out_c, out_d = cq.reshape(n, k, 3)[np.arange(n), j], u.copy()
        todo = np.flatnonzero(u + self.c > dk[:, -1]) if (exact and k < self.tree.n) else np.zeros(0, int)
        if not len(todo):
            return out_c, out_d
        # second stage, vectorised: the 64 nearest samples, keeping those inside bound + c; exact unless even
        # the 64th lies inside (then the ball search)
        K = min(64, self.tree.n)
        dK, nK = self.tree.query(points[todo], k=K)
        dK, nK = dK.reshape(len(todo), K), nK.reshape(len(todo), K)
        r = (u[todo] + self.c)[:, None]
        pi, col = np.nonzero(dK <= r)
        if len(pi):
            fi = self.faces[nK[pi, col]].astype(np.int64)
            key = np.unique(pi.astype(np.int64) * (len(self.tri) + 1) + fi)
            pi, fi = key // (len(self.tri) + 1), key % (len(self.tri) + 1)
            t = self.tri[fi]
            pts = points[todo][pi]
            cc = closest_on_triangles(pts, t[:, 0], t[:, 1], t[:, 2])
            dd = np.linalg.norm(cc - pts, axis=1)
            order = np.lexsort((dd, pi))
            first = order[np.r_[True, pi[order][1:] != pi[order][:-1]]]
            tgt = todo[pi[first]]
            better = dd[first] < out_d[tgt]
            out_d[tgt[better]], out_c[tgt[better]] = dd[first][better], cc[first][better]
        rest = todo[(dK[:, -1] <= (u[todo] + self.c))] if K < self.tree.n else np.zeros(0, int)
        if len(rest):
            c_t, d_t = self._ball(points[rest], u[rest])
            better = d_t < out_d[rest]
            out_c[rest[better]], out_d[rest[better]] = c_t[better], d_t[better]
        return out_c, out_d

    # (point, sample) pairs gathered per ball-search batch: memory stays bounded however many samples lie in
    # each ball (a point deep inside a round part has a large share of the whole surface within its bound)
    BALL_PAIRS = 500_000

    def _ball(self, points: np.ndarray, u: np.ndarray) -> tuple:
        n = len(points)
        r = u + self.c + 1e-9
        counts = np.asarray(self.tree.query_ball_point(points, r, return_length=True), np.int64).reshape(n)
        if counts.sum() <= self.BALL_PAIRS:
            return self._ball_batch(points, r)
        out_d, out_c = np.full(n, np.inf), np.zeros((n, 3))
        start = 0
        while start < n:
            if counts[start] > self.BALL_PAIRS:            # one point alone over the budget: its faces in chunks
                out_c[start], out_d[start] = self._ball_one(points[start], r[start])
                start += 1
                continue
            stop = start + max(1, int(np.searchsorted(np.cumsum(counts[start:]), self.BALL_PAIRS, side="right")))
            out_c[start:stop], out_d[start:stop] = self._ball_batch(points[start:stop], r[start:stop])
            start = stop
        return out_c, out_d

    def _ball_one(self, p: np.ndarray, r: float) -> tuple:
        """Nearest surface point for one query whose ball holds more samples than BALL_PAIRS: the faces are
        scanned in chunks of BALL_PAIRS (their bounding boxes first), so memory stays bounded however much of the
        surface lies within ``r`` - no ball of samples is materialised."""
        best_d, best_c = np.inf, np.zeros(3)
        for s in range(0, len(self.tri), self.BALL_PAIRS):
            t = self.tri[s:s + self.BALL_PAIRS]
            gap = np.maximum(0.0, np.maximum(t.min(1) - p, p - t.max(1)))
            t = t[np.einsum("ij,ij->i", gap, gap) <= r * r]
            if not len(t):
                continue
            q = np.repeat(p[None], len(t), 0)
            cc = closest_on_triangles(q, t[:, 0], t[:, 1], t[:, 2])
            dd = np.linalg.norm(cc - q, axis=1)
            j = int(dd.argmin())
            if dd[j] < best_d:
                best_d, best_c = float(dd[j]), cc[j]
        return best_c, best_d

    def _ball_batch(self, points: np.ndarray, r: np.ndarray) -> tuple:
        n = len(points)
        hits = self.tree.query_ball_point(points, r)
        lens = np.fromiter((len(h) for h in hits), int, n)
        pi = np.repeat(np.arange(n), lens)
        fi = self.faces[np.concatenate([np.asarray(h, int) for h in hits])].astype(np.int64)
        key = np.unique(pi * (len(self.tri) + 1) + fi)                # each (point, face) once
        pi, fi = key // (len(self.tri) + 1), key % (len(self.tri) + 1)
        t = self.tri[fi]
        cc = closest_on_triangles(points[pi], t[:, 0], t[:, 1], t[:, 2])
        dd = np.linalg.norm(cc - points[pi], axis=1)
        order = np.lexsort((dd, pi))                                  # per point, its closest face first
        first = order[np.r_[True, pi[order][1:] != pi[order][:-1]]]
        out_d, out_c = np.full(n, np.inf), np.zeros((n, 3))
        out_d[pi[first]], out_c[pi[first]] = dd[first], cc[first]
        return out_c, out_d

    def __call__(self, points: np.ndarray, exact: bool = True) -> np.ndarray:
        return self.nearest(points, exact=exact)[1]


_INDEX: OrderedDict = OrderedDict()   # least recently used first
_INDEX_BYTES: dict = {}
_INDEX_LOCK = threading.Lock()        # the cache is shared by worker threads (pmap)
INDEX_ENTRIES = 64           # the cache is bounded by entries and by bytes (one index of a large part is tens of MB)
INDEX_BYTES = 1 << 30


def surface_index(mesh) -> "SurfaceDistance":
    """``SurfaceDistance`` for a mesh, shared by content (the same piece indexed once however often it is used).
    Least recently used indexes are dropped first once the cache is over its bounds."""
    from ..telemetry import nbytes
    key = content_key(mesh)
    with _INDEX_LOCK:
        if key in _INDEX:
            _INDEX.move_to_end(key)
            return _INDEX[key]
    index = SurfaceDistance(mesh)                              # built outside the lock
    size = nbytes(index)
    with _INDEX_LOCK:
        if key in _INDEX:                                      # another thread built it meanwhile: share that one
            _INDEX.move_to_end(key)
            return _INDEX[key]
        _INDEX[key], _INDEX_BYTES[key] = index, size
        while len(_INDEX) > 1 and (len(_INDEX) > INDEX_ENTRIES or sum(_INDEX_BYTES.values()) > INDEX_BYTES):
            oldest = next(iter(_INDEX))                        # the newest entry always stays
            del _INDEX[oldest], _INDEX_BYTES[oldest]
    return index


def index_cache_bytes() -> int:
    with _INDEX_LOCK:
        return sum(_INDEX_BYTES.values())


def clear_index_cache() -> None:
    """Drop every cached index (between stages: a later stage poses its meshes anew, so their content differs)."""
    with _INDEX_LOCK:
        _INDEX.clear()
        _INDEX_BYTES.clear()
    from .inside import clear_tester_cache
    clear_tester_cache()


class UnionDistance:
    """Distance to the nearest of several surfaces (a body made of separate pieces), each indexed once."""

    def __init__(self, meshes):
        self.parts = [surface_index(m) for m in meshes]

    def __call__(self, points: np.ndarray, exact: bool = True) -> np.ndarray:
        points = np.asarray(points, float).reshape(-1, 3)
        if len(self.parts) == 1:
            return self.parts[0](points, exact)
        # each point first on its own most promising piece (smallest lower bound), then the other pieces only
        # where their lower bound says they could still be closer
        lbs = np.stack([p.box_bound(points) for p in self.parts])
        first = lbs.argmin(0)
        best = np.full(len(points), np.inf)
        for i, p in enumerate(self.parts):
            sel = np.flatnonzero(first == i)
            if len(sel):
                best[sel] = p.nearest(points[sel], exact=exact)[1]
        for i, p in enumerate(self.parts):
            sel = np.flatnonzero((first != i) & (lbs[i] < best))
            if len(sel):
                best[sel] = np.minimum(best[sel], p.nearest(points[sel], cap=best[sel], exact=exact,
                                                                  bound=lbs[i][sel])[1])
        return best


def nearest_on_surface(points: np.ndarray, mesh) -> tuple:
    """Exact nearest surface point of ``mesh`` for each point. Returns (closest points, distances)."""
    return surface_index(mesh).nearest(np.asarray(points, float).reshape(-1, 3))
