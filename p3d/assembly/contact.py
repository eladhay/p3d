"""Exact contact against a part's material: its solid minus its own negative volumes (cavities).

A part's material is bounded by two kinds of surface: the solid's faces that no cavity removes, and the
cavities' walls where they lie inside the solid and inside no other cavity. Sampled contact tests can miss a
small patch on a large part; ``touches_material`` measures the true surfaces instead."""
from __future__ import annotations

import numpy as np

from ..mesh.model import Mesh
from .params import group

PLACE = group("placement")


def inside_any(pts: np.ndarray, meshes: list) -> np.ndarray:
    """Mask of points inside any of ``meshes`` (closed pieces; overlapping pieces are tested one by one)."""
    from ..mesh.inside import inside_tester
    out = np.zeros(len(pts), bool)
    for m in meshes:
        lo, hi = m.bounds
        box = np.all((pts >= lo - 1e-9) & (pts <= hi + 1e-9), axis=1) & ~out
        if box.any():
            out[np.flatnonzero(box)[inside_tester(m).contains(pts[box])]] = True
    return out


def wall_samples(solid: Mesh, cavities: list, n: int, seed: int = 0) -> np.ndarray:
    """Samples of the cavity walls that bound material: inside ``solid`` and inside no other cavity."""
    from ..mesh.inside import inside_tester
    from .rigid import area_samples
    walls = []
    for i, c in enumerate(cavities):
        w = area_samples(c, n, seed=seed + i)
        w = w[inside_tester(solid).contains(w)]
        others = [d for j, d in enumerate(cavities) if j != i]
        if others and len(w):
            w = w[~inside_any(w, others)]
        walls.append(w)
    return np.vstack(walls) if walls else np.zeros((0, 3))


def face_components(mesh: Mesh) -> tuple:
    """(number of connected pieces, piece label of each face), coincident vertices welded first."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    if not len(mesh.faces):
        return 1, np.zeros(0, int)
    key = np.round(mesh.vertices, 6)
    _, weld = np.unique(key, axis=0, return_inverse=True)
    weld = weld.reshape(-1)
    f = weld[mesh.faces]
    n = int(weld.max()) + 1
    rows = np.concatenate([f[:, 0], f[:, 1]])
    cols = np.concatenate([f[:, 1], f[:, 2]])
    k, lab = connected_components(coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)), directed=False)
    return k, lab[f[:, 0]]


def compact_piece(vertices: np.ndarray, faces: np.ndarray) -> Mesh:
    """The mesh of ``faces`` with only the ``vertices`` they use, in their order (faces renumbered): the same
    triangles in the same order. A piece of a dense part that kept the part's whole vertex array would cost every
    vertex-wide step on it (welding, its own split into pieces, hashing its content) the whole part's vertices."""
    used = np.unique(faces)
    return Mesh(vertices[used], np.searchsorted(used, faces))


def connected_pieces(mesh: Mesh, labels: bool = False):
    """Connected pieces of a mesh, coincident vertices welded first (a soup of loose triangles stays whole).
    With ``labels``: (pieces, the piece index of each face, -1 for faces of dropped scraps)."""
    k, face_lab = face_components(mesh)
    if k <= 1:
        return ([mesh], np.zeros(len(mesh.faces), int)) if labels else [mesh]
    out, owner = [], np.full(len(mesh.faces), -1)
    # the faces grouped by piece in one stable sort (each group's faces in mesh order), not one pass over every face
    # per label: every vertex no face uses is a label of its own (a mesh holding unused vertices can have hundreds
    # of thousands, each such pass over all its faces)
    order = np.argsort(face_lab, kind="stable")
    labs, first, count = np.unique(face_lab[order], return_index=True, return_counts=True)
    for i, s, n in zip(labs, first, count):
        if n >= 4:
            sel = order[s:s + n]
            owner[sel] = len(out)
            out.append(compact_piece(mesh.vertices, mesh.faces[sel]))
    return (out, owner) if labels else out


CLIP_FACES = 64     # faces whose clipped-search candidates are built at once


def material_distance(q: np.ndarray, solid: Mesh, cavities: list, cap: float = None) -> np.ndarray:
    """Distance from each point to the material boundary of ``solid`` minus ``cavities``: solid face points no
    cavity removes, and cavity wall points inside the solid and inside no other cavity (inf where none lies
    within ``cap``). Exact where the nearest point of the solid, or of a cavity, bounds material. Where it does
    not (a socket's removed lid is nearest, or a wall's nearest point is outside the solid), the surfaces within
    reach are searched where they survive (``_clipped_nearest``): a side face next to the socket, or the rim
    where a partly removed face meets the cavity, is then found to within reach / CLIP_STEPS."""
    from ..mesh.distance import surface_index
    from ..mesh.inside import inside_tester
    q = np.asarray(q, float).reshape(-1, 3)
    capv = None if cap is None else np.full(len(q), cap)
    index = surface_index(solid)
    near, d = index.nearest(q, cap=capv)
    rejected = []                                        # (surface index, keep test, points, their raw distance)
    if cavities:
        ok = np.isfinite(d)
        if ok.any():
            ok[ok] = ~inside_any(near[ok], cavities)          # a face a cavity removes is not material
        miss = np.isfinite(d) & ~ok
        if miss.any():
            rejected.append((index, lambda x: ~inside_any(x, cavities), np.flatnonzero(miss), d[miss]))
        d = np.where(ok, d, np.inf)
    inside = inside_tester(solid) if cavities else None
    for i, c in enumerate(cavities or []):
        near, dw = surface_index(c).nearest(q, cap=capv)
        others = [e for j, e in enumerate(cavities) if j != i]
        ok = np.isfinite(dw)
        if ok.any():
            ok[ok] = inside.contains(near[ok])
        if ok.any() and others:
            ok[ok] = ~inside_any(near[ok], others)
        miss = np.isfinite(dw) & ~ok
        if miss.any():
            def keep(x, others=others):
                m = inside.contains(x)
                if m.any() and others:
                    m[m] = ~inside_any(x[m], others)
                return m
            rejected.append((surface_index(c), keep, np.flatnonzero(miss), dw[miss]))
        d = np.where(ok & (dw < d), dw, d)
    for idx, keep, ks, raw in rejected:
        for k, r in zip(ks, raw):
            if r >= d[k]:
                continue                                 # nothing on this surface can beat what is found
            reach = float(d[k]) if np.isfinite(d[k]) else (float(cap) if cap is not None else float(r) + PLACE.no_cap_reach)
            d[k] = min(d[k], _clipped_nearest(q[k], idx, keep, reach))
    return d


def _clipped_nearest(p: np.ndarray, index, keep, reach: float) -> float:
    """Distance from ``p`` to the nearest point of a surface (its ``SurfaceDistance`` index) that ``keep``
    accepts, searched within ``reach``: each face within reach offers its own nearest point and a grid of
    spacing reach / CLIP_STEPS over the disc of its plane within reach (so a face a cavity clips still offers
    the part it keeps, up to its rim). inf when nothing kept lies within reach. Faces are taken CLIP_FACES at a
    time, each chunk searching only below the nearest distance accepted so far (bounded memory, same answer)."""
    from ..mesh.distance import closest_on_triangles
    if index.tree is None or not np.isfinite(reach) or reach <= 0:
        return np.inf
    faces = np.unique(index.faces[np.asarray(index.tree.query_ball_point(p, reach + index.c + 1e-9), int)])
    h = reach / PLACE.clip_steps
    g = np.arange(-PLACE.clip_steps, PLACE.clip_steps + 1) * h
    gu, gv = [x.ravel() for x in np.meshgrid(g, g)]
    disc = gu ** 2 + gv ** 2 <= reach ** 2
    gu, gv = gu[disc], gv[disc]
    best = np.inf
    for s0 in range(0, len(faces), CLIP_FACES):
        t = index.tri[faces[s0:s0 + CLIP_FACES]]
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        cands = [closest_on_triangles(np.repeat(p[None], len(t), 0), a, b, c)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n, axis=1)
        for f in np.flatnonzero(nn > 1e-12):
            nz = n[f] / nn[f]
            dz = float((p - a[f]) @ nz)
            if abs(dz) > reach:
                continue
            u = b[f] - a[f]
            u = u / np.linalg.norm(u)
            v = np.cross(nz, u)
            x = (p - dz * nz) + gu[:, None] * u + gv[:, None] * v
            # inside the triangle: barycentric coordinates all non-negative
            e0, e1, w = c[f] - a[f], b[f] - a[f], x - a[f]
            d00, d01, d11 = e0 @ e0, e0 @ e1, e1 @ e1
            w0, w1 = w @ e0, w @ e1
            den = d00 * d11 - d01 * d01
            s1 = (d11 * w0 - d01 * w1) / den
            s2 = (d00 * w1 - d01 * w0) / den
            on = (s1 >= -1e-9) & (s2 >= -1e-9) & (s1 + s2 <= 1 + 1e-9)
            if on.any():
                cands.append(x[on])
        x = np.vstack(cands)
        dd = np.linalg.norm(x - p, axis=1)
        near = (dd <= reach + 1e-9) & (dd < best)
        x, dd = x[near], dd[near]
        order = np.argsort(dd)
        for s in range(0, len(order), 256):              # nearest first: usually the first batch decides
            chunk = order[s:s + 256]
            kept = keep(x[chunk])
            if kept.any():
                best = float(dd[chunk][kept][0])
                break
    return best


def touches_material(q: np.ndarray, solid: Mesh, cavities: list, tol: float) -> bool:
    """Whether any of points ``q`` lies within ``tol`` of the material boundary of ``solid`` minus ``cavities``
    (``material_distance``, searched only near the solid)."""
    lo, hi = solid.bounds
    q = q[np.all((q >= lo - tol) & (q <= hi + tol), axis=1)]
    if not len(q):
        return False
    return bool((material_distance(q, solid, cavities or [], cap=tol) <= tol).any())
