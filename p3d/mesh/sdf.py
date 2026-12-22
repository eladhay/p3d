"""Voxel signed-distance field for fast rigid-fit queries (negative inside, positive outside, ~0 on the surface).

Built without per-point ray tests: the surface is sampled densely into voxels, the outside is the empty region
connected to the grid border (6-connected flood fill), everything else is inside, and a Euclidean distance
transform gives the magnitude. Voxels the surface passes through get the mean signed distance from their centre to
the planes of the faces crossing them (outward normals; accumulated in linear time), so walls and clearance gaps thinner than two voxels
keep their inside/outside sign instead of collapsing to "on the surface". Cost is linear in surface area plus grid size, so a whole figure builds in
seconds. Accuracy is about one voxel; the voxel size is chosen from a voxel budget unless given.

A mesh with holes lets the flood fill leak inside; ``closed`` is then False and the field only measures
unsigned distance - callers must not treat such a field as a penetration test.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .model import Mesh, cross

DEFAULT_MAX_VOXELS = 6_000_000


def choose_voxel(extents: np.ndarray, pad: float, max_voxels: float, minimum: float = 0.2) -> float:
    dims = np.asarray(extents, float) + 2 * pad
    return max(minimum, float(np.cbrt(np.prod(dims) / max_voxels)))


def _row_template(k: int, m: int) -> np.ndarray:
    """Barycentric weights (for A, B, C) of the samples on a triangle whose longest edge AB needs ``k`` intervals
    and whose height towards C needs ``m`` rows: each row parallel to AB is sampled at <= one interval spacing."""
    rows = []
    for r in range(m + 1):
        w = r / m
        n = max(1, int(np.ceil(k * (1 - w))))
        t = np.linspace(0, 1, n + 1)
        rows.append(np.stack([(1 - w) * (1 - t), (1 - w) * t, np.full_like(t, w)], axis=1))
    return np.vstack(rows)


SURFACE_BLOCK = 1 << 18      # faces sampled at once (``surface_blocks``): their corners and samples, ~100 MB at most


def _face_rows(mesh: Mesh, faces: np.ndarray) -> tuple:
    """(corners of ``faces`` rotated so that the longest edge runs A->B, that edge's length, the height towards C)."""
    tri = mesh.vertices[mesh.faces[faces]]
    edges = np.stack([np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1), np.linalg.norm(tri[:, 2] - tri[:, 1], axis=1),
                      np.linalg.norm(tri[:, 0] - tri[:, 2], axis=1)], axis=1)
    longest = edges.argmax(1)                                  # edge (i, i+1) is the longest
    order = (longest[:, None] + np.arange(3)[None, :]) % 3     # rotate so it becomes A->B
    tri = np.take_along_axis(tri, order[:, :, None], axis=1)
    L = edges.max(1)
    area2 = np.linalg.norm(cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    return tri, L, area2 / np.maximum(L, 1e-12)


def surface_blocks(mesh: Mesh, spacing: float):
    """``surface_points(mesh, spacing, with_faces=True)`` in consecutive blocks of at most SURFACE_BLOCK faces
    (points, their face index), in the same order: the samples of a dense mesh (four or more a face) and the
    corners of its triangles are never all held at once. Each face's samples are computed from its own corners
    alone, so a block's are those of the whole call."""
    n = len(mesh.faces)
    k, m = np.ones(n, np.int64), np.ones(n, np.int64)
    for s in range(0, n, SURFACE_BLOCK):
        _, L, h = _face_rows(mesh, np.arange(s, min(n, s + SURFACE_BLOCK)))
        k[s:s + len(L)] = np.maximum(1, np.ceil(L / spacing))
        m[s:s + len(L)] = np.maximum(1, np.ceil(h / spacing))
    key = k * (int(m.max()) + 1) + m if n else k
    for g in np.unique(key):
        sel = np.flatnonzero(key == g)
        wts = _row_template(int(k[sel[0]]), int(m[sel[0]]))
        step = max(1, SURFACE_BLOCK // len(wts))
        for s in range(0, len(sel), step):
            part = sel[s:s + step]
            pts = np.einsum("pk,fkd->fpd", wts, _face_rows(mesh, part)[0])
            yield pts.reshape(-1, 3), np.repeat(part.astype(np.int32), len(wts))


def surface_points(mesh: Mesh, spacing: float, with_normals: bool = False, with_faces: bool = False):
    """Points covering every triangle with at most ``spacing`` between neighbours (vertices included).

    Rows parallel to each triangle's longest edge, ``spacing`` apart, each sampled at ``spacing``: the count
    follows the triangle's area, so long thin triangles (common in CAD exports) cost a few points per unit
    length rather than a full square grid. With ``with_normals`` also returns each point's face normal, with
    ``with_faces`` its face index (int32; the compact form). Faces with the same row counts are sampled
    together (``surface_blocks``)."""
    out, faces_out = [], []
    for pts, faces in surface_blocks(mesh, spacing):
        out.append(pts)
        faces_out.append(faces)
    pts = np.vstack(out) if out else np.zeros((0, 3))
    if not (with_normals or with_faces):
        return pts
    faces = np.concatenate(faces_out) if faces_out else np.zeros(0, np.int32)
    if with_normals:
        return pts, mesh.face_normals[faces]
    return pts, faces


def _watertight(mesh: Mesh) -> bool:
    m = mesh.merged()
    if not len(m.faces):
        return False
    e = np.sort(np.vstack([m.faces[:, [0, 1]], m.faces[:, [1, 2]], m.faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    return bool(np.all(counts == 2))


def edt_squared(mask: np.ndarray) -> np.ndarray:
    """Squared Euclidean distance, in voxels, from each True voxel of ``mask`` to the nearest False one (int32,
    int64 for a grid whose squared diagonal int32 cannot hold; exact): ``scipy.ndimage.distance_transform_edt`` without its float64 temporaries, which cost about 60 bytes
    a voxel at the peak; this costs 16 (the feature transform plus the result)."""
    ft = ndimage.distance_transform_edt(mask, return_distances=False, return_indices=True)
    # int32 holds every squared distance of a grid whose squared diagonal fits it; a longer one (a line of 50,000
    # voxels) is summed in int64 instead. The diagonal counts n voxels a side, not n - 1: with no background in
    # the mask, scipy's nearest background is a virtual voxel just outside the array
    wide = sum(n ** 2 for n in mask.shape) > np.iinfo(np.int32).max
    d2 = np.zeros(mask.shape, np.int64 if wide else np.int32)
    for i in range(mask.ndim):
        t = ft[i].astype(np.int64) if wide else ft[i]
        t -= np.arange(mask.shape[i], dtype=t.dtype).reshape([-1 if k == i else 1 for k in range(mask.ndim)])
        t *= t
        d2 += t
    return d2


def edt(mask: np.ndarray) -> np.ndarray:
    """``scipy.ndimage.distance_transform_edt(mask)`` (float64, the same values) at a quarter of its peak memory."""
    d = edt_squared(mask).astype(np.float64)
    return np.sqrt(d, out=d)


class SDF:
    def __init__(self, mesh: Mesh, voxel: float | None = None, pad: float = 10.0,
                 max_voxels: float = DEFAULT_MAX_VOXELS):
        lo, hi = mesh.bounds
        self.voxel = float(voxel or choose_voxel(hi - lo, pad, max_voxels))
        self.lo = lo - pad
        shape = np.ceil((hi - lo + 2 * pad) / self.voxel).astype(int) + 1
        self.shape = tuple(int(s) for s in shape)
        # each face's normal (outward) and plane offset n.p (the same for every point on the face), a block of
        # faces at a time: the whole mesh's corners are never held at once
        n_faces = len(mesh.faces)
        fn, offset = np.empty((n_faces, 3)), np.empty(n_faces)
        flip = float(mesh.volume) < 0                    # inverted winding: normals point inwards
        for s in range(0, n_faces, SURFACE_BLOCK):
            block = Mesh(mesh.vertices, mesh.faces[s:s + SURFACE_BLOCK])
            n = -block.face_normals if flip else block.face_normals
            fn[s:s + len(n)] = n
            offset[s:s + len(n)] = (n * block.triangles[:, 0]).sum(1)
        # the voxel of each surface sample, a block of samples at a time (they are four or more a face); the voxels
        # that hold surface are marked on the grid, sorted as they are numbered, and each sample's slot among them
        # found by a search: no sort of every sample (a dense mesh has tens of millions)
        size = int(np.prod(self.shape))
        surface = np.zeros(size, dtype=bool)
        flats, faces = [], []
        for pts, face in surface_blocks(mesh, self.voxel * 0.5):
            idx = np.clip(np.floor((pts - self.lo) / self.voxel).astype(np.int64), 0, np.array(self.shape) - 1)
            flats.append(np.ravel_multi_index(idx.T, self.shape))
            surface[flats[-1]] = True
            faces.append(face)
        surf_flat = np.flatnonzero(surface)
        slot = np.empty(sum(len(f) for f in flats), np.intp)
        at = 0
        for i in range(len(flats)):
            slot[at:at + len(flats[i])] = np.searchsorted(surf_flat, flats[i])
            at += len(flats[i])
            flats[i] = None                             # each block's voxels dropped once its slots are found
        face = np.concatenate(faces) if faces else np.zeros(0, np.int32)
        del faces
        # per surface voxel: the mean signed distance from its centre to the planes of the faces crossing it
        # (sums of n and of n.p per voxel; no per-point normals), accumulated over the surface voxels only: sums
        # sized to the whole grid would cost 40 bytes a voxel for the few that hold surface
        count = np.bincount(slot, minlength=len(surf_flat))
        s_pn = np.bincount(slot, weights=offset[face], minlength=len(surf_flat))
        s_n = np.stack([np.bincount(slot, weights=fn[face, i], minlength=len(surf_flat)) for i in range(3)], axis=1)
        del face, slot
        centres = self.lo + (np.stack(np.unravel_index(surf_flat, self.shape), axis=1) + 0.5) * self.voxel
        band = ((centres * s_n).sum(1) - s_pn) / count
        del s_pn, s_n, count, centres
        surface = surface.reshape(self.shape)
        labels, _ = ndimage.label(~surface)                  # 6-connected empty regions
        border = np.unique(np.concatenate([labels[0].ravel(), labels[-1].ravel(), labels[:, 0].ravel(),
                                           labels[:, -1].ravel(), labels[:, :, 0].ravel(), labels[:, :, -1].ravel()]))
        outside = np.isin(labels, border[border > 0])
        inside = ~outside & ~surface
        # closed: the flood fill found an inside, or the mesh has no boundary edges (a watertight wall thinner
        # than two voxels has no interior voxels yet is closed; only a leaking mesh stays unsigned)
        self.closed = bool(inside.any()) or _watertight(mesh)
        del labels, outside
        d2 = edt_squared(~surface)
        if sum(n ** 2 for n in self.shape) < 2 ** 24:         # every squared distance exact in float32: sqrt in
            dist = d2.astype(np.float32)                       # float32 equals float64's, rounded
            np.sqrt(dist, out=dist)
        else:
            dist = np.sqrt(d2.astype(np.float64)).astype(np.float32)
        del d2
        dist *= np.float32(self.voxel)
        np.negative(dist, out=dist, where=inside)
        self.field = dist
        band = np.clip(band, -self.voxel, self.voxel)
        if not self.closed:
            band = np.abs(band)                           # a leaking mesh has no inside: distances stay unsigned
        self.field.ravel()[surf_flat] = band
        self.inside_fraction = float((self.field < 0).mean())
        self.hi = self.lo + (np.array(self.shape) - 1) * self.voxel

    def __call__(self, points: np.ndarray) -> np.ndarray:
        """Signed distance at each point; outside the grid it is at least the distance to the grid box."""
        p = np.asarray(points, float).reshape(-1, 3)
        idx = ((p - self.lo) / self.voxel).T
        vals = ndimage.map_coordinates(self.field, idx, order=1, mode="nearest")
        if idx.size and idx.min() >= 0 and (idx.max(1) <= np.array(self.shape) - 1).all():
            return vals                                   # all inside the grid (the common case)
        beyond = np.linalg.norm(np.maximum(0, np.maximum(self.lo - p, p - self.hi)), axis=1)
        return np.where(beyond > 0, np.maximum(vals, 0) + beyond, vals)

    def reads(self, points: np.ndarray, rows: int) -> list:
        """``self(block)`` for each block of ``rows`` points in turn, read in one pass: the same values, of the same
        type (a block reaching outside the grid comes back in float64, as a call of its own returns it)."""
        p = np.asarray(points, float).reshape(-1, 3)
        if not len(p):
            return []
        idx = ((p - self.lo) / self.voxel).T
        vals = ndimage.map_coordinates(self.field, idx, order=1, mode="nearest")
        blocks = idx.reshape(3, -1, rows)
        inside = (blocks.min(axis=(0, 2)) >= 0) & (blocks.max(2) <= np.array(self.shape)[:, None] - 1).all(0)
        out = list(vals.reshape(-1, rows))
        if not inside.all():
            far = np.repeat(~inside, rows)
            q, v = p[far], vals[far]
            beyond = np.linalg.norm(np.maximum(0, np.maximum(self.lo - q, q - self.hi)), axis=1)
            far_vals = np.where(beyond > 0, np.maximum(v, 0) + beyond, v).reshape(-1, rows)
            for b, row in zip(np.flatnonzero(~inside), far_vals):
                out[b] = row
        return out

    def info(self) -> dict:
        return {"voxel_mm": round(self.voxel, 4), "shape": list(self.shape), "closed": self.closed,
                "inside_fraction": round(self.inside_fraction, 4)}
