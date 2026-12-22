"""Minimal numpy triangle-mesh model. No third-party mesh library is required.

Conventions: millimetres, right-handed, +Z up from the build plate, counter-clockwise
winding when viewed from outside (outward normals). Transforms are 4x4 column-vector matrices.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass

import numpy as np

try:  # scipy is only used for component labelling; a pure-numpy fallback exists.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components as _cc
except ImportError:  # pragma: no cover
    _cc = None

EPS = float(np.finfo(float).eps)
DEGENERATE_AREA = 1e-12


class DisjointSets:
    """Union-find over hashable items. ``union(a, b)`` puts ``a``'s set under ``b``'s root, so every set's root is
    the one plain ``parent[find(a)] = find(b)`` gives, with or without the path halving ``find`` does."""

    def __init__(self, items=()):
        self.parent = {x: x for x in items}

    def find(self, x):
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(self, a, b) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb

    def groups(self, items) -> dict:
        """Root -> members, both in the order of ``items``."""
        out: dict = {}
        for x in items:
            out.setdefault(self.find(x), []).append(x)
        return out


def _components(n: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Label connected components of an undirected graph with ``n`` nodes."""
    if n == 0:
        return np.empty(0, dtype=np.int64)
    if _cc is not None:
        graph = coo_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(n, n))
        return _cc(graph, directed=False)[1]
    sets = DisjointSets(range(n))  # pragma: no cover
    for i, j in zip(a.tolist(), b.tolist()):  # pragma: no cover
        sets.union(i, j)
    return np.array([sets.find(i) for i in range(n)])  # pragma: no cover


def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cross product of two (n, 3) arrays: ``np.cross`` written out (the same multiplies and subtracts in
    the same order, so bit-identical for float64) without its axis juggling and broadcasting temporaries."""
    a0, a1, a2 = a[:, 0], a[:, 1], a[:, 2]
    b0, b1, b2 = b[:, 0], b[:, 1], b[:, 2]
    out = np.empty(np.broadcast_shapes(a.shape, b.shape), dtype=np.result_type(a, b))
    np.multiply(a1, b2, out=out[:, 0])
    out[:, 0] -= a2 * b1
    np.multiply(a2, b0, out=out[:, 1])
    out[:, 1] -= a0 * b2
    np.multiply(a0, b1, out=out[:, 2])
    out[:, 2] -= a1 * b0
    return out


FACE_BLOCK = 1 << 17     # faces whose corners the per-face properties hold at once (about 10 MB)


_OWNED: dict = {}   # id -> weakref of the read-only arrays a Mesh allocated itself: no writable view of one exists


def _own(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    _OWNED[id(a)] = weakref.ref(a, lambda _, i=id(a): _OWNED.pop(i, None))
    return a


def _is_owned(a: np.ndarray) -> bool:
    ref = _OWNED.get(id(a))
    return ref is not None and ref() is a


def _root(a):
    while isinstance(a.base, np.ndarray):
        a = a.base
    return a


def _adopt(fresh: np.ndarray) -> np.ndarray:
    """A newly computed array no one else has seen, frozen and taken as owned without a copy."""
    return _own(fresh)


def _owned(a: np.ndarray) -> np.ndarray:
    """``a`` as a read-only array no one else can write through: kept (a view, no copy) when it is, or views, an
    array a Mesh allocated and froze at once (pieces sharing a parent's vertices, slices of a mesh's own arrays);
    otherwise copied into such an array, since the caller may hold a writable view of what it passed in."""
    if not a.flags.writeable and _is_owned(_root(a)):
        return a
    return _own(np.array(a, order="C"))


def content_key(mesh) -> tuple:
    """Content fingerprint of a mesh's geometry: (vertex count, face count, blake2b of its arrays). Mirrored twins
    share counts, bounds and volume, never content. Kept on the mesh and reused while it holds the same vertex and
    face arrays (checked by identity). A Mesh owns read-only copies of its arrays (``_owned``), so neither an
    in-place edit (``mesh.vertices += offset``) nor a write through another view of the array that was passed in
    can change it behind its key; assign a new array to change a mesh."""
    seen = getattr(mesh, "_content_cache", None)
    if seen is not None and seen[0] is mesh.vertices and seen[1] is mesh.faces:
        return seen[2]
    import hashlib
    h = hashlib.blake2b(digest_size=16)
    h.update(np.ascontiguousarray(mesh.vertices, dtype=np.float64))     # hashed through the buffer, no copy
    h.update(np.ascontiguousarray(mesh.faces, dtype=np.int64))
    key = (len(mesh.vertices), len(mesh.faces), h.hexdigest())
    object.__setattr__(mesh, "_content_cache", (mesh.vertices, mesh.faces, key))
    return key


@dataclass
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray

    def __setattr__(self, name, value):
        """Vertices and faces are held as read-only owned arrays (``_owned``); replacing one drops the caches keyed
        on the old arrays, so they hold no superseded geometry (a transformed copy keeps no pre-transform buffer)."""
        if name == "vertices":
            value = _owned(np.asarray(value, dtype=np.float64).reshape(-1, 3))
            self.__dict__.pop("_content_cache", None)
            self.__dict__.pop("_bounds_cache", None)
        elif name == "faces":
            value = _owned(np.asarray(value, dtype=np.int64).reshape(-1, 3))
            for cache in ("_content_cache", "_bounds_cache", "_used_cache"):
                self.__dict__.pop(cache, None)
        object.__setattr__(self, name, value)

    # -- construction / transforms ------------------------------------------------------
    def copy(self) -> "Mesh":
        new = Mesh(self.vertices, self.faces)         # the arrays are read-only and owned: shared, not copied
        used = getattr(self, "_used_cache", None)
        if used is not None and used[0] is self.faces:
            object.__setattr__(new, "_used_cache", (new.faces, used[1]))
        seen = getattr(self, "_content_cache", None)
        if seen is not None and seen[0] is self.vertices and seen[1] is self.faces:
            object.__setattr__(new, "_content_cache", (new.vertices, new.faces, seen[2]))
        return new

    def _used_mask(self):
        """Boolean mask of referenced vertices (None = all referenced). O(n), cached per faces array (held, and
        compared by identity, so a recycled id can never serve another array's mask)."""
        cached = getattr(self, "_used_cache", None)
        if cached is not None and cached[0] is self.faces:
            return cached[1]
        mask = np.zeros(len(self.vertices), dtype=bool)
        mask[self.faces.reshape(-1)] = True
        value = None if mask.all() else mask
        object.__setattr__(self, "_used_cache", (self.faces, value))
        return value

    def apply_transform(self, matrix) -> "Mesh":
        m = np.asarray(matrix, dtype=np.float64)
        self.vertices = _adopt(self.vertices @ m[:3, :3].T + m[:3, 3])
        if np.linalg.det(m[:3, :3]) < 0:  # mirroring flips winding; keep normals outward
            self.faces = _adopt(self.faces[:, ::-1].copy())
        return self

    def apply_translation(self, offset) -> "Mesh":
        self.vertices = _adopt(self.vertices + np.asarray(offset, dtype=np.float64))
        return self

    @staticmethod
    def concatenate(meshes) -> "Mesh":
        meshes = [m for m in meshes if len(m.faces)]
        if not meshes:
            return Mesh(np.empty((0, 3)), np.empty((0, 3), dtype=np.int64))
        if len(meshes) == 1:                          # the same arrays: read-only, so shared rather than copied
            return meshes[0].copy()
        offsets = np.cumsum([0] + [len(m.vertices) for m in meshes[:-1]])
        return Mesh(
            _adopt(np.vstack([m.vertices for m in meshes])),
            _adopt(np.vstack([m.faces + o for m, o in zip(meshes, offsets)])),
        )

    # -- per-face geometry ---------------------------------------------------------------
    # computed a block of faces at a time (each face's value from its own corners alone, so the same as from the
    # whole mesh's triangles at once): a dense mesh's corners, 72 bytes a face, and their temporaries are never
    # all held, only the result
    def _face_blocks(self):
        for s in range(0, len(self.faces), FACE_BLOCK):
            yield s, self.vertices[self.faces[s:s + FACE_BLOCK]]

    @property
    def triangles(self) -> np.ndarray:
        return self.vertices[self.faces]

    @property
    def _cross(self) -> np.ndarray:
        out = np.empty((len(self.faces), 3))
        for s, t in self._face_blocks():
            out[s:s + len(t)] = cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        return out

    @property
    def area_faces(self) -> np.ndarray:
        out = np.empty(len(self.faces))
        for s, t in self._face_blocks():
            out[s:s + len(t)] = np.linalg.norm(cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) * 0.5
        return out

    @property
    def face_normals(self) -> np.ndarray:
        out = np.empty((len(self.faces), 3))
        for s, t in self._face_blocks():
            c = cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            n = np.linalg.norm(c, axis=1, keepdims=True)
            out[s:s + len(t)] = np.divide(c, n, out=np.zeros_like(c), where=n > 0)
        return out

    @property
    def triangles_center(self) -> np.ndarray:
        out = np.empty((len(self.faces), 3))
        for s, t in self._face_blocks():
            out[s:s + len(t)] = t.mean(axis=1)
        return out

    # -- aggregate geometry --------------------------------------------------------------
    @property
    def bounds(self) -> np.ndarray:
        """Bounds of referenced vertices, cached per (vertices, faces) array identity (the arrays are held and
        compared with ``is``). Every mutation in this class assigns new arrays, so the cache cannot go stale
        through the public API."""
        cached = getattr(self, "_bounds_cache", None)
        if cached is not None and cached[0] is self.vertices and cached[1] is self.faces:
            return cached[2].copy()
        if not len(self.faces):
            value = np.zeros((2, 3))
        else:
            mask = self._used_mask()
            used = self.vertices if mask is None else self.vertices[mask]
            value = np.vstack([used.min(axis=0), used.max(axis=0)])
        object.__setattr__(self, "_bounds_cache", (self.vertices, self.faces, value))
        return value.copy()

    @property
    def extents(self) -> np.ndarray:
        return self.bounds[1] - self.bounds[0]

    @property
    def area(self) -> float:
        return float(self.area_faces.sum())

    @property
    def volume(self) -> float:
        """Signed volume (positive for outward-wound closed meshes)."""
        if not len(self.faces):
            return 0.0
        rows = np.empty(len(self.faces))
        for s, t in self._face_blocks():
            rows[s:s + len(t)] = np.einsum("ij,ij->i", t[:, 0], cross(t[:, 1], t[:, 2]))
        return float(rows.sum() / 6.0)

    @property
    def centroid(self) -> np.ndarray:
        a = self.area_faces
        if not len(a) or a.sum() <= 0:
            return np.zeros(3)
        return (self.triangles_center * a[:, None]).sum(axis=0) / a.sum()

    # -- cleaning (analysis copy only; never used to repair a deliverable) ---------------
    def merged(self, digits: int = 8) -> "Mesh":
        """Merge coincident vertices (absolute tolerance 10**-digits). Faces are untouched."""
        if not len(self.vertices):
            return self.copy()
        key = np.round(self.vertices * (10.0 ** digits)).astype(np.int64)
        _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
        inverse = np.asarray(inverse).reshape(-1)
        return Mesh(self.vertices[first], inverse[self.faces])

    def degenerate_mask(self) -> np.ndarray:
        f = self.faces
        repeated = (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2])
        return repeated | (self.area_faces <= DEGENERATE_AREA)

    def duplicate_mask(self) -> np.ndarray:
        """True for every face that repeats an earlier face's vertex set."""
        if not len(self.faces):
            return np.zeros(0, dtype=bool)
        key = np.sort(self.faces, axis=1)
        _, first = np.unique(key, axis=0, return_index=True)
        mask = np.ones(len(self.faces), dtype=bool)
        mask[first] = False
        return mask

    def processed(self, digits: int = 8) -> "Mesh":
        """Merge vertices, drop degenerate/duplicate faces and unreferenced vertices."""
        m = self.merged(digits)
        keep = ~(m.degenerate_mask() | m.duplicate_mask())
        faces = m.faces[keep]
        used = np.unique(faces)
        remap = np.full(len(m.vertices), -1, dtype=np.int64)
        remap[used] = np.arange(len(used))
        return Mesh(m.vertices[used], remap[faces])

    # -- topology ------------------------------------------------------------------------
    def topology(self) -> dict:
        """Edge-based topology of *this* mesh (call on a processed mesh)."""
        f = self.faces
        if not len(f):
            return dict(edge_count=0, boundary_edge_count=0, nonmanifold_edge_count=0,
                        is_watertight=False, is_winding_consistent=False, broken_face_count=0,
                        euler_number=0, body_count=0, vertex_connected_body_count=0)
        directed = f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        ordered = np.sort(directed, axis=1)
        unique_edges, inverse, counts = np.unique(
            ordered, axis=0, return_inverse=True, return_counts=True
        )
        inverse = np.asarray(inverse).reshape(-1)
        watertight = bool((counts == 2).all())
        winding = False
        if watertight:
            sign = np.where(directed[:, 0] < directed[:, 1], 1.0, -1.0)
            winding = bool(np.allclose(np.bincount(inverse, weights=sign), 0.0))
        face_of_edge = np.repeat(np.arange(len(f)), 3)
        broken = (counts[inverse] != 2).reshape(-1, 3).any(axis=1)
        order = np.argsort(inverse, kind="stable")
        inv_sorted, face_sorted = inverse[order], face_of_edge[order]
        same = inv_sorted[:-1] == inv_sorted[1:]
        face_labels = _components(len(f), face_sorted[:-1][same], face_sorted[1:][same])
        referenced = np.unique(f)
        remap = np.full(referenced.max() + 1, -1, dtype=np.int64)
        remap[referenced] = np.arange(len(referenced))
        vertex_labels = _components(
            len(referenced), remap[unique_edges[:, 0]], remap[unique_edges[:, 1]]
        )
        return dict(
            edge_count=int(len(unique_edges)),
            boundary_edge_count=int((counts == 1).sum()),
            nonmanifold_edge_count=int((counts > 2).sum()),
            is_watertight=watertight,
            is_winding_consistent=winding,
            broken_face_count=int(broken.sum()),
            euler_number=int(len(referenced) - len(unique_edges) + len(f)),
            body_count=int(len(np.unique(face_labels))),
            vertex_connected_body_count=int(len(np.unique(vertex_labels))),
        )
