"""Clear recesses: pockets a loose part is meant to be seated in (sockets for eyes, hat pegs, inserts).

A recess is empty space enclosed by ONE connected piece's own surface: the piece's voxelized solid is closed
morphologically (ball of radius ``r``) and the added voxels are its pockets. A recess is *clear* when no other
piece occupies it (a joint socket holding the next link's ball is not free) - and spaces between two different
pieces are never pockets of either. Pockets are split into connected regions; a region counts only when it is clear
as a whole (other pieces occupy at most MAX_OCCUPIED of it), its volume is at least ``min_volume`` (sized
by the caller from the incoming part's insertion feature, not its whole volume), and it is *accessible*: its
mouth swept outwards along the insertion axis for ``path_length`` stays clear of material, so a part can be
pushed straight in. The insertion axis is the direction of direct clearance: the one along which the pocket's
content can be withdrawn without passing through its own walls (see ``escape_axis``) (a cup facing its neighbouring link fails this; a socket opening into free air passes). These are candidate seats, not conclusions: placement still has to fit them
without collisions.
"""

from __future__ import annotations

import copy
import threading
import weakref
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..mesh.model import Mesh, content_key
from ..mesh.sdf import SDF, edt_squared
from .params import group

POCKET = group("pockets")


@dataclass
class Recess:
    owner: int                      # index of the connected piece that encloses it
    points: np.ndarray              # voxel centres of the pocket (assembly frame)
    voxel: float
    axis: np.ndarray = None         # insertion direction: straight out of the pocket with direct clearance
    mouth: np.ndarray = None        # voxel centres of the pocket's opening
    rim: np.ndarray = None          # opening voxels that touch the piece: where the walls end
    axis_basis: str = ""            # what fixed the axis: pocket floor / pocket walls / direct clearance

    @property
    def volume(self) -> float:
        return len(self.points) * self.voxel ** 3

    @property
    def bounds(self) -> np.ndarray:
        return np.array([self.points.min(0), self.points.max(0)])

    @property
    def centroid(self) -> np.ndarray:
        return self.points.mean(0)

    @property
    def floor(self) -> float:
        """Axial coordinate (along ``axis``) of the pocket bottom."""
        return float((self.points @ self.axis).min()) - self.voxel / 2

    @property
    def top(self) -> float:
        """Axial coordinate of the pocket's opening: the mean level of its rim, where the walls end (on a slanted
        or curved surface the rim is not level; its mean is the opening a part's shoulder meets)."""
        edge = self.rim if self.rim is not None and len(self.rim) else self.mouth
        return float(np.median(edge @ self.axis))

    @property
    def opening_centre(self) -> np.ndarray:
        """Where the pocket's centre line crosses its opening. The line runs through the centroid of the walled
        part of the pocket (below the rim), not the mouth band, which is lopsided on a slanted surface."""
        h = self.points @ self.axis
        walled = self.points[h <= self.top] if (h <= self.top).any() else self.points
        c = walled.mean(0)
        return c + self.axis * (self.top - float(c @ self.axis))

    def floor_centre(self, band: float | None = None) -> np.ndarray:
        """Centroid of the pocket's deepest region (within ``band`` of the floor; default a fifth of the depth).
        In a stepped pocket (a counterbore over a narrow hole) this is the narrow hole's centre, the one a peg
        has to find; in a plain socket it is on the same line as the opening."""
        h = self.points @ self.axis
        band = max(2 * self.voxel, 0.2 * self.depth) if band is None else band
        return self.points[h <= self.floor + band].mean(0)

    @property
    def depth(self) -> float:
        """From the opening to the pocket bottom, along the insertion axis."""
        if self.axis is None:
            return 0.0
        return self.top - self.floor


def _sphere(n: int) -> np.ndarray:
    """Near-uniform directions (Fibonacci sphere)."""
    k = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * k / n)
    theta = np.pi * (1 + 5 ** 0.5) * k
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)


ESCAPE_STEPS = 4         # steps walked out together before rays already blocked are dropped


def escape_axis(field: SDF, pts: np.ndarray, hint: np.ndarray, length: float, seed: int = 0) -> tuple:
    """The insertion axis as the direction of direct clearance: the one along which everything in the pocket
    can be withdrawn in a straight line without passing through the pocket's own walls. For a snug hole only a
    narrow cone of directions qualifies and its centre is the hole's axis (a lopsided mouth on a slanted surface
    does not bias it). Coarse search over the sphere, then a fine one around the best; returns (axis, blocked
    fraction along it). ``hint`` breaks ties towards the opening."""
    rng = np.random.default_rng(seed)
    sub = pts[rng.choice(len(pts), size=min(len(pts), 250), replace=False)]
    vox = field.voxel
    hit_at = -0.5 * vox                                   # well inside a wall, not grazing it

    def blocked(dirs, step):
        from .rigid import pmap
        steps = np.arange(step, length + 1e-9, step)

        def chunk(ds):
            # walk out a few steps at a time; a (direction, point) ray already blocked is not walked further
            hit = np.zeros((len(ds), len(sub)), bool)
            for k in range(0, len(steps), ESCAPE_STEPS):
                d_i, p_i = np.nonzero(~hit)
                if not len(d_i):
                    break
                st = steps[k:k + ESCAPE_STEPS]
                q = sub[p_i][:, None] + ds[d_i][:, None] * st[None, :, None]        # (rays, s, 3)
                inside = (field(q.reshape(-1, 3)) < hit_at).reshape(len(d_i), len(st))
                hit[d_i, p_i] = inside.any(1)
            return hit.mean(1)
        return np.concatenate(pmap(chunk, [dirs[i:i + 50] for i in range(0, len(dirs), 50)]))

    dirs = _sphere(400)
    b = blocked(dirs, 2 * vox)
    best = dirs[int(np.argmin(b - 1e-3 * (dirs @ hint)))]
    # fine: within ~15 degrees of the coarse best
    fine = _sphere(4000)
    fine = fine[fine @ best > np.cos(np.deg2rad(15))]
    bf = blocked(fine, vox)
    ok = fine[bf <= bf.min() + 0.005]
    axis = ok.mean(0)
    axis /= np.linalg.norm(axis)
    return axis, float(bf.min())


def lining_geometry(piece: Mesh) -> tuple:
    """What ``lining_axis`` reads of a lining mesh whatever the pocket: its triangles' centres and whether it is
    wound inward. A piece with many pockets computes it once. (Not the triangles themselves: a pocket's lining is
    a few of them, read from the mesh; a dense mesh's corners are 72 bytes a face.)"""
    return piece.triangles_center, float(piece.volume) < 0


def lining_axis(piece: Mesh, pts: np.ndarray, rough: np.ndarray, voxel: float, cone_deg: float = 20.0,
                geometry: Optional[tuple] = None) -> tuple:
    """Snap a rough insertion axis to the pocket's own lining (the piece's faces bordering the pocket): a flat
    floor facing out of the pocket gives the axis exactly (its outward normal); failing that, side walls give it
    as the one direction all their normals are perpendicular to (a cylinder's or prism's axis). Only answers
    within ``cone_deg`` of the rough axis are taken; otherwise the rough axis stands. Returns (axis, basis).
    ``geometry``: ``lining_geometry(piece)``, when the caller already has it."""
    from scipy.spatial import cKDTree
    centres, inward = geometry if geometry is not None else lining_geometry(piece)
    r = 1.5 * voxel
    # only face centres within the pocket's box (grown by the reach) can be within reach of its points
    lo, hi = pts.min(0) - r, pts.max(0) + r
    near = np.flatnonzero(np.all((centres >= lo) & (centres <= hi), axis=1))
    d = cKDTree(pts).query(centres[near], distance_upper_bound=r)[0]
    lin = near[np.isfinite(d)]
    if not len(lin):
        return rough, "direct clearance"
    t = piece.vertices[piece.faces[lin]]
    c = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    norm = np.linalg.norm(c, axis=1, keepdims=True)
    n, a = np.divide(c, norm, out=np.zeros_like(c), where=norm > 0), norm[:, 0] * 0.5
    if inward:
        n = -n
    total = float(a.sum())
    cos_cone = np.cos(np.deg2rad(cone_deg))
    key = np.round(n * 30).astype(int)                        # ~2 degree bins
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    area = np.bincount(inv, weights=a)
    mean_n = np.stack([np.bincount(inv, weights=n[:, i] * a) for i in range(3)], axis=1)
    mean_n /= np.maximum(np.linalg.norm(mean_n, axis=1, keepdims=True), 1e-12)
    floors = np.flatnonzero(mean_n @ rough > cos_cone)
    if len(floors):
        k = floors[np.argmax(area[floors])]
        if area[k] >= 0.1 * total:
            return mean_n[k], "pocket floor"
    walls = np.abs(n @ rough) < np.cos(np.deg2rad(70))
    if a[walls].sum() >= 0.3 * total:
        w, vec = np.linalg.eigh((n[walls] * a[walls, None]).T @ n[walls])
        axis = vec[:, 0] * np.sign(vec[:, 0] @ rough)
        if axis @ rough > cos_cone and w[0] < 0.25 * w[1]:
            return axis, "pocket walls"
    return rough, "direct clearance"


class BoundedCache:
    """A cache bounded in bytes (``telemetry.nbytes`` of each value), least recently used dropped first; the newest
    entry always stays. For values that are pure functions of their key, so a dropped one is computed again the
    same. Shared by worker threads."""

    def __init__(self, max_bytes: int):
        self.max_bytes = max_bytes
        self._data: OrderedDict = OrderedDict()
        self._sizes: dict = {}
        self._total = 0
        self._lock = threading.Lock()

    def get(self, key, default=None):
        with self._lock:
            if key not in self._data:
                return default
            self._data.move_to_end(key)
            return self._data[key]

    def __setitem__(self, key, value) -> None:
        from ..telemetry import nbytes
        size = nbytes(value)
        with self._lock:
            self._total += size - self._sizes.get(key, 0)
            self._data[key], self._sizes[key] = value, size
            self._data.move_to_end(key)
            while len(self._data) > 1 and self._total > self.max_bytes:
                oldest = next(iter(self._data))
                self._total -= self._sizes.pop(oldest)
                del self._data[oldest]

    def nbytes(self) -> int:
        return self._total

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self._sizes.clear()
            self._total = 0

    def __len__(self) -> int:
        return len(self._data)


SPLIT_BYTES = 256 << 20      # bound on the split pieces held
_SPLITS = BoundedCache(SPLIT_BYTES)


def split_components(mesh: Mesh, min_faces: int = 20) -> list[Mesh]:
    """Connected pieces of a mesh (by shared vertices after merging coincident ones). Cached per mesh content."""
    key = (_fingerprint(mesh), min_faces)
    out = _SPLITS.get(key)
    if out is None:
        out = _SPLITS[key] = _split(mesh, min_faces)
    return out


def _split(mesh: Mesh, min_faces: int) -> list[Mesh]:
    m = mesh.merged()
    n = len(m.vertices)
    f = m.faces
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    k, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
    face_lab = lab[f[:, 0]]
    out = []
    for c in range(k):
        faces = f[face_lab == c]
        if len(faces) >= min_faces:
            out.append(Mesh(m.vertices, faces).processed())
    return out


POCKET_BYTES = 256 << 20     # bound on the pocket regions held
FIELD_BYTES = 512 << 20      # bound on the padded piece fields held for them
# (piece fingerprint, cutters, radius, voxel) -> pocket regions of that piece (geometry only)
_POCKETS = BoundedCache(POCKET_BYTES)


def _fingerprint(piece: Mesh) -> tuple:
    """Content hash of the geometry (mirrored twins share counts, bounds and volume, never content); computed once
    per mesh while its arrays stay the same (``content_key``)."""
    return content_key(piece)


# (piece fingerprint, voxel) -> the piece's field, padded for the largest radius asked; held while a caller uses it
# (looping over radii), and serving later radii for as long as pocket regions found on it would hold it (``_NEWEST``).
# The padding moves the grid's corner, so pockets read on another padding can differ in the last bits: a field is
# always rebuilt with the padding its pockets were first read on (``_SPEC``; building is deterministic), and the
# fields and regions held (``_HELD``, ``_POCKETS``) are bounded and dropped between stages without changing any
# answer. Only fields with pockets are held; a pocketless piece's is dropped when its caller is done.
_FIELDS = weakref.WeakValueDictionary()
_NEWEST: dict = {}           # (piece fingerprint, voxel) -> (padding voxels, voxel, pockets found on it)
_HELD = BoundedCache(FIELD_BYTES)    # (piece fingerprint, voxel, padding voxels, exact voxel) -> such a field
_SPEC: dict = {}             # pocket key -> (field key, padding voxels, voxel) its regions were read on
_NONE: set = set()           # pocket keys of pieces with no pockets there
_STATE = threading.RLock()


def _padded(piece: Mesh, key: tuple, voxel: float, pad: int, hold: bool = True) -> SDF:
    """The piece's field at ``voxel`` with ``pad`` voxels of room (``pad + 2`` of padding): a held one (a fresh
    object sharing its grid), else built (and held when ``hold``)."""
    held = _HELD.get(key + (pad, voxel))
    if held is None:
        held = SDF(piece, voxel=voxel, pad=voxel * (pad + 2))
        held.pad_voxels = pad
        if not hold:
            return held
        _HELD[key + (pad, voxel)] = held
    return copy.copy(held)


def piece_field(piece: Mesh, voxel: float, radius: float) -> SDF:
    """The piece's field at ``voxel`` with room for closing by ``radius`` (``r + 2`` voxels of padding), one per
    piece and voxel for every radius: padding is a whole number of voxels, so a wider grid holds a narrower one's
    voxels exactly (asking for the largest radius first builds it once; keep the result while looping)."""
    r_vox = max(1, int(round(radius / voxel)))
    key = (_fingerprint(piece), round(voxel, 4))
    with _STATE:
        field = _FIELDS.get(key)
        newest = _NEWEST.get(key)
        if field is None and newest is not None and newest[2]:      # pockets were found on it: it serves on
            field = _padded(piece, key, newest[1], newest[0])
            _FIELDS[key] = field
        if field is None or field.pad_voxels < r_vox:
            field = _padded(piece, key, voxel, r_vox, hold=False)    # held once pockets are found on it
            _FIELDS[key] = field
            _NEWEST[key] = (r_vox, voxel, False)
        return field


def clear_caches() -> None:
    """Drop the pieces, pocket regions and fields held (between stages: a later stage poses its parts anew). What
    padding each piece's field had is kept, so pockets read again are the same."""
    _SPLITS.clear()
    _POCKETS.clear()
    _HELD.clear()


def _pocket_regions(piece: Mesh, radius: float, voxel: float, cutters: tuple = ()) -> list[dict]:
    """The pockets of one piece at one closing radius: pure geometry, so computed once per piece and scale and
    reused for every part being placed (occupancy by other parts is judged per call). Each region's insertion
    axis is computed lazily, only for regions that pass the per-call checks. ``cutters``: negative volumes
    overlapping the piece; their space is not material (a socket modelled as a cutter is a pocket too)."""
    key = (_fingerprint(piece), tuple(_fingerprint(c) for c in cutters), round(radius, 4), round(voxel, 4))
    regions = _POCKETS.get(key)
    if regions is not None:
        return regions
    if key in _NONE:
        return []
    r_vox = max(1, int(round(radius / voxel)))
    with _STATE:
        spec = _SPEC.get(key)
    if spec is not None:                            # read before (and dropped since): on the same field again
        field = _padded(piece, spec[0], spec[2], spec[1])
    else:
        field = piece_field(piece, voxel, radius)   # shared by every radius
    inside = field.field < 0
    solid_inside = inside.copy()                      # before cutters: where a pocket voxel is a cavity
    for c in cutters:
        lo = np.maximum(np.floor((c.bounds[0] - field.lo) / field.voxel).astype(int), 0)
        hi = np.minimum(np.ceil((c.bounds[1] - field.lo) / field.voxel).astype(int) + 1, np.array(field.shape))
        if np.any(hi <= lo):
            continue
        sub = np.stack(np.meshgrid(*[np.arange(lo[i], hi[i]) for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
        # the cutter's own flood-filled field classifies voxels robustly (ray parity misfires on axis-aligned
        # faces and would leave specks of "material" inside the cavity)
        # a voxel straddling the cutter's boundary (centre within half a voxel) is cut: at voxel resolution that
        # is the honest call, and it closes seams where two cutters meet face to face
        hit = SDF(c, voxel=field.voxel, pad=field.voxel * 2)(field.lo + (sub + 0.5) * field.voxel) < 0.5 * field.voxel
        inside[tuple(sub[hit].T)] = False
    wall_d2 = edt_squared(~inside)                    # squared voxels to the nearest material
    # closing by a ball via distance transforms (exact, linear time, no giant structuring element)
    dilated = wall_d2 <= r_vox * r_vox
    closed = edt_squared(dilated) > r_vox * r_vox
    del dilated
    pocket = closed & ~inside
    regions = []
    if pocket.any():
        open_edge = ndimage.binary_dilation(~closed) & pocket        # pocket voxels next to open space
        touching = ndimage.binary_dilation(inside)                    # ... and next to the piece
        labels, n = ndimage.label(pocket)
        objs = ndimage.find_objects(labels)
        for lab, sl in enumerate(objs, start=1):
            region = labels[sl] == lab
            sel = np.argwhere(region) + [s.start for s in sl]
            pts = field.lo + (sel + 0.5) * field.voxel
            mouth_idx = np.argwhere(region & open_edge[sl]) + [s.start for s in sl]
            rim_idx = np.argwhere(region & open_edge[sl] & touching[sl]) + [s.start for s in sl]
            own = field(pts)
            if cutters:
                # inside a cavity the piece's own walls are the material around it: distance to the nearest
                # voxel of solid-minus-cutters (cutter end caps outside the solid and faces shared by touching
                # or overlapping cutters are not material, so they never count as walls)
                cav = solid_inside[tuple(sel.T)]              # was material until a cutter removed it
                if cav.any():
                    wall = np.sqrt(wall_d2[tuple(sel[cav].T)].astype(np.float64))
                    own[cav] = np.maximum(wall - 0.5, 0.0) * field.voxel
            regions.append({"pts": pts, "own": own, "mouth": field.lo + (mouth_idx + 0.5) * field.voxel,
                            "rim": field.lo + (rim_idx + 0.5) * field.voxel, "voxel": field.voxel,
                            "axis": None})
    if not regions:
        _NONE.add(key)
        return regions
    fkey = (key[0], key[3])
    with _STATE:
        if spec is None:
            spec = _SPEC[key] = (fkey, field.pad_voxels, field.voxel)
            if _NEWEST[fkey][:2] == (field.pad_voxels, field.voxel):     # its regions keep it in service
                _NEWEST[fkey] = _NEWEST[fkey][:2] + (True,)
            if _HELD.get(fkey + spec[1:]) is None:
                _HELD[fkey + spec[1:]] = copy.copy(field)             # held: the grid, not the object handed out
    for reg in regions:
        reg["field"] = spec                         # the field its axis is read on (``_region_field``)
    _POCKETS[key] = regions
    return regions


def _region_field(piece: Mesh, reg: dict) -> SDF:
    fkey, pad, voxel = reg["field"]
    return _padded(piece, fkey, voxel, pad)


def clear_recesses(pieces: list[Mesh], occupied, radius: float, voxel: float, min_volume: float,
                   margin: float = 0.5, path_length: float = 5.0) -> list[Recess]:
    """``pieces``: connected solids in the assembly frame, each optionally ``(solid, cutters)`` with the negative
    volumes that cut into it; ``occupied(points) -> bool`` says whether a point lies
    robustly inside any placed solid. Only OTHER pieces count as occupying a pocket: points within ``margin`` of
    the pocket's own piece are its walls (a coarser union field reads them as inside). Pieces smaller than the
    closing radius cannot hold a pocket of that size and are skipped."""
    found: list[Recess] = []
    for i, piece in enumerate(pieces):
        cutters = ()
        if isinstance(piece, tuple):                      # (piece, cutters overlapping it)
            piece, cutters = piece[0], tuple(piece[1])
        if piece.extents.max() < radius:
            continue
        lining = piece if not cutters else Mesh.concatenate(
            [piece] + [Mesh(c.vertices, c.faces[:, ::-1].copy()) for c in cutters])   # cavity walls face in
        geometry = None                                       # the lining's own geometry, once per piece
        for reg in _pocket_regions(piece, radius, voxel, cutters):
            pts, vox = reg["pts"], reg["voxel"]
            if len(pts) * vox ** 3 < min_volume:
                continue
            # a recess holding (any part of) another piece is not clear: judged per region, not per voxel
            others = occupied(pts) & (reg["own"] > margin)
            if float(others.mean()) > POCKET.max_occupied:
                continue
            mouth = reg["mouth"]
            if not len(mouth):
                continue                                      # fully enclosed: nothing can be inserted
            if reg["axis"] is None:
                hint = mouth.mean(0) - pts.mean(0)
                if np.linalg.norm(hint) < 1e-6:
                    reg["axis"] = (None, "")
                else:
                    hint = hint / np.linalg.norm(hint)
                    extent = float(np.linalg.norm(pts.max(0) - pts.min(0)))
                    rough, _ = escape_axis(_region_field(piece, reg), pts, hint, extent)
                    geometry = geometry or lining_geometry(lining)
                    reg["axis"] = lining_axis(lining, pts, rough, vox, geometry=geometry)
            axis, basis = reg["axis"]
            if axis is None:
                continue
            # straight-path clearance: a part must be able to come in along the axis without passing through material
            steps = np.arange(1, int(np.ceil(path_length / vox)) + 1) * vox
            swept = (mouth[None, :, :] + steps[:, None, None] * axis).reshape(-1, 3)
            if float(occupied(swept).mean()) > POCKET.max_path_blocked:
                continue
            found.append(Recess(i, pts, vox, axis, mouth, reg["rim"], basis))
    found.sort(key=lambda r: -r.volume)
    return found
