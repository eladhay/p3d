"""Assembly as a graph: every part is a node attached to the part it joins, through evidence.

A figure is a tree of attachments: a hand attaches to its wrist cuff, the cuff to the arm, the arm to the
shoulder, a pin goes into the hand, a chain hangs from the pin. The saved assembly view, the parts' joint
features (pockets and pegs), the matching flat faces of a planar cut, rods spanning two parts and resting contact
propose attachments; none is trusted alone.
Each proposal is an edge (child, parent, child pose relative to the parent) with its evidence; the assembly is
the tree from the root that explains the most with the least conflict.

This module holds the graph's pieces:

* ``Node``: a part (object) with its meshes in a reference frame and, when it has one, its saved pose;
* ``validated_root``: which members of the saved frame are trusted as the root (they touch the main body and are
  not sunk into it); the others become free nodes whose saved pose is only one candidate among others. Without a
  saved frame relating two parts the largest part is the root;
* ``ports``: a part's joint features (pockets with axis, size and depth), where attachments happen.
"""

from __future__ import annotations

import copy
import hashlib
import heapq
import math
import re
import time
import weakref
import zipfile
from collections import deque
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
from scipy.spatial import cKDTree

from ..mesh.model import DisjointSets, Mesh
from .recess import BoundedCache
from .rigid import area_samples, axis_angle as _about
from .params import DEFAULT, active, group

CONTACT = group("contact")
CUT = group("cuts")
EVID = group("evidence")
FEAT = group("features")
JOINT = group("joints")
LAYOUT = group("layout")
ROD = group("rods")
SAVED = group("saved")
TREE = group("tree")
# a long stage (the tree search, the audits) logs a line at least this often, so a run stopped by its time limit
# shows where it was; logging only, no result depends on it
PROGRESS_SECONDS = 60.0
# former module constants other modules and tests read: the defaults (the active values are the
# GraphParams' in force, read through the groups above)
AMBIGUOUS_MARGIN = DEFAULT.tree.ambiguous_margin
AMBIGUOUS_MM = DEFAULT.tree.ambiguous_mm
AMBIGUOUS_SETTLES = DEFAULT.tree.ambiguous_settles
CONTACT_MIN_SHARE = DEFAULT.contact.contact_min_share
CONTACT_SEEDS = DEFAULT.contact.contact_seeds
CUT_FACE_MIN_MM2 = DEFAULT.cuts.cut_face_min_mm2
CUT_FACE_SHARE = DEFAULT.cuts.cut_face_share
CUT_MATCH = DEFAULT.cuts.cut_match
FLAT_MIN_MM2 = DEFAULT.cuts.flat_min_mm2
FLOOR_TOL = DEFAULT.rods.floor_tol
FOREST_BEAM = DEFAULT.tree.forest_beam
GRIP_BITE = DEFAULT.joints.grip_bite
LAYOUT_TURN_DEG = DEFAULT.layout.layout_turn_deg
MAX_PAIRINGS = DEFAULT.joints.max_pairings
NAME_CAP = DEFAULT.tree.name_cap
OUTLINE_MATCH = DEFAULT.cuts.outline_match
PRINT_FACE_WEIGHT = DEFAULT.cuts.print_face_weight
PROOF_BEAM = DEFAULT.tree.proof_beam
ROD_FACE_MM2 = DEFAULT.rods.rod_face_mm2
ROD_REACH = DEFAULT.rods.rod_reach
SAVED_TURN_DEG = DEFAULT.cuts.saved_turn_deg
SEAT_AREA = DEFAULT.cuts.seat_area
SEAT_LENGTH = DEFAULT.cuts.seat_length
SEAT_SPINS_KEEP = DEFAULT.cuts.seat_spins_keep
SHEATHED = DEFAULT.joints.sheathed
SOLID = DEFAULT.tree.solid
SPARE_SHARE = DEFAULT.tree.spare_share
TIP_SUPPORT_MM2 = DEFAULT.joints.tip_support_mm2
TRUSTED_JOINT = DEFAULT.tree.trusted_joint
TWIN_BONUS = DEFAULT.tree.twin_bonus


@dataclass
class Node:
    oid: int
    name: str
    mesh: Mesh                                  # model volumes, in the frame given by ``pose`` (saved frame)
    pose: np.ndarray                            # 4x4 that placed ``mesh`` (identity: mesh is in the saved frame)
    saved: bool                                 # has a place in some saved frame
    group: Optional[int] = None                 # index of its saved group
    ports: list = field(default_factory=list)
    pegs: list = field(default_factory=list)
    cutters: tuple = ()                         # its own negative volumes, posed like ``mesh``
    rings: list = field(default_factory=list)   # see-through rings a shaft passes through (a fist's grip)
    shafts: list = field(default_factory=list)  # round stretches of a long part (a handle) that a ring can hold


@dataclass
class Port:
    """A pocket on a part: where another part's key, boss or wrist goes."""
    centre: np.ndarray        # pocket centroid (node frame)
    mouth: np.ndarray         # centre of its opening
    axis: np.ndarray          # outward: straight out of the pocket
    radius: float             # opening radius
    depth: float
    volume: float
    points: np.ndarray        # pocket voxel centres, for fill tests
    wall: np.ndarray = None   # the owner's surface around the pocket, for conformity tests
    neck: bool = False        # a hole into a hollow: its walls are only the hole's rim (see ``_neck``)


FEATURE_BYTES = 512 << 20  # bound on the joint features held (computed again, the same, when dropped)
_FEATURES = BoundedCache(FEATURE_BYTES)
_PORTS_READ: set = set()   # ports keys computed once: computed again from the pockets read then (``ports``)
# code version salts of the cache keys: bump when an algorithm changes. A threshold change needs no bump: each key
# also holds the digest of the params groups its computation reads (``CACHE_GROUPS``), so other params miss it
FEATURE_VERSION = 20       # bump when feature detection changes (invalidates P3D_GRAPH_CACHE entries)
SCORE_VERSION = 34         # bump when joint search or scoring changes
EVIDENCE_VERSION = 3       # bump when a mate candidate's evidence (what is reported, not its score) changes
CACHE_GROUPS = {"features": ("features", "pockets"),                         # ports, pegs, rings, shafts
                "mate": ("features", "pockets", "evidence", "joints"),      # joint search (``mate``)
                "contact": ("evidence", "contact"),                         # resting contact (``contact_candidates``)
                # fit search places (``fit.pair_places``): its volume samples read TREE.inner_* and AUDIT_DEPTH
                "fit": ("fit", "evidence", "tree")}


def params_key(kind: str) -> str:
    """Digest of the params in force that the ``kind`` of cached computation reads (``CACHE_GROUPS``)."""
    return active().digest(*CACHE_GROUPS[kind])


def cache_report() -> str:
    """Bytes held by the in-process geometry caches (features, pockets and their fields, split pieces, surface
    indexes, inside testers): each is bounded, and the progress lines account them."""
    from ..mesh.distance import index_cache_bytes
    from ..mesh.inside import tester_cache_bytes
    from ..telemetry import mb
    from .recess import _HELD, _POCKETS, _SPLITS
    return (f"caches: features {mb(_FEATURES.nbytes())}, pockets {mb(_POCKETS.nbytes())}, "
            f"pocket fields {mb(_HELD.nbytes())}, pieces {mb(_SPLITS.nbytes())}, "
            f"surface index {mb(index_cache_bytes())}, "
            f"inside testers {mb(tester_cache_bytes())}")


def _disk_cache(kind: str, key: tuple, compute):
    """Optional on-disk cache for development runs (set P3D_GRAPH_CACHE to a directory): features and joint
    candidates depend only on the meshes, the code version and the params they read (each key holds
    ``params_key``), so re-runs that change selection logic or unrelated params reuse them."""
    import hashlib
    import os
    import pickle
    root = os.environ.get("P3D_GRAPH_CACHE")
    if not root:
        return compute()
    h = hashlib.blake2b(repr((kind, key)).encode(), digest_size=16).hexdigest()
    path = Path(root) / f"{kind}-{h}.pkl"
    if path.exists():
        try:
            return pickle.loads(path.read_bytes())
        except Exception:
            pass
    value = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(value))
    return value


def _voxel(mesh: Mesh) -> float:
    """Feature resolution: a quarter millimetre for small parts, coarser for large ones (same voxel budget)."""
    return float(np.clip(mesh.extents.max() / 120.0, 0.25, 0.5))


def ports(mesh: Mesh, occupied=None, cutters: tuple = ()) -> list[Port]:
    """Pockets of ``mesh`` at several sizes, deduplicated (one per place and size class). ``cutters``: the part's
    own negative volumes (a socket or bore modelled as a cutter is a pocket, its walls are the cutter's faces)."""
    from .recess import clear_recesses, _fingerprint
    key = ("ports", params_key("features"), _fingerprint(mesh), tuple(_fingerprint(c) for c in cutters))
    if occupied is None and (got := _FEATURES.get(key)) is not None:
        return got
    # each connected solid is closed on its own: the open space between two of an object's separate solids
    # is not a pocket of either, and a sibling solid's material inside one's pocket occupies it
    split = _split(mesh)
    none = occupied or (lambda q: np.zeros(len(q), bool))
    jobs = []
    if len(split) > 1:
        # inside a piece's siblings, by ray parity over their soup: the parity over every piece less the piece's own
        # (a ray's crossings are the sum of each piece's), so one tester of the whole and one per piece answer for
        # every piece, where a tester of each piece's siblings would hold the object's triangles once per piece.
        # The siblings' soup called a point outside its box outside: so does the box test here
        # (on a grid fitted to the triangles: the pocket voxels of every candidate pocket are tested, and on a dense
        # mesh a ray up a millimetre cell meets hundreds of triangles)
        from ..mesh.inside import InsideTester, NUDGE, fitted_cell
        soup = Mesh.concatenate(split)
        cell = fitted_cell(soup)
        whole = InsideTester(soup, cell=cell)
        del soup
        boxes = np.array([p.bounds for p in split])
    for i, piece in enumerate(split):
        lo, hi = piece.bounds
        cuts = tuple(c for c in cutters if np.all(c.bounds[1] >= lo) and np.all(c.bounds[0] <= hi))
        occ = none
        if len(split) > 1:
            rest = np.delete(boxes, i, axis=0)

            def occ(q, own=InsideTester(piece, cell=cell), box=(rest[:, 0].min(0), rest[:, 1].max(0))):
                q = np.asarray(q, float)
                nudged = q + NUDGE
                sib = np.all((nudged >= box[0]) & (nudged <= box[1]), axis=1)
                if sib.any():
                    sib[sib] = whole.contains(q[sib]) ^ own.contains(q[sib], below=True)
                return (sib & _outside_cutters(q, list(cutters))) | none(q)
        jobs.append(((piece, cuts) if cuts else piece, occ))
    from .recess import piece_field
    # one field per piece, padded for the widest closing; not when the ports were computed before (and dropped
    # from the cache since): their pockets are read again on the fields they were read on then
    held = [] if occupied is None and key in _PORTS_READ else \
        [piece_field(piece[0] if isinstance(piece, tuple) else piece, _voxel(mesh), max(FEAT.port_radii + FEAT.neck_radii))
         for piece, _ in jobs]
    out: list[Port] = []
    for rad in FEAT.port_radii + FEAT.neck_radii:
        found = [r for piece, occ in jobs
                 for r in clear_recesses([piece], occ, rad, _voxel(mesh), 4.0, margin=0.5, path_length=3.0)]
        for r in found:
            if r.axis is None:
                continue
            if r.depth > FEAT.port_max_depth or rad in FEAT.neck_radii:
                p = _neck(r)
                if p is None:
                    continue
            else:
                opening = float(np.sqrt(np.max(np.sum((r.mouth - r.opening_centre) ** 2, axis=1)))) if len(r.mouth) else 0.0
                p = Port(r.centroid, r.opening_centre, r.axis / np.linalg.norm(r.axis), opening, r.depth, r.volume, r.points)
            same = [k for k, o in enumerate(out) if np.linalg.norm(o.centre - p.centre) < 1.5 and o.axis @ p.axis > 0.8]
            if same:
                if p.volume > out[same[0]].volume:      # the larger reading of one pocket keeps its full extent
                    out[same[0]] = p
                continue
            out.append(p)
    del held
    if out:
        # the lining is the material boundary: solid faces the cutters leave, cutter walls that bound material
        surf = _material_points({0: mesh}, {0: list(cutters)}, 60000, seed=0 if cutters else 5)[0]
        tree = cKDTree(surf)
        for p in out:
            near = tree.query_ball_point(p.points, r=1.5 * _voxel(mesh))
            idx = np.unique(np.concatenate([np.asarray(n, int) for n in near])) if len(near) else np.zeros(0, int)
            p.wall = surf[idx]
    if occupied is None:
        _FEATURES[key] = out
        _PORTS_READ.add(key)
    return out


def _neck(r) -> Optional[Port]:
    """A hole into a hollow: a pocket far deeper or wider than its opening (a hollow hammer head entered through a
    hole in its wall) read as the bore under its opening. The axis is the opening's own normal (the hollow's escape
    direction is meaningless), and the pocket is cut to the cylinder of the opening's radius, PORT_MAX_DEPTH deep.
    None when the opening is not narrow against what lies behind it."""
    mouth = r.mouth
    if len(mouth) < 8:
        return None
    c = mouth.mean(0)
    rad = float(np.sqrt(np.max(np.sum((mouth - c) ** 2, axis=1))))
    behind = float(np.max(np.linalg.norm(r.points - c, axis=1)))
    if rad > FEAT.neck_max_radius or behind < FEAT.neck_behind * rad:
        return None
    w, v = np.linalg.eigh(np.cov((mouth - c).T))
    if w[0] > 0.2 * w[1]:
        return None                                 # the opening is no flat disc
    axis = v[:, 0] * (1 if v[:, 0] @ (c - r.points.mean(0)) > 0 else -1)
    d = (c - r.points) @ axis                       # depth below the opening
    off = np.linalg.norm((r.points - c) - np.outer((r.points - c) @ axis, axis), axis=1)
    keep = (d >= -r.voxel) & (d <= FEAT.port_max_depth) & (off <= rad)
    if keep.sum() * r.voxel ** 3 < 4.0:
        return None
    pts = r.points[keep]
    return Port(pts.mean(0), c, axis, rad, float(d[keep].max()), float(keep.sum() * r.voxel ** 3), pts, neck=True)


def _outside_cutters(pts: np.ndarray, cutters: list, testers: dict | None = None) -> np.ndarray:
    """Mask of points not inside any of ``cutters`` (a part's negative volumes: their space is not material).
    ``testers``: a dict to keep each cutter's inside tester in across calls on the same cutters (building one
    grids the cutter's triangles); without it each call builds its own."""
    from ..mesh.inside import inside_tester
    keep = np.ones(len(pts), bool)
    for i, c in enumerate(cutters or []):
        lo, hi = c.bounds
        box = np.all((pts >= lo) & (pts <= hi), axis=1) & keep
        if box.any():
            tester = None if testers is None else testers.get(i)
            if tester is None:
                tester = inside_tester(c)
                if testers is not None:
                    testers[i] = tester
            keep[np.flatnonzero(box)[tester.contains(pts[box])]] = False
    return keep


def _touch(a, b, meshes, pts, trees, touch, cutters) -> bool:
    """Two parts in contact: samples of either within ``touch`` of the other's samples, or - when the larger
    part's samples are too sparse for that (a small patch holds none of them) - the smaller part's samples within
    ``touch`` of the larger part's true material boundary (shell faces its cutters leave, and its cavity walls)."""
    if (np.isfinite(trees[b].query(pts[a], distance_upper_bound=touch)[0]).any()
            or np.isfinite(trees[a].query(pts[b], distance_upper_bound=touch)[0]).any()):
        return True
    from .contact import touches_material
    small, large = (a, b) if float(meshes[a].area) <= float(meshes[b].area) else (b, a)
    return touches_material(pts[small], meshes[large], list((cutters or {}).get(large) or []), touch)

def _pieces(mesh: Mesh) -> tuple:
    """(connected pieces, the piece of each face) of an object's mesh, kept on the mesh: several checks sample it.
    Closed shells that weld at a vertex or an edge (overlapping volumes from one corner) are separate pieces."""
    from .contact import compact_piece, connected_pieces
    seen = getattr(mesh, "_pieces_cache", None)
    if seen is not None and seen[0] is mesh.vertices and seen[1] is mesh.faces:
        return seen[2]
    pieces, owner = connected_pieces(mesh, labels=True)
    split, owner2 = [], np.full(len(mesh.faces), -1)
    for k, piece in enumerate(pieces):
        sel = np.flatnonzero(owner == k)
        shells = _shells(piece)
        for lab in ([None] if shells is None else range(int(shells.max()) + 1)):
            owner2[sel if lab is None else sel[shells == lab]] = len(split)
            split.append(piece if lab is None else compact_piece(piece.vertices, piece.faces[shells == lab]))
    out = (pieces, owner) if len(split) == len(pieces) else (split, owner2)
    object.__setattr__(mesh, "_pieces_cache", (mesh.vertices, mesh.faces, out))
    return out


def _weld(vertices: np.ndarray) -> np.ndarray:
    """One id per distinct vertex position (to 1e-6 mm): the groups of a row-wise ``np.unique``, from one sort."""
    r = np.round(np.asarray(vertices, float), 6)
    if not len(r):
        return np.zeros(0, np.int64)
    o = np.lexsort(r.T[::-1])
    new = np.any(r[o][1:] != r[o][:-1], axis=1)
    ids = np.empty(len(r), np.int64)
    ids[o] = np.concatenate([[0], np.cumsum(new)])
    return ids


def _shells(piece: Mesh) -> Optional[np.ndarray]:
    """Label of each face's shell when a welded piece is two or more closed shells that meet only at vertices or at
    edges they share (a shared edge has four faces): faces are joined across edges with exactly two faces, and
    the split stands only if every part is closed (each of its edges used twice). Else None (one shell, or a
    piece open or patched together, which stays whole)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    if len(piece.faces) < 8:
        return None
    weld = _weld(piece.vertices)
    f = weld.reshape(-1)[piece.faces]
    del weld
    n, wide = len(f), int(f.max()) + 1
    # one integer per edge (its welded ends, lower first), the three edges of every face in turn (edge j of face i
    # at j n + i): sorts like the rows, at a fraction of a row sort's cost. The edges sorted once, stably, give
    # each edge's group of equal edges and its count (what a ``np.unique`` would, without its second sort)
    key = np.concatenate([np.minimum(f[:, j], f[:, (j + 1) % 3]) * wide + np.maximum(f[:, j], f[:, (j + 1) % 3])
                          for j in range(3)])
    del f
    order = np.argsort(key, kind="stable")
    key = key[order]
    same = key[1:] == key[:-1]
    del key
    group = np.concatenate([[0], np.cumsum(~same)])                     # each sorted edge's group
    count = np.bincount(group)
    at = np.flatnonzero(same & (count[group[:-1]] == 2))                # the two faces of a manifold edge
    a, b = order[at] % n, order[at + 1] % n
    del at, same
    k, lab = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)
    del a, b
    if k < 2:
        return None
    # every shell closed: of two faces at least, each of its edges used by exactly two of its faces
    if np.bincount(lab, minlength=k).min() < 2:
        return None
    pair = np.empty(len(order), np.int64)
    pair[order] = group * k                                             # each edge's group, in face order ...
    pair += np.tile(lab, 3)                                             # ... with its face's shell
    if np.any(np.unique(pair, return_counts=True)[1] != 2):
        return None
    return lab


def _one_shell(mesh: Mesh) -> bool:
    """The mesh is a single closed shell: every edge (vertices welded) has exactly two faces. Duplicated or
    coincident shells share edges with four faces, so they are not one. Kept on the mesh."""
    seen = getattr(mesh, "_one_shell_cache", None)
    if seen is not None and seen[0] is mesh.vertices and seen[1] is mesh.faces:
        return seen[2]
    one = False
    if len(mesh.faces):
        weld = _weld(mesh.vertices)
        f = weld.reshape(-1)[mesh.faces]
        edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        one = bool(np.all(np.unique(edges[:, 0].astype(np.int64) * (int(f.max()) + 1) + edges[:, 1],
                                    return_counts=True)[1] == 2))
    object.__setattr__(mesh, "_one_shell_cache", (mesh.vertices, mesh.faces, one))
    return one


def _unburied(mesh: Mesh, pts: np.ndarray, faces) -> tuple:
    """(mask of ``pts``, sampled on ``faces`` of ``mesh``, that lie on the outer boundary of the object's union of
    positive pieces; the pieces). A sample is tested a hair off its face on the outward side: there inside another
    piece it is buried, or glued against that piece's opposite face. A face shared with another piece facing the
    same way (a duplicated shell, a flush side) is exterior and kept once, by the lowest-numbered piece."""
    from .contact import inside_any
    pieces, owner = _pieces(mesh)
    keep = np.ones(len(pts), bool)
    if len(pieces) > 1 and faces is not None:
        normals = mesh.face_normals[faces]
        for k, piece in enumerate(pieces):
            mine = np.flatnonzero(owner[faces] == k)
            if not len(mine):
                continue
            step = FEAT.coincident_mm * (1.0 if piece.volume >= 0 else -1.0) * normals[mine]   # outward, either winding
            others = [q for j, q in enumerate(pieces) if j != k]
            out = inside_any(pts[mine] + step, others)
            if k and (~out).any():                 # the same face of a lower piece is sampled there already
                free = np.flatnonzero(~out)
                out[free[inside_any(pts[mine][free] - step[free], pieces[:k])]] = True
            keep[mine] = ~out
    return keep, pieces


def _inside_material(mesh: Mesh, pieces: list):
    """Inside test for an object's solid: inside any of its positive pieces (not by parity over the soup)."""
    from ..mesh.inside import inside_tester
    from .contact import inside_any
    if len(pieces) < 2:
        return inside_tester(mesh)
    return type("AnyPiece", (), {"contains": staticmethod(lambda q: inside_any(q, pieces))})


def _material_points(meshes: dict, cutters: dict, n: int, seed: int = 0) -> dict:
    """Surface samples of each part's material: its solid's faces outside its own cutters and not buried in
    another of its positive pieces, plus its cavity walls (each cutter's surface where it lies inside the solid)."""
    pts, pieces = {}, {}
    for o, m in meshes.items():
        p, faces = area_samples(m, n, seed=o + seed, return_faces=True)
        keep, pieces[o] = _unburied(m, p, faces)
        if cutters.get(o):
            keep[keep] = _outside_cutters(p[keep], cutters[o])
        pts[o] = p[keep]
    for o, cuts in cutters.items():
        if o in pts and cuts:
            walls, inside = [], _inside_material(meshes[o], pieces[o])
            for i, c in enumerate(cuts):
                w = area_samples(c, max(500, n // 10), seed=o + 1 + i)
                w = w[inside.contains(w)]
                others = [d for j, d in enumerate(cuts) if j != i]
                if others and len(w):            # inside another cutter it is open space, not a wall
                    w = w[_outside_cutters(w, others)]
                walls.append(w)
            pts[o] = np.vstack([pts[o]] + walls)
    return pts


def _components(meshes: dict[int, Mesh], touch: float = None, n: int = 20000,
                cutters: Optional[dict] = None) -> list[list[int]]:
    """Touching components; a part's faces inside its own cutters are not material and cannot touch."""
    touch = LAYOUT.root_touch_mm if touch is None else touch
    cutters = cutters or {}
    pts = _material_points(meshes, cutters, n)
    trees = {o: cKDTree(p) for o, p in pts.items()}
    ids = list(meshes)
    sets = DisjointSets(ids)
    for i, a in enumerate(ids):
        lo_a, hi_a = pts[a].min(0), pts[a].max(0)
        for b in ids[i + 1:]:
            if sets.find(a) == sets.find(b):
                continue
            lo_b, hi_b = pts[b].min(0), pts[b].max(0)
            if np.any(lo_a > hi_b + touch) or np.any(lo_b > hi_a + touch):
                continue
            if _touch(a, b, meshes, pts, trees, touch, cutters):
                sets.union(a, b)
    return sorted(sets.groups(ids).values(), key=len, reverse=True)


def _sunk_share(meshes: dict[int, Mesh], o: int, n: int = 1500, cutters: Optional[dict] = None) -> float:
    """Share of a member's material boundary (area-weighted, cavity walls included) inside the other members'
    material (a connector seated in a socket that a negative volume makes is in the cavity, not sunk)."""
    from ..mesh.inside import inside_tester
    cutters = cutters or {}
    pts, wt = boundary_samples(meshes[o], cutters.get(o), n, seed=o)
    inside = np.zeros(len(pts), bool)
    for b, mb in meshes.items():
        if b == o:
            continue
        lo, hi = mb.bounds
        box = np.all((pts >= lo) & (pts <= hi), axis=1) & ~inside
        if box.any():
            hit = np.flatnonzero(box)[inside_tester(mb, cell=2.0).contains(pts[box])]
            if cutters.get(b):
                hit = hit[_outside_cutters(pts[hit], cutters[b])]
            inside[hit] = True
    return float(wt[inside].sum() / wt.sum()) if len(pts) and wt.sum() > 0 else 0.0


def material_volume(mesh: Mesh, field, cutters) -> float:
    """A part's material volume: its solid minus its own negative volumes, overlapping positive volumes counted once.
    A plain solid (one piece, no cutters) is its mesh's exact volume. Otherwise the material grid, when there is a
    closed one: shells that overlap may share a vertex or an edge and weld into one piece, so the mesh's own volume
    (used without a grid, or for an open mesh) counts the overlap."""
    plain = not len(cutters or ()) and len(_pieces(mesh)[0]) == 1 and _one_shell(mesh)
    if not plain and field is not None and field.closed:   # an open mesh's field is unsigned: it has no inside
        return float(_negative_voxels(field)) * field.voxel ** 3
    return abs(float(mesh.volume))


def validated_root(members: dict[int, Mesh], cutters: Optional[dict] = None, volume=None) -> tuple[list[int], dict]:
    """The trusted core of a saved frame: of the touching components, each minus its members sunk into the rest
    (and what is left still touching), the one with the most members (the most material among equal ones). The
    report's ``sunk`` holds the sunk members of every component, ``floating`` the rest of the others.
    ``cutters``: each member's negative volumes (posed like it), which are not material; ``volume``: a member's
    material volume (default: its mesh's).

    Returns (root members, report with each excluded member and why)."""
    volume = volume or (lambda o: abs(float(members[o].volume)))

    def rank(c):
        return len(c), sum(volume(o) for o in c)

    def validated(comp):
        core, sunk, floating = list(comp), {}, []
        if len(core) < 2:
            return core, sunk, floating
        for o in list(core):
            share = _sunk_share({k: members[k] for k in core}, o, cutters=cutters)
            if share >= LAYOUT.sunk_share:
                core.remove(o)
                sunk[o] = round(share, 3)
        if sunk and len(core) > 1:
            # a sunk member may have been the only link between two others: what remains must still touch
            parts = _components({k: members[k] for k in core}, cutters=cutters)
            top = max(parts, key=rank)
            core, floating = list(top), [c for c in parts if c is not top]
        return core, sunk, floating
    # every component is validated: one that loses members can rank below a smaller one, and a member sunk in a
    # component that does not win is still parked, not part of any frame a rod may span
    checked = [validated(c) for c in _components(members, cutters=cutters)]
    best = max(range(len(checked)), key=lambda i: rank(checked[i][0]))
    core, sunk, floating = checked[best]
    for i, (c, s, f) in enumerate(checked):
        if i != best:
            sunk = {**sunk, **s}
            floating = floating + [x for x in [c] + f if x]
    return core, {"floating": floating, "sunk": sunk}


@dataclass
class Candidate:
    """``child`` placed relative to ``parent``: child-frame points map to the parent frame by ``R @ p + t``."""
    child: int
    parent: int
    R: np.ndarray
    t: np.ndarray
    source: str
    evidence: dict
    score: float = 0.0

    def matrix(self) -> np.ndarray:
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = self.R, self.t
        return m


def _between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v = np.cross(a, b)
    s, c = float(np.linalg.norm(v)), float(a @ b)
    if s < 1e-9:
        if c > 0:
            return np.eye(3)
        perp = np.cross(a, [1.0, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1.0, 0])
        return _about(perp, np.pi)
    return _about(v, np.arctan2(s, c))


def _thinned(pocket, most: int):
    """``pocket`` with at most ``most`` of its points and of its wall points (an even, deterministic subset)."""
    if pocket is None:
        return None
    pts, wall = pocket.points, pocket.wall
    if len(pts) <= most and (wall is None or len(wall) <= most):
        return pocket
    return replace(pocket, points=pts[::max(1, -(-len(pts) // most))],
                   wall=None if wall is None else wall[::max(1, -(-len(wall) // most))])


def _features(node: Node) -> tuple[list, list]:
    return list(node.ports), list(getattr(node, "pegs", []) or [])


def _width(feature) -> float:
    """Equivalent radius of a pocket's or peg's cross-section (volume over length)."""
    if isinstance(feature, Port):
        return float(np.sqrt(feature.volume / (np.pi * max(feature.depth, 0.5))))
    return float(feature.radius)


def _fit_width(peg, pocket) -> float:
    """The width of ``pocket`` that ``peg`` is gated against: its opening for a tube (whose radius is its outside:
    a pocket read part full, as a cut's dowel socket under its lid, has a smaller equivalent width than the
    opening it is entered through), else its equivalent width, as the peg's own."""
    return max(_width(pocket), float(pocket.radius)) if getattr(peg, "tube", False) else _width(pocket)


def _plug_slide(peg, pocket) -> np.ndarray:
    """Slides worth trying for a peg in a pocket: from the peg's centre at the pocket's floor to the peg barely
    entering (anchors are the peg's and the pocket's centroids, the slide runs along the pocket's outward axis)."""
    lo = -(pocket.depth / 2 + 1.0)
    hi = pocket.depth / 2 + peg.length / 2 + 1.0
    return np.arange(lo, hi + 1e-9, 0.5)


def _long_axis(mesh: Mesh) -> tuple:
    """(axis, lowest, highest) of a part along the principal axis of its surface (each face weighted by its area:
    a finely tessellated end does not tilt it), spanning its referenced vertices; kept on the mesh for as long as
    its vertex and face arrays stay the same."""
    key = (id(mesh.vertices), id(mesh.faces))
    cached = getattr(mesh, "_long_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    tri = mesh.triangles
    w = mesh.area_faces
    if w.sum() <= 0:
        w = np.ones(len(tri))
    mid = (tri.mean(1) * w[:, None]).sum(0) / w.sum()
    # each triangle's exact second moment (uniform over its area): subdividing a face changes nothing (the corners
    # moved to the centre in place: a dense mesh's corners are 72 bytes a face)
    v = np.subtract(tri, mid, out=tri)
    s = v.sum(1)
    second = np.einsum("f,fki,fkj->ij", w, v, v) + np.einsum("f,fi,fj->ij", w, s, s)
    a = np.linalg.eigh(second)[1][:, -1]
    used = mesh._used_mask()
    t = (mesh.vertices if used is None else mesh.vertices[used]) @ a
    value = (a, float(t.min()), float(t.max()))
    object.__setattr__(mesh, "_long_cache", (key, value))
    return value


def _at_tip(mesh: Mesh, feature) -> bool:
    """A connector at the far end of a part, facing out along its length: where a handle piece meets the next. A
    pocket's mouth, or the base a peg leaves the part from, lies within TIP_MM of that end; a peg as long as half the
    part is the part itself, not a connector at its end."""
    a, lo, hi = _long_axis(mesh)
    if isinstance(feature, Port):
        at = feature.mouth
    else:
        if feature.length >= (hi - lo) / 2:
            return False
        at = feature.base
    t = float(at @ a)
    return (min(t - lo, hi - t) <= JOINT.tip_mm
            and abs(float(feature.axis @ a)) >= np.cos(np.radians(JOINT.tip_facing_deg)))


def _end_faces(key, pts: np.ndarray, w: np.ndarray, touching: np.ndarray) -> float:
    """Share of a part's surface (samples ``pts`` with area weights ``w``) touching the other part (``touching``)
    on the end face a key leaves from: in the plane of its pocket's mouth or its peg's base, beyond the key's widest
    reach (a square key's corners included), so that no wall of the key counts."""
    shoulder = key.mouth if isinstance(key, Port) else key.base
    rel = key.points - key.centre
    reach = float(np.linalg.norm(rel - np.outer(rel @ key.axis, key.axis), axis=1).max()) if len(rel) else 0.0
    if len(rel) > 1:                                 # its points are voxel centres: its walls lie up to half a voxel's
        step = float(np.median(cKDTree(key.points).query(key.points, k=2)[0][:, 1]))   # diagonal beyond them
        reach += step * np.sqrt(3) / 2
    rel = pts - key.centre
    off = np.linalg.norm(rel - np.outer(rel @ key.axis, key.axis), axis=1)
    on = touching & (np.abs((pts - shoulder) @ key.axis) <= JOINT.shoulder_mm) & (off > reach + JOINT.key_clear)
    return float(w[on].sum() / w.sum())


def _joint_pairs(child: Node, parent: Node) -> list[tuple]:
    """Feature pairs that can form a joint, each as (kind, child anchor, child axis, parent anchor, parent axis,
    slides, child pocket or None, parent pocket or None). The child's axis is turned onto the parent's (opposite)
    axis and its anchor slid along that line:

    * pocket-pocket: two flush faces, keys interlocking (mouths facing);
    * peg-pocket: the child's peg into the parent's pocket (a pin into a fist, a wrist into a cuff);
    * pocket-peg: the parent's peg into the child's pocket (a shoulder's key into an arm).
    Pairs are gated by size before any search: a peg must fit its pocket's width (it may be a little wider: a press
    fit) and must not be lost in it. Facing pockets interlock (a small key pocket in a wide ring), so only volumes
    an order of magnitude apart are not paired."""
    cp, cg = _features(child)
    pp, pg = _features(parent)
    out = []
    for a in cp:
        for b in pp:
            if 0.1 <= a.volume / b.volume <= 10:       # interlocking keys: a small key pocket meets a wide ring
                out.append(("pocket-pocket", a.centre, a.axis, b.centre, b.axis, JOINT.mate_slide, a, b, a, b))
    for a in cg:
        for b in pp:
            if 0.5 <= _width(a) / _fit_width(a, b) <= 1.3:
                out.append(("peg-pocket", a.centre, a.axis, b.centre, b.axis, _plug_slide(a, b), None, b, a, b))
    for a in cp:
        for b in pg:
            if 0.5 <= _width(b) / _fit_width(b, a) <= 1.3:
                out.append(("pocket-peg", a.centre, a.axis, b.centre, b.axis, _plug_slide(b, a), a, None, a, b))
    # the closest matches in size first, and only so many: parts covered in small decorative recesses offer
    # hundreds of pairings, nearly all between features of unrelated sizes
    def mismatch(pair):
        a, b = pair[8], pair[9]
        wa = _fit_width(b, a) if isinstance(a, Port) and isinstance(b, Peg) else _width(a)
        wb = _fit_width(a, b) if isinstance(b, Port) and isinstance(a, Peg) else _width(b)
        return abs(np.log(wa / wb)) + abs(np.log(_length(a) / _length(b)))
    out.sort(key=mismatch)
    # repeated sockets of one size can push the real connector past the size budget before any geometry is
    # looked at: of the rest, the pairings the saved layout already brings together (close, axes facing) are
    # searched too
    def apart(pair):
        return float(np.linalg.norm(pair[1] - pair[3])) + 10.0 * (1.0 + float(pair[2] @ pair[4]))
    rest = sorted(out[JOINT.max_pairings:], key=apart)
    # and a part's main connector (a post into a hammer's head) is outnumbered by small recesses that happen to
    # match each other more closely in size: the largest of the rest are searched as well
    large = sorted(rest[JOINT.max_placed_pairings:], key=lambda pair: -min(pair[8].volume, pair[9].volume))
    chosen = out[:JOINT.max_pairings] + rest[:JOINT.max_placed_pairings] + large[:JOINT.max_large_pairings]
    # two pieces of one long part (a handle cut in two) meet end to end on a small key, outnumbered by surface
    # detail of its size: the closest-sized pairings of features at both parts' tips are searched as well
    taken = {id(pair) for pair in chosen}
    tips = [pair for pair in out if id(pair) not in taken and pair[0] != "pocket-pocket"
            and _at_tip(child.mesh, pair[8]) and _at_tip(parent.mesh, pair[9])]
    return chosen + tips[:JOINT.tip_pairings] + _grip_pairs(child, parent)


def _length(feature) -> float:
    """A pocket's depth or a peg's length (at least half a millimetre)."""
    return max(0.5, float(feature.depth if isinstance(feature, Port) else feature.length))


COARSE_BATCH = 64          # coarse settings read from the parent's field in one call (64 x 625 samples: under 1 MB)
FINE_BATCH = 8             # fine settings read in one call (8 x 2500 samples), few enough to keep every core busy


def _conformity(pocket, other_field) -> float:
    """Share of a pocket's wall that the other part lines (its surface within LINED_MM): a wrist in its cuff lines
    the cuff all round; a part pushed into a decorative groove fills some of it but lines little of its wall."""
    if pocket.wall is None or not len(pocket.wall):
        return 0.0
    return float((np.abs(other_field(pocket.wall)) <= EVID.lined_mm).mean())


def _sheathed(neck: Port, pts: np.ndarray) -> float:
    """Share of a peg's material (``pts``, in the neck's frame) through a hole into a hollow: past its mouth and
    within its radius. Such a hole's wall is a thin rim that no peg lines far; a post that has gone in through it
    is held all the same (a hammer's hollow head on its stand)."""
    if not len(pts):
        return 0.0
    rel = pts - neck.mouth
    h = -(rel @ neck.axis)
    off = np.linalg.norm(rel + np.outer(h, neck.axis), axis=1)
    return float(((h >= 0) & (off <= neck.radius)).mean())


def joint_score(lined_child: float, lined_parent: float, contact_mm2: float, penetrating: float,
                child_area: float = np.inf, need: Optional[float] = None) -> float:
    """How well the joint's pockets are lined by the other part, backed by contact up to SUPPORT_MM2 (or, for a
    part too small to reach that, most of its surface: a pin buried in its hole), minus interpenetration."""
    # a large part needs a share of its surface to bear, not a fixed patch: a big cover touching a hand's knuckle
    # over a fingertip's area is not held by it
    if need is None:
        need = max(min(EVID.support_mm2, EVID.small_support * child_area), EVID.large_support * child_area) \
            if np.isfinite(child_area) else EVID.support_mm2
    support = min(1.0, contact_mm2 / need)
    # lining counts as far as contact backs it: a small peg lines a shallow decorative groove all round while
    # barely touching the part (a kunai tip in a hem's relief); a real joint lines its pocket and bears on it
    return (lined_child + lined_parent) * support + 0.5 * support - 20 * penetrating


def _reads(field, pts: np.ndarray, rows: int) -> list:
    """``field`` at each block of ``rows`` points in turn: exactly what a call of its own per block reads (in one
    pass, ``SDF.reads``, when the field can)."""
    if hasattr(field, "reads"):
        return field.reads(pts, rows)
    return [field(pts[i:i + rows]) for i in range(0, len(pts), rows)]


def _differences(field, q: np.ndarray, h: float) -> list:
    """``field(q + h e) - field(q - h e)`` along each axis ``e``: the six reads of a central difference in one."""
    if not len(q):
        return [field(q + h * e) - field(q - h * e) for e in np.eye(3)]
    r = _reads(field, np.concatenate([x for e in np.eye(3) for x in (q + h * e, q - h * e)]), len(q))
    return [r[0] - r[1], r[2] - r[3], r[4] - r[5]]


def seat_pose(sample: tuple, field, R: np.ndarray, t: np.ndarray, bands=None, steps=None) -> tuple:
    """Seat a part on another's surface from a nearby pose: the part's material boundary points within a band of
    the other's surface are drawn to it (to a small clearance) and points inside it pushed out, by the rigid move
    that best does so (point-to-plane least squares on the other's distance field, its gradient as the normal;
    penetrating points weigh more). The band narrows as the fit closes. Returns the seated (R, t)."""
    steps = EVID.seat_steps if steps is None else steps
    bands = EVID.seat_bands if bands is None else bands
    pts, w = sample
    R, t = R.copy(), np.asarray(t, float).copy()
    h = 0.5 * float(getattr(field, "voxel", 0.25))
    for band in bands:
        for _ in range(steps):
            P = pts @ R.T + t
            d = field(P)
            sel = d < band
            if sel.sum() < 12:
                break
            q, r, ws = P[sel], d[sel] - EVID.seat_clearance, w[sel]
            n = np.stack(_differences(field, q, h), axis=1)
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
            wt = ws * np.where(r < 0, 4.0, np.exp(-(r / band) ** 2))
            c = q.mean(0)
            J = np.hstack([np.cross(q - c, n), n])                  # d(distance) / d(turn about c, move)
            A = J.T @ (J * wt[:, None]) + 1e-3 * float(wt.sum()) * np.eye(6)
            x = np.linalg.solve(A, -J.T @ (wt * r))
            om, v = x[:3], x[3:]
            if np.linalg.norm(om) > EVID.seat_max_turn:
                om *= EVID.seat_max_turn / np.linalg.norm(om)
            if np.linalg.norm(v) > EVID.seat_max_move:
                v *= EVID.seat_max_move / np.linalg.norm(v)
            ang = float(np.linalg.norm(om))
            dR = _about(om, ang) if ang > 1e-12 else np.eye(3)
            R, t = dR @ R, dR @ (t - c) + c + v
            if ang < 1e-5 and np.linalg.norm(v) < 1e-4:
                break
    return R, t


def _leash(pair, R: np.ndarray, t: np.ndarray) -> dict:
    """Where a seated child's paired feature ended up relative to the parent's: off its axis, along it, and
    whether it is still at it (``seat_pose`` draws the child to the parent's whole surface, so it can slide onto
    another surface, away from the connector it was seeded at)."""
    ca, cax, pa, pax, slides, cf, pf = pair[1], pair[2], pair[3], pair[4], pair[5], pair[8], pair[9]
    q = R @ ca + t - pa
    along = float(q @ pax)
    off = float(np.linalg.norm(q - along * pax))
    tilt = float(np.degrees(np.arccos(np.clip(-(R @ cax) @ pax, -1.0, 1.0))))   # 0: facing, as seeded
    reach = JOINT.seat_leash + max(_width(cf), _width(pf))
    at = off <= reach and slides[0] - reach <= along <= slides[-1] + reach and tilt <= JOINT.seat_tilt_deg
    return {"off_axis_mm": round(off, 2), "along_mm": round(along, 2), "tilt_deg": round(tilt, 1),
            "at_connector": bool(at)}


def mate(child: Node, parent: Node, child_field, parent_field, n: int = 2500,
         seconds: Optional[dict] = None) -> list[Candidate]:
    """Joint candidates between two parts from their features (pockets and pegs). For each compatible pair the
    child's feature axis is turned to face the parent's, and only the two remaining freedoms are searched: spin
    about the shared line and slide along it, coarse first (12 degrees, 1 mm, fewer samples), then finely around
    the best coarse settings. Evidence: the share of each pocket filled by the other part, contact between the
    two, and interpenetration (theirs only; other parts are judged when the tree is composed). Several distinct
    candidates are kept: one joint alone can be ambiguous (a round boss spins freely); the rest of the tree
    decides. ``seconds``, when given, accumulates the time of each stage (samples, coarse, fine, scouting,
    polish) and the settings tried."""
    from .rigid import pmap
    pairs = _joint_pairs(child, parent)
    if not pairs:
        return []
    child_long, parent_long = _long_axis(child.mesh)[0], _long_axis(parent.mesh)[0]
    tip_pairs = {id(pair) for pair in pairs if pair[0] in ("peg-pocket", "pocket-peg") and _at_tip(child.mesh, pair[8])
                 and _at_tip(parent.mesh, pair[9])}
    clock = _Stages(seconds)
    # the child's material boundary: shell faces its cutters leave and its cavity walls (a socket the parent's
    # peg lines is contact), each sample weighted by the area it stands for
    full, wt = boundary_samples(child.mesh, child.cutters, n, seed=11)
    k = max(400, n // 4)
    coarse, area = (full[:k], wt[:k]), float(wt.sum())
    full = (full, wt)
    walls: dict = {}

    def _few(pts):
        return pts[::max(1, -(-len(pts) // JOINT.pocket_points))]

    def peg_wall(node, peg):
        """A peg's surface: the part's boundary samples on its protruding material. A peg buried in a pocket is
        lined by it all round, whatever the pocket's shape (a pin held in a fist's grip, whose channel is wider than
        the pin where the fingers part)."""
        if id(peg) not in walls:
            if node is not child and "parent" not in walls:
                walls["parent"] = boundary_samples(node.mesh, node.cutters, n, seed=11)[0]
            pts = full[0] if node is child else walls["parent"]
            near = cKDTree(peg.points).query(pts, distance_upper_bound=JOINT.peg_wall_mm)[0] < np.inf
            walls[id(peg)] = type("PegWall", (), {"wall": pts[near]})
        return walls[id(peg)]

    turns: dict = {}

    def setting(k, th, s):
        """The pose of pairing ``k`` at spin ``th`` and slide ``s``; its rotation is the same for every slide (built
        once: the threads may each build one, all equal)."""
        kind, ca, cax, pa, pax = pairs[k][:5]
        R = turns.get((k, th))
        if R is None:
            R = turns[(k, th)] = _about(pax, th) @ _between(cax, -pax)
        return R, pa + pax * s - R @ ca

    def evaluate(k, th, s, sample, scout=False):
        return judge(pairs[k], *setting(k, th, s), sample, th, s, scout)

    def evaluate_batch(batch, sample, scout=False, blocks=False):
        """``evaluate`` for several settings, the parent's field read once for all of them (the same values: the
        field is read point by point; one call instead of one per setting). ``blocks``: each setting's points
        read exactly as ``evaluate`` reads them, of the same type too (``_reads``)."""
        poses = [setting(k, th, s) for k, th, s in batch]
        m = len(sample[0])
        pts = np.concatenate([sample[0] @ R.T + t for R, t in poses])
        if blocks:
            d = _reads(parent_field, pts, m)
            return [judge(pairs[k], R, t, sample, th, s, scout, d[i])
                    for i, ((k, th, s), (R, t)) in enumerate(zip(batch, poses))]
        d = parent_field(pts)
        return [judge(pairs[k], R, t, sample, th, s, scout, d[i * m:(i + 1) * m])
                for i, ((k, th, s), (R, t)) in enumerate(zip(batch, poses))]

    def judge(pair, R, t, sample, th, s, scout=False, d=None):
        kind, ca, cax, pa, pax, _, cpk, ppk, cf, pf = pair
        pts, w = sample
        # pocket fill and lining are shares: an even subset of a pocket's points measures them (the coarse grid on
        # fewer, like its surface samples)
        few = len(pts) < len(full[0])
        cpk, ppk = (_thinned(x, JOINT.pocket_points_coarse if few else JOINT.pocket_points) for x in (cpk, ppk))
        if d is None:
            d = parent_field(pts @ R.T + t)
        # a plug is a press fit: its corners may bite a print tolerance into the walls of its pocket
        pen = float(w[d < -(JOINT.plug_bite if kind != "pocket-pocket" else 0.3)].sum() / w.sum())
        if pen > EVID.mate_max_pen:
            if not scout or pen > JOINT.seed_max_pen:
                return None
            # too deep for a joint, yet maybe only because the feature axes are a little off: a scouting seed
            # for the refinement below, ranked by its contact alone (no evidence)
            return float(w[np.abs(d) <= 0.3].sum() / w.sum()) - 2 * pen, R, t, None
        fill_c = float((parent_field(cpk.points @ R.T + t) < 0).mean()) if cpk is not None else 0.0
        fill_p = float((child_field((ppk.points - t) @ R) < 0).mean()) if ppk is not None else 0.0
        # a pocket is lined by the other part's surface; a peg by the walls of the pocket it is buried in
        conf_c = _conformity(cpk if cpk is not None else peg_wall(child, cf), lambda q: parent_field(q @ R.T + t))
        conf_p = _conformity(ppk if ppk is not None else peg_wall(parent, pf), lambda q: child_field((q - t) @ R))
        raw_c, raw_p, sheath, neck = conf_c, conf_p, 0.0, None
        if cpk is not None and cpk.neck and isinstance(pf, Peg) and pf.radius >= JOINT.neck_snug * cpk.radius:
            sheath = _sheathed(cpk, (_few(pf.points) - t) @ R)
        if ppk is not None and ppk.neck and isinstance(cf, Peg) and cf.radius >= JOINT.neck_snug * ppk.radius:
            sheath = _sheathed(ppk, _few(cf.points) @ R.T + t)
        if cpk is not None and cpk.neck:
            conf_c, neck = max(conf_c, sheath), cpk
        if ppk is not None and ppk.neck:
            conf_p, neck = max(conf_p, sheath), ppk
        contact = float(w[np.abs(d) <= 0.3].sum() / w.sum()) * area
        # a post most of the way in through a hole into a hollow is held like a pin in its hole: inside the hollow
        # it touches little, so a large part's share of contact is not asked of it; nor of a handle through a fist
        grip = (_grip_check(pair, R, t, parent_field if kind == "ring-shaft" else (lambda q: child_field((q - t) @ R)))
                if kind in GRIPS else None)
        held = np.inf if sheath >= JOINT.sheathed or (grip and grip["through"]) else area
        # two pieces of one long part keyed end to end, continuing each other, bear on their end faces: only
        # contact away from the key (not its walls) shows the faces meet, and only that contact backs the joint
        need, tip = None, None
        if (id(pair) in tip_pairs and min(conf_c, conf_p) >= JOINT.tip_lined
                and abs(float((R @ child_long) @ parent_long)) >= JOINT.tip_align):
            end_faces = _end_faces(cf, pts, w, np.abs(d) <= 0.3) * area
            if end_faces >= JOINT.tip_support_mm2:
                need = JOINT.tip_support_mm2
            # what the support check read: the end-face contact and the contact then asked for
            tip = {"end_face_mm2": round(float(end_faces), 1), "support_need_mm2": need}
        ev = {"kind": kind, "fill_child_pocket": round(fill_c, 3), "fill_parent_pocket": round(fill_p, 3),
              "lined_child_pocket": round(conf_c, 3), "lined_parent_pocket": round(conf_p, 3),
              "contact_mm2": round(contact, 1), "penetrating": round(pen, 4),
              "spin_deg": int(round(np.degrees(th))) % 360, "slide_mm": round(float(s), 2),
              "sites": [cfeat[id(cf)], pfeat[id(pf)]]}
        if grip is not None:                     # what the hold check read
            ev["grip"] = {**grip, "held_as_pin": bool(grip["through"])}
        if tip is not None:
            ev["tip"] = tip
        if neck is not None:   # which branch supplied the lining: the surface's or the sheath's
            ev["neck"] = {"radius_mm": round(float(neck.radius), 2), "surface_lined": [round(raw_c, 3), round(raw_p, 3)],
                          "sheathed": round(sheath, 3), "held_as_pin": bool(sheath >= JOINT.sheathed)}
        return joint_score(conf_c, conf_p, contact, pen, held, need), R, t, ev

    cfeat = {id(f): f"{'pocket' if isinstance(f, Port) else 'peg'}{k}" for k, f in
             enumerate(list(child.ports) + list(child.pegs))}
    cfeat.update({id(f): f"{'ring' if isinstance(f, Port) else 'shaft'}{k}" for k, f in
                  enumerate(list(child.rings) + list(child.shafts))})
    pfeat = {id(f): f"{'pocket' if isinstance(f, Port) else 'peg'}{k}" for k, f in
             enumerate(list(parent.ports) + list(parent.pegs))}
    pfeat.update({id(f): f"{'ring' if isinstance(f, Port) else 'shaft'}{k}" for k, f in
                  enumerate(list(parent.rings) + list(parent.shafts))})
    jobs = [(k, np.radians(th), s) for k, pair in enumerate(pairs) for th in range(0, 360, JOINT.coarse_spin)
            for s in np.arange(pair[5][0], pair[5][-1] + 1e-9, JOINT.coarse_slide)]
    # the coarse grid also keeps settings with more interpenetration than a joint may have, as scouting seeds:
    # feature axes are estimates, and a snug joint read some degrees off its true axis bites into its walls until
    # the refinement below seats it
    clock("samples")
    batches = [jobs[i:i + COARSE_BATCH] for i in range(0, len(jobs), COARSE_BATCH)]
    rough = [(j, r) for j, r in zip(jobs, (r for rs in pmap(lambda b: evaluate_batch(b, coarse, True), batches)
                                            for r in rs)) if r]
    clock("coarse", len(jobs))
    rough.sort(key=lambda x: -x[1][0])
    biting = [x for x in rough if x[1][3] is None]
    rough = [x for x in rough if x[1][3] is not None]
    # the best coarse settings overall, plus the best of every feature pairing that shows a plausible joint:
    # a strong pairing must not crowd out the other sites a multi-connector part may need
    seeds = [j for j, _ in rough[:JOINT.coarse_keep]]
    best_of: dict = {}
    for j, r in rough:
        if j[0] not in best_of and r[0] > JOINT.coarse_pair_min:
            best_of[j[0]] = j
    seeds += [j for j in best_of.values() if j not in seeds]
    fine = [(k, th + np.radians(dth), s + ds) for k, th, s in seeds
            for dth in range(-JOINT.coarse_spin // 2, JOINT.coarse_spin // 2 + 1, 2) for ds in np.arange(-0.5, 0.51, 0.25)]
    batches = [fine[i:i + FINE_BATCH] for i in range(0, len(fine), FINE_BATCH)]
    graded = [(j, r) for j, r in zip(fine, (r for rs in pmap(lambda b: evaluate_batch(b, full, blocks=True), batches)
                                            for r in rs)) if r]
    clock("fine", len(fine))
    graded.sort(key=lambda x: -x[1][0])
    # refinement in all six degrees of freedom (``seat_pose``), which corrects the axis estimates the spin and
    # slide search took as exact. Scouting first: several spins of every feature pairing, from the coarse grid as
    # well as the fine one (a pairing whose axes are a few tens of degrees off scores too low there to reach the
    # fine grid, yet seats once refined), seated on a light sample; then the best few of each pairing again on
    # the full sample
    picks = []
    for source, per in ((graded, JOINT.refine_per_pair), (rough, JOINT.scout_per_pair), (biting, JOINT.scout_per_pair)):
        taken: dict = {}
        for j, r in source:
            mine = taken.setdefault(j[0], [])
            if len(mine) < per and all(abs((j[1] - o + np.pi) % (2 * np.pi) - np.pi) >= np.radians(2 * JOINT.coarse_spin)
                                       for o in mine):
                mine.append(j[1])
                picks.append((j, r[1], r[2]))
    light = boundary_samples(child.mesh, child.cutters, JOINT.scout_samples, seed=13)
    lined = boundary_samples(child.mesh, child.cutters, JOINT.refine_samples, seed=17)
    c = child.mesh.bounds.mean(0)

    def seated(job, sample, bands, steps, judged):
        (k, th, s), R, t = job
        R2, t2 = seat_pose(sample, parent_field, R, t, bands, steps)
        r = judge(pairs[k], R2, t2, judged, th, s)
        if r is not None and r[3] is not None:
            r[3]["seated"] = at = _leash(pairs[k], R2, t2)
            if not at["at_connector"]:
                # seated somewhere else on the parent: the pose and its measured evidence stand, but it holds
                # neither of the connectors it was seeded at, so it cannot take them from another joint
                r[3]["sites"] = [None, None]
        return None if r is None else (job, R2, t2, r)
    scouts = [x for x in pmap(lambda jb: seated(jb, light, JOINT.scout_bands, JOINT.scout_steps, coarse), picks) if x]
    clock("scouting", len(picks))
    scouts.sort(key=lambda x: -x[3][0])
    final, taken = [], {}
    for job, R2, t2, r in scouts:
        mine = taken.setdefault(job[0][0], [])
        if len(mine) < JOINT.refine_per_pair and not any(np.linalg.norm((R2 - Ro) @ c + t2 - to) < 1.0 for Ro, to in mine):
            mine.append((R2, t2))
            final.append((job, R2, t2))

    def polished(item):
        job, R1, t1 = item
        x = seated((job[0], R1, t1), lined, EVID.seat_bands[-2:], EVID.seat_steps, full)
        if x is None:
            return None
        _, R2, t2, r = x
        R, t = job[1], job[2]
        turned = np.degrees(np.arccos(np.clip((np.trace(R2 @ R.T) - 1) / 2, -1, 1)))
        r[3]["refined"] = {"moved_mm": round(float(np.linalg.norm((R2 - R) @ c + t2 - t)), 2),
                           "turned_deg": round(float(turned), 1)}
        return r
    res = [r for j, r in graded]
    res += [r for r in pmap(polished, final) if r is not None]
    clock("polish", len(final))
    res.sort(key=lambda r: -r[0])
    out: list[Candidate] = []
    per_sites: dict = {}
    for sc, R, t, ev in res:
        # distinct: another pose differs by > 10 degrees or > 1.5 mm at the child's centre
        if any(np.linalg.norm((R @ c + t) - (o.R @ c + o.t)) < 1.5 and
               np.degrees(np.arccos(np.clip((np.trace(R.T @ o.R) - 1) / 2, -1, 1))) < 10 for o in out):
            continue
        # alternatives per connector pairing: a site taken by one joint must leave the others to choose from
        sites = tuple(ev["sites"])
        if per_sites.get(sites, 0) >= EVID.mate_keep_per_sites:
            continue
        per_sites[sites] = per_sites.get(sites, 0) + 1
        out.append(Candidate(child.oid, parent.oid, R, t, "joint", ev, sc))
        if len(out) == JOINT.mate_keep:
            break
    return out


class _Stages:
    """Seconds and settings tried per stage of ``mate``, accumulated into a caller's dict (nothing without one)."""
    def __init__(self, into: Optional[dict]):
        self.into, self.t = into, time.time()

    def __call__(self, stage: str, tried: int = 0):
        if self.into is not None:
            now = time.time()
            s, k = self.into.get(stage, (0.0, 0))
            self.into[stage] = (s + now - self.t, k + tried)
            self.t = now


def stage_report(seconds: dict) -> str:
    """``mate`` stage times for a progress line: seconds, and settings tried where a stage tries them."""
    return ", ".join(f"{k} {s:.0f}s" + (f" ({n} tried)" if n else "") for k, (s, n) in seconds.items())


def open_ports(node: Node, others_field) -> list[Port]:
    """The pockets of a placed part that nothing fills yet: where a free part can still attach."""
    return [p for p in node.ports if float((others_field(p.points) < 0).mean()) <= FEAT.open_max_fill]


@dataclass
class Peg:
    """A protrusion of a part (a wrist stub, a pin, a key): what goes into another part's pocket."""
    centre: np.ndarray        # centroid of the protruding material
    axis: np.ndarray          # from its base on the part towards its tip
    base: np.ndarray          # centre of where it leaves the part
    length: float             # base to tip along the axis
    radius: float             # equivalent radius of its cross-section
    volume: float
    points: np.ndarray        # voxel centres of the protruding material
    tube: bool = False        # read as a tube: ``radius`` is its outside, what it plugs into is that wide


def pegs(mesh: Mesh, field=None, min_volume: float = 3.0) -> list[Peg]:
    """Protrusions found by morphological opening (the dual of how pockets are found by closing): material that an
    erosion and dilation by a ball of radius r removes is thinner than 2r and sticks out of the body. A whole part
    thinner than that (a pin) is one peg along its long axis."""
    from scipy import ndimage
    from ..mesh.sdf import SDF, edt
    from .recess import _fingerprint
    key = ("pegs", params_key("features"), _fingerprint(mesh), getattr(field, "cut_key", ()), min_volume)
    if (got := _FEATURES.get(key)) is not None:
        return got
    f = field or SDF(mesh, voxel=_voxel(mesh))
    solid = f.field < 0
    vox = f.voxel
    if not solid.any():                          # an open mesh has an unsigned field: no material to read pegs from
        _FEATURES[key] = []
        return []
    grid = lambda idx: f.lo + idx * vox  # noqa: E731
    depth = edt(solid) * vox
    out: list[Peg] = []
    for r in FEAT.peg_radii:
        core = depth > r
        if not core.any():                       # the whole part is thinner than 2r: it may be a pin itself
            idx = np.argwhere(solid)
            pts = grid(idx)
            c = pts.mean(0)
            vt = np.linalg.svd(pts - c, full_matrices=False)[2]
            ax = vt[0]
            h = (pts - c) @ ax
            w1, w2 = float(np.ptp((pts - c) @ vt[1])), float(np.ptp((pts - c) @ vt[2]))
            if float(np.ptp(h)) < FEAT.pin_elongation * w1 or w1 > FEAT.pin_section * max(w2, vox):
                continue                         # a plate or blade, not a pin (long, with a compact section)
            span = float(h.max() - h.min())
            rad = float(np.sqrt(len(pts) * vox ** 3 / (np.pi * max(span, vox))))
            if not any(np.linalg.norm(o.centre - c) < 1.0 for o in out):
                for d in (ax, -ax):              # the axis sign is arbitrary: either end may be the one that enters
                    out.append(Peg(c, d, c - d * span / 2, span, rad, len(pts) * vox ** 3, pts))
            continue
        opened = edt(~core) * vox <= r
        lab, n = ndimage.label(solid & ~opened)
        if not n:
            continue
        sizes = np.bincount(lab.ravel())
        base_zone = ndimage.binary_dilation(opened)
        for k in np.flatnonzero(sizes * vox ** 3 >= min_volume):
            if k == 0:
                continue
            sel = lab == k
            pts = grid(np.argwhere(sel))
            bidx = np.argwhere(sel & base_zone)
            if not len(bidx):
                continue
            base = grid(bidx).mean(0)
            c = pts.mean(0)
            ax = c - base
            if np.linalg.norm(ax) < 1e-6:
                continue
            ax = ax / np.linalg.norm(ax)
            length = float(((pts - base) @ ax).max())
            if length < 1.0:
                continue                         # a rim or a ridge, not something that plugs in
            vol = len(pts) * vox ** 3
            rad = float(np.sqrt(vol / (np.pi * length)))
            off = np.linalg.norm((pts - c) - np.outer((pts - c) @ ax, ax), axis=1)
            inner, outer = np.percentile(off, [5, 95])
            tube = bool(inner > FEAT.tube_bore * outer and inner > 2 * vox
                        and length >= min(FEAT.tube_length * outer, FEAT.tube_min_length))
            if tube:
                rad = float(outer + vox / 2)     # a tube: what it plugs into is as wide as its outside, not its wall
            p = Peg(c, ax, base, length, rad, vol, pts, tube)
            if not any(np.linalg.norm(o.centre - p.centre) < 1.0 and o.axis @ p.axis > 0.8 for o in out):
                out.append(p)
    _FEATURES[key] = out
    return out


# ---------------------------------------------------------------------------------------------------------------
# Grips: a handle through a fist
# ---------------------------------------------------------------------------------------------------------------

GRIPS = ("shaft-ring", "ring-shaft")


def _directions(n: int) -> np.ndarray:
    """``n`` directions spread evenly over the upper half of the sphere (a line of sight either way)."""
    i = np.arange(2 * n) + 0.5
    phi, th = np.arccos(1 - i / n), np.pi * (1 + 5 ** 0.5) * i
    u = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)
    return u[u[:, 2] >= 0][:n]


def _piece_cuts(mesh: Mesh, cutters: list) -> list:
    """(piece, the cutters whose box meets its box) for each connected piece of an object."""
    out = []
    for piece in _split(mesh):
        lo, hi = piece.bounds
        out.append((piece, [c for c in cutters if np.all(c.bounds[1] >= lo) and np.all(c.bounds[0] <= hi)]))
    return out


def _piece_fields(mesh: Mesh, cutters: list) -> list:
    """(piece, its feature field with its cutters subtracted, those cutters) for each connected piece of an object,
    each at its own feature resolution (a small hole on one of far-apart pieces is not lost to the whole's grid)."""
    from ..mesh.sdf import SDF
    from .recess import _fingerprint
    out = []
    for piece, cuts in _piece_cuts(mesh, cutters):
        f = SDF(piece, voxel=max(_voxel(piece), float(piece.extents.max()) / FEATURE_CELLS))
        if cuts:
            f = _CutField(f, SDF(Mesh.concatenate(cuts), voxel=f.voxel),
                          ("cut",) + tuple(_fingerprint(c) for c in cuts))
        out.append((piece, f, cuts))
    return out


def rings(mesh: Mesh, cutters: list = ()) -> list[Port]:
    """See-through holes of a part: views in which its silhouette has a hole RING_RADII wide (fingers curled round
    to the thumb), each placed along its line of sight where material wraps round it, as a short channel whose
    walls a shaft through it lines. A ring's radius is the clearance at its centre; per hole, the view with the
    largest opening (looking along the channel) is kept. Piece by piece, its cutters subtracted (a bore modelled
    as a negative volume is a hole)."""
    from scipy import ndimage
    from .recess import _fingerprint
    key = ("rings", params_key("features"), _fingerprint(mesh)) + tuple(_fingerprint(c) for c in cutters)
    if (got := _FEATURES.get(key)) is not None:
        return got
    out: list = []
    for piece, f, cuts in (_piece_fields(mesh, list(cutters)) if len(mesh.faces) else []):
        vox = f.voxel
        if not f.closed:
            continue
        idx = np.argwhere(np.abs(f.field) <= vox)
        if not len(idx):
            continue
        shell = f.lo + idx * vox                         # the surface: its outline is the solid's
        surf = boundary_samples(piece, cuts, 40000, seed=3)[0]
        ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        found = []
        for u in _directions(FEAT.ring_directions):
            e1 = np.cross(u, [1.0, 0, 0] if abs(u[0]) < 0.9 else [0, 1.0, 0])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(u, e1)
            q = np.stack([shell @ e1, shell @ e2], 1)
            lo = q.min(0) - 2 * vox
            ij = np.floor((q - lo) / vox).astype(int)
            sil = np.zeros(ij.max(0) + 3, bool)
            sil[ij[:, 0], ij[:, 1]] = True
            sil = ndimage.binary_closing(sil)
            lab, n = ndimage.label(ndimage.binary_fill_holes(sil) & ~sil)
            if not n:
                continue
            area = np.bincount(lab.ravel())[1:] * vox * vox
            for k in np.flatnonzero((area >= np.pi * FEAT.ring_radii[0] ** 2) & (area <= np.pi * FEAT.ring_radii[1] ** 2)):
                c2 = (np.argwhere(lab == k + 1).mean(0) + 0.5) * vox + lo
                found.append((float(area[k]), c2[0] * e1 + c2[1] * e2, u, e1, e2))
        found.sort(key=lambda x: -x[0])
        own = pegs(piece, f)                             # this piece's own posts: a tube's bore is not a ring
        mine: list = []
        for area, c, u, e1, e2 in found:
            r = float(np.sqrt(area / np.pi))
            depth = shell @ u                            # the line of sight through the hole, across the part
            line = c + np.outer(np.arange(depth.min(), depth.max() + vox, vox), u)
            circle = (np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2) * (r + 1.5)
            wrap = (f((line[:, None, :] + circle[None]).reshape(-1, 3)) < 0).reshape(len(line), -1).mean(1)
            j = int(np.argmax(wrap))
            if wrap[j] < FEAT.ring_wrap:
                continue
            at = line[j]
            clear = float(f(at[None])[0])
            # one hole, however many views see it: a narrower or slanted view of a hole already kept has its centre
            # in that hole, or its line of sight runs down that hole's channel
            if clear <= 0 or any(_bore(at, u, g) for g in own) or any(np.linalg.norm(at - o.centre) < clear + o.radius or (
                    abs(float(u @ o.axis)) > 0.9
                    and np.linalg.norm((at - o.centre) - ((at - o.centre) @ o.axis) * o.axis) < clear + o.radius)
                    for o in mine):
                continue
            rel = surf - at
            h = rel @ u
            off = np.linalg.norm(rel - np.outer(h, u), axis=1)
            wall = surf[(np.abs(h) <= FEAT.ring_depth / 2) & (off <= clear + 1.2)]
            pts = at + np.outer(np.arange(-FEAT.ring_depth / 2, FEAT.ring_depth / 2 + 1e-9, vox), u)
            mine.append(Port(at, at, u, clear, FEAT.ring_depth, np.pi * clear ** 2 * FEAT.ring_depth, pts, wall))
            if len(mine) == FEAT.ring_max:
                break
        out += mine
    _FEATURES[key] = out
    return out


def shafts(mesh: Mesh, cutters: list = ()) -> list[Peg]:
    """Round stretches of a long part: SHAFT_WINDOW long windows every SHAFT_STEP along its long axis whose surface
    lies about one radius from it (a handle; not a blade or a head), runs of them of about one radius joined into
    one stretch, each as a peg either way along the axis. Piece by piece, its cutters subtracted."""
    from .recess import _fingerprint
    key = ("shafts", params_key("features"), _fingerprint(mesh)) + tuple(_fingerprint(c) for c in cutters)
    if (got := _FEATURES.get(key)) is not None:
        return got
    out: list = []
    for piece, cuts in (_piece_cuts(mesh, list(cutters)) if len(mesh.faces) else []):
        pts, wts = boundary_samples(piece, cuts, 30000, seed=5)
        if not len(pts) or wts.sum() <= 0:              # the cutters took the whole piece
            continue
        if cuts:                                         # the axis and span of what the cutters leave
            mid = (pts * wts[:, None]).sum(0) / wts.sum()
            rel = pts - mid
            a = np.linalg.eigh((rel * wts[:, None]).T @ rel)[1][:, -1]
            lo, hi = float((pts @ a).min()), float((pts @ a).max())
        else:
            a, lo, hi = _long_axis(piece)
        t = pts @ a
        windows = []                                     # (start, radius, samples) of each round window
        for s0 in np.arange(lo, hi - FEAT.shaft_window + 1e-9, FEAT.shaft_step):
            q = pts[(t >= s0) & (t < s0 + FEAT.shaft_window)]
            if len(q) < 30:
                continue
            mid = q.mean(0)
            rel = q - mid
            off = np.linalg.norm(rel - np.outer(rel @ a, a), axis=1)
            r = float(np.median(off))
            p10, p90 = np.percentile(off, [10, 90])
            if (r > FEAT.ring_radii[1] * FEAT.grip_fit[1] or p10 < (1 - FEAT.shaft_round) * r or p90 > (1 + FEAT.shaft_round) * r
                    or hi - lo < FEAT.shaft_elongation * 2 * r):
                continue
            windows.append((float(s0), r, q))
        runs: list = []
        for w in windows:                                # consecutive windows of about one radius: one stretch
            run = runs[-1] if runs else None
            if (run is not None and w[0] - run[-1][0] <= FEAT.shaft_step + 1e-6
                    and abs(w[1] - np.median([x[1] for x in run])) <= FEAT.shaft_taper * np.median([x[1] for x in run])):
                run.append(w)
            else:
                runs.append([w])
        for run in runs:
            q = np.concatenate([x[2] for x in run])
            r = float(np.median([x[1] for x in run]))
            length = run[-1][0] - run[0][0] + FEAT.shaft_window
            # the stretch's axis line through its windows' samples, its centre half way along it
            c0 = q.mean(0)
            mid = c0 + a * ((run[0][0] + run[-1][0] + FEAT.shaft_window) / 2 - float(c0 @ a))
            for d in (a, -a):
                out.append(Peg(mid, d, mid - d * length / 2, length, r, np.pi * r * r * length, q))
    _FEATURES[key] = out
    return out


def _bore(at: np.ndarray, u: np.ndarray, g) -> bool:
    """Whether a hole seen at ``at`` along ``u`` is the bore of a peg of the same piece (a tube post seen through):
    on the peg's axis line, anywhere along it (the bore may run on through the part the post stands on). What
    plugs into a tube is found by the tube, not by a shaft passing through it."""
    rel = at - g.centre
    along = float(rel @ g.axis)
    return float(np.linalg.norm(rel - along * g.axis)) < g.radius and abs(float(u @ g.axis)) > 0.9


def _grip_slide(shaft) -> np.ndarray:
    """Slides of a shaft stretch through a ring: anywhere along it, and a little past each end of its windows."""
    half = max(0.0, (shaft.length - FEAT.shaft_window) / 2) + JOINT.grip_slide_mm
    return np.arange(-half, half + 1e-9, 0.5)


def _through(pair, R: np.ndarray, t: np.ndarray, shaft_field) -> bool:
    return _grip_check(pair, R, t, shaft_field)["through"]


def _grip_check(pair, R: np.ndarray, t: np.ndarray, shaft_field) -> dict:
    """Whether a grip's shaft, as posed, still passes through its ring: the ring's centre within its opening of the
    shaft's axis, the shaft reaching past both ends of the ring's channel, and the ring's own walls (its actual
    surface round the channel, wider than its narrowest point) no deeper in the shaft's part than GRIP_CLEAR_MM
    but on GRIP_BITE of them (a fist grips a printed handle a little tight). Seating may draw a handle out of the
    fist, push it sideways into the fingers or tilt it across the channel; a shaft wider than the opening cuts
    the walls all round. ``shaft_field`` is the signed distance of the shaft's part, read in the ring's frame.
    Returns what was read: {"through", "failed" (the first check that failed: "outside" the
    shaft's ends or opening, or "no_wall"), "wall_samples", "wall_bite" (the share of them deeper than
    GRIP_CLEAR_MM)}."""
    kind, ca, cax, pa, pax = pair[:5]
    ring, shaft = (pair[9], pair[8]) if kind == "shaft-ring" else (pair[8], pair[9])
    if kind == "shaft-ring":                     # the child's shaft, posed, against the parent's ring
        c, a, r, u, wall = R @ shaft.centre + t, R @ shaft.axis, ring.centre, ring.axis, ring.wall
    else:                                        # the child's ring, posed, against the parent's shaft
        c, a, r, u = shaft.centre, shaft.axis, R @ ring.centre + t, R @ ring.axis
        wall = None if ring.wall is None else ring.wall @ R.T + t
    for k, e in enumerate((r - u * ring.depth / 2, r, r + u * ring.depth / 2)):   # the channel's ends and centre
        q = e - c
        along = float(q @ a)
        if abs(along) > shaft.length / 2 or (k == 1 and float(np.linalg.norm(q - along * a)) > ring.radius):
            return {"through": False, "failed": "outside", "wall_samples": 0, "wall_bite": None}
    if wall is None or not len(wall):
        return {"through": False, "failed": "no_wall", "wall_samples": 0, "wall_bite": None}
    bite = float((np.asarray(shaft_field(wall)) < -JOINT.grip_clear_mm).mean())
    return {"through": bite <= JOINT.grip_bite, "failed": None if bite <= JOINT.grip_bite else "wall_bite",
            "wall_samples": int(len(wall)), "wall_bite": round(bite, 4)}


def _grip_pairs(child: Node, parent: Node) -> list[tuple]:
    """A shaft of one part through a ring of the other, either way round, closest in size first."""
    out = []
    for a in child.shafts:
        for b in parent.rings:
            if FEAT.grip_fit[0] <= a.radius / b.radius <= FEAT.grip_fit[1]:
                out.append(("shaft-ring", a.centre, a.axis, b.centre, b.axis, _grip_slide(a), None, b, a, b))
    for a in child.rings:
        for b in parent.shafts:
            if FEAT.grip_fit[0] <= b.radius / a.radius <= FEAT.grip_fit[1]:
                out.append(("ring-shaft", a.centre, a.axis, b.centre, b.axis, _grip_slide(b), a, None, a, b))
    out.sort(key=lambda pair: abs(np.log(pair[8].radius / pair[9].radius)))
    return out[:JOINT.grip_pairings]


# ---------------------------------------------------------------------------------------------------------------
# Evidence and selection
# ---------------------------------------------------------------------------------------------------------------

TIERS = {"saved": 1, "joint": 2, "cut": 2, "bridge": 3, "contact": 4}     # structure (twins) raises a joint's score


def evidence(child: Node, parent: Node, R: np.ndarray, t: np.ndarray, child_field, parent_field,
             sample: tuple) -> dict:
    """The same measures for every candidate, whatever proposed it: the best-filled and best-lined pocket of each
    part by the other, contact area between the two, and interpenetration (scored like the joint search).
    ``sample``: the child's material boundary samples and the area each stands for (``boundary_samples``)."""
    pts, w = sample
    d = parent_field(pts @ R.T + t)
    pen = float(w[d < -EVID.collide_depth].sum() / w.sum())
    fill_c = max([float((parent_field(p.points @ R.T + t) < 0).mean()) for p in child.ports] or [0.0])
    fill_p = max([float((child_field((p.points - t) @ R) < 0).mean()) for p in parent.ports] or [0.0])
    conf_c = max([_conformity(p, lambda q: parent_field(q @ R.T + t)) for p in child.ports] or [0.0])
    conf_p = max([_conformity(p, lambda q: child_field((q - t) @ R)) for p in parent.ports] or [0.0])
    contact = float(w[np.abs(d) <= 0.3].sum())      # the material area in contact, cavity walls included
    return {"fill_child_pocket": round(fill_c, 3), "fill_parent_pocket": round(fill_p, 3),
            "lined_child_pocket": round(conf_c, 3), "lined_parent_pocket": round(conf_p, 3),
            "contact_mm2": round(contact, 1), "penetrating": round(pen, 4),
            "score": round(joint_score(conf_c, conf_p, contact, pen, float(w.sum())), 4)}


def _weighted(sample) -> tuple:
    """(points, area each stands for) from ``boundary_samples``; bare points stand for equal shares."""
    if isinstance(sample, tuple):
        return sample
    return sample, np.ones(len(sample))


def _posed(sample, M: np.ndarray) -> tuple:
    pts, w = _weighted(sample)
    return pts @ M[:3, :3].T + M[:3, 3], w


def _collides(pts_world, placed_fields: list, labels: list | None = None, depth: float = None,
              seats: bool = False) -> tuple:
    """Share of the part's material surface (area-weighted: ``(points, weights)``) deeper than ``depth``
    (COLLIDE_DEPTH) inside any placed part (fields with their poses). Returns (collides, worst share[, label of the
    part with the worst share]). ``seats``: a part seated against another (broad contact, a shallow press: see
    SEAT_OVERLAP) is not in it; two chains of attachments that meet again there (a sock reached through the pants
    pressed into the shoe on the base) close with that much play."""
    depth = EVID.collide_depth if depth is None else depth
    pts_world, wt = _weighted(pts_world)
    return _verdict([_share(pts_world, wt, field, M, depth, seats) for field, M in placed_fields], labels)


def _share(pts_world: np.ndarray, wt: np.ndarray, field, M: np.ndarray, depth: float, seats: bool) -> float:
    """``_collides`` against one placed part (``field`` posed by ``M``): the share of the part's surface deeper than
    ``depth`` inside it (0 when seated against it). Points nowhere near its material (``_material_box``) read no
    depth: when none is near, the field is not read."""
    local = (pts_world - M[:3, 3]) @ M[:3, :3]                # world -> that part's node frame
    if depth >= 0 and not _near_material(local, field):
        return 0.0
    d = field(local)
    share = float(wt[d < -depth].sum() / wt.sum())
    if (seats and share > TREE.collide_share and float(wt[d < -EVID.audit_depth].sum() / wt.sum()) <= TREE.collide_share
            and share <= TREE.seat_overlap * float(wt[np.abs(d) < TREE.seat_touch_mm].sum() / wt.sum())):
        share = 0.0
    return share


def inner_samples(field, sample, seed: int = 0) -> np.ndarray:
    """Points of a part's volume (its node frame) deeper than AUDIT_DEPTH inside its own material, drawn
    uniformly over its surface samples' box INNER_TRIES at a time until INNER_KEEP are found, or INNER_MIN after
    INNER_ROUNDS draws (a thin diagonal rod fills little of its box). None for a part with fewer: too thin, or
    too sparse in its box, for a share of its volume to be read."""
    pts, _ = _weighted(sample)
    rng, found, n = np.random.default_rng(seed), [], 0
    for _ in range(TREE.inner_rounds):
        q = rng.uniform(pts.min(0), pts.max(0), (TREE.inner_tries, 3))
        found.append(q[field(q) < -EVID.audit_depth])
        n += len(found[-1])
        if n >= TREE.inner_keep:
            break
    if n < TREE.inner_min:
        return None
    return np.concatenate(found)[:TREE.inner_keep]


def _inner_share(inner, M: np.ndarray, field, Mk: np.ndarray, depth: float = None) -> float:
    """The share of ``inner`` (``inner_samples`` of a part posed by ``M``) deeper than ``depth`` (COLLIDE_DEPTH)
    inside the part whose ``field`` is posed by ``Mk``: two parts sharing volume, which their surfaces need not show
    (a press-fit pin bites its pocket by PLUG_BITE, a cut's pieces overlap their seam by AUDIT_DEPTH, both short of
    ``inner``). A caller that lets the surface go deeper (a cut's or joint's own pair) passes the same depth."""
    if inner is None:
        return 0.0
    depth = EVID.collide_depth if depth is None else depth
    local = (inner @ M[:3, :3].T + M[:3, 3] - Mk[:3, 3]) @ Mk[:3, :3]
    if not _near_material(local, field):
        return 0.0
    return float((field(local) < -depth).mean())


def _inner_of(o, fields: dict, samples: dict, cache: dict):
    """``inner_samples`` of part ``o``, drawn once per ``cache`` (a part too thin or sparse for them, None, too)."""
    if o not in cache:
        cache[o] = inner_samples(fields[o], samples[o], seed=o)
    return cache[o]


def _sinks(o, M: np.ndarray, placed: list, fields: dict, samples: dict, cache: dict, depth: float = None) -> bool:
    """Whether more than COLLIDE_SHARE of part ``o``'s volume posed by ``M`` lies deeper than ``depth`` inside any of
    ``placed`` [(part, pose)] (``_inner_share``): the volume check beside a surface-only ``_collides``."""
    inner = _inner_of(o, fields, samples, cache)
    return inner is not None and any(_inner_share(inner, M, fields[k], Mk, depth) > TREE.collide_share
                                     for k, Mk in placed)


def _verdict(shares: list, labels: list | None) -> tuple:
    """``_collides``' result from the share inside each placed part (``labels`` names them)."""
    worst, who = 0.0, None
    for k, share in enumerate(shares):
        if share > worst:
            worst, who = share, (labels[k] if labels else None)
    return (worst > TREE.collide_share, worst) if labels is None else (worst > TREE.collide_share, worst, who)


_BOXES = weakref.WeakKeyDictionary()


def _material_box(field) -> Optional[tuple]:
    """(lo, hi) in the field's own frame outside which ``field`` reads no negative value: the box of its grid's
    nodes inside the material, widened by the voxel its linear interpolation reaches past them and a voxel more
    (for rounding). None when it is not known: not a grid, or a box within a voxel of the grid's edge (where reads
    outside the grid begin). A part's material is inside its solid's (``_CutField``)."""
    from ..mesh.sdf import SDF
    if isinstance(field, _CutField):
        field = field.solid
    if not isinstance(field, SDF):
        return None
    if field not in _BOXES:
        inside = field.field < 0
        at = [np.flatnonzero(inside.any(axis=tuple(j for j in range(3) if j != i))) for i in range(3)]
        if not len(at[0]):
            box = (np.full(3, np.inf), np.full(3, -np.inf))       # nowhere: no point is near
        else:
            box = (field.lo + (np.array([a[0] for a in at]) - 2) * field.voxel,
                   field.lo + (np.array([a[-1] for a in at]) + 2) * field.voxel)
            if (box[0] <= field.lo + field.voxel).any() or (box[1] >= field.hi - field.voxel).any():
                box = None
        _BOXES[field] = box
    return _BOXES[field]


def _near_material(local: np.ndarray, field) -> bool:
    """Whether any of ``local`` (points in the field's frame) may read a negative value (``_material_box``)."""
    box = _material_box(field)
    return box is None or bool(np.all((local >= box[0]) & (local <= box[1]), axis=1).any())


def _inverse(M: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = M[:3, :3].T
    out[:3, 3] = -M[:3, :3].T @ M[:3, 3]
    return out


def _named(n: int) -> float:
    """What a tree's names add to its score: NAME_WEIGHT per edge, capped at NAME_CAP edges either way."""
    return TREE.name_weight * max(-TREE.name_cap, min(TREE.name_cap, n))


def _as_edge(c) -> dict:
    return {"child": c.child, "parent": c.parent, "source": c.source, "score": c.score, "evidence": c.evidence}


AGREE_MEMO = 200_000      # pose comparisons ``agreeing`` keeps (about 80 MB) before starting over


def agreeing(poses: dict, edges: list, solid: list, used=frozenset(), root=(), flex=frozenset(),
             centres: Optional[dict] = None, memo: Optional[dict] = None) -> list[tuple]:
    """Pairs of placed parts the tree did not join whose poses reproduce one of their solid candidates (a joint
    scoring SOLID, a cut with a pocket or peg): a designed interface the arrangement brings together on its own,
    the best confirmation there is (two pegs of one part each in their pocket, a cut face covered by the part
    across it). Each pair counts once. A candidate on a connector site the tree already fills (``used``) is no
    interface left to bear out. With ``flex``, the chains: a flexible part and everything beyond it from ``root``
    moves when the chain hangs, so pairs involving those parts are never counted, and the count is the same
    before and after hanging. ``centres``: each part's centre in its own frame, where the two poses are compared
    (a part whose frame origin lies far from it would otherwise pass a turn that moves it well past AGREE_MM).
    ``memo``: a dict kept across calls on one set of candidates, so a candidate's two poses are compared once
    however many states pose them alike (emptied past AGREE_MEMO entries)."""
    joined = {frozenset((e["child"], e["parent"])) for e in edges}
    settled = set(poses)
    if flex:
        adj = {}
        for e in edges:
            adj.setdefault(e["child"], set()).add(e["parent"])
            adj.setdefault(e["parent"], set()).add(e["child"])
        settled, todo = {o for o in root if o in poses}, [o for o in root if o in poses]
        while todo:
            for o in adj.get(todo.pop(), ()):
                if o not in settled and o not in flex:
                    settled.add(o)
                    todo.append(o)
    out = set()
    for c in solid:
        pair = frozenset((c.child, c.parent))
        if c.child not in settled or c.parent not in settled or pair in joined or pair in out:
            continue
        if used and _sites_taken(c.child, c.parent, c.evidence) & used:
            continue
        if memo is None:
            agree = _poses_agree(c, poses[c.parent], poses[c.child], centres)
        else:
            key = (id(c), poses[c.parent].tobytes(), poses[c.child].tobytes())
            agree = memo.get(key)
            if agree is None:
                if len(memo) >= AGREE_MEMO:
                    memo.clear()
                agree = memo[key] = _poses_agree(c, poses[c.parent], poses[c.child], centres)
        if agree:
            out.add(pair)
    return sorted(tuple(sorted(p)) for p in out)


def _poses_agree(c, parent: np.ndarray, child: np.ndarray, centres: Optional[dict]) -> bool:
    """Whether ``child``'s pose is where candidate ``c`` puts it on ``parent``'s, within AGREE_MM at the part's
    centre and AGREE_DEG (``agreeing``)."""
    want = parent @ c.matrix()
    at = np.append(centres[c.child], 1.0) if centres and c.child in centres else np.array([0.0, 0, 0, 1])
    if float(np.linalg.norm((want @ at - child @ at)[:3])) > TREE.agree_mm:
        return False
    cos = (np.trace(want[:3, :3].T @ child[:3, :3]) - 1) / 2
    return bool(np.degrees(np.arccos(np.clip(cos, -1, 1))) <= TREE.agree_deg)


LAYOUT_SOURCES = ("joint", "cut")   # the evidence that can bear out a saved frame's layout (resting contact cannot)


def borne_layouts(groups: list, root, cands: dict, centres: dict, apart=frozenset()) -> list[Candidate]:
    """Saved frames the root left out whose layout two of their members' own evidence bears out. Each member of such
    a frame is posed in it already, so one rigid move places the whole frame; when a joint or cut of one member and
    a joint or cut of another, each onto a root part, move them the same way (within AGREE_MM at both parts' centres
    and AGREE_DEG), two unrelated interfaces agree with the frame's layout, which no coincidence does (a statue's
    wisps, one file split into pieces, each cut face set on the base where the file puts it). Every member then gets
    a ``saved`` candidate onto that root part at that move, scoring the two pieces of evidence together: the frame
    hangs whole, and a member with no evidence of its own goes where its file puts it, not on whatever weak joint
    it finds alone. One candidate per member and distinct move (the best-scoring pair that gives it: a move differs
    in place or in turn). Two witnesses that claim one connector site (a pocket, a peg, a cut face) are no two
    interfaces and bear nothing out. Every member's candidate takes both witnesses' connector sites (``taken``), and the
    witnesses' own candidates are tagged with the layout (``layouts``): the tree reserves those sites once for the
    layout, whichever of its edges or witnesses' own edges places it, and no other attachment may take them. A tree
    holds the layout only while both witnesses are placed by that move (``witnessed``). Parts ``apart`` (the pieces of
    a print layout, each set down on its own) are members of no frame."""
    rooted = set(root)
    out: list[Candidate] = []
    for g in groups:
        members = [o for o in g.members if o not in apart]
        if g.convention == "unanchored" or len(members) < 2 or rooted & set(members):
            continue
        moves = []                                  # (score, x, y): agreeing pairs, best first
        own = {o: [x for x in cands.get(o, []) if x.source in LAYOUT_SOURCES and x.parent in rooted
                   and not empty_plug(_as_edge(x))] for o in members}     # a peg that fills nothing witnesses nothing
        for i, a in enumerate(members):
            for b in members[i + 1:]:
                for x in own[a]:
                    for y in own[b]:
                        Mx, My = x.matrix(), y.matrix()
                        far = max(float(np.linalg.norm((Mx[:3, :3] - My[:3, :3]) @ centres[o] + Mx[:3, 3] - My[:3, 3]))
                                  for o in (a, b))
                        cos = (np.trace(Mx[:3, :3].T @ My[:3, :3]) - 1) / 2
                        if far > TREE.agree_mm or np.degrees(np.arccos(np.clip(cos, -1, 1))) > TREE.agree_deg:
                            continue
                        if _sites_taken(x.child, x.parent, x.evidence) & _sites_taken(y.child, y.parent, y.evidence):
                            continue                # one connector is no two interfaces
                        # their own evidence: a twin's structure bonus proves no layout
                        moves.append((own_score(_as_edge(x)) + own_score(_as_edge(y)), x, y))
        moves.sort(key=lambda m: -m[0])
        seen: list = []
        for score, x, y in moves:
            if any(float(np.linalg.norm(x.t - c.t)) <= TREE.agree_mm and _turn_between(x.R, c.R) <= TREE.agree_deg
                   for c in seen):
                continue                            # the same move, borne out by a weaker pair
            seen.append(x)
            ev = {"kind": "saved layout", "borne_out_by": [[x.child, x.parent, x.source, round(x.score, 3)],
                                                            [y.child, y.parent, y.source, round(y.score, 3)]],
                  "move": x.matrix().tolist()}
            key = f"layout{len(seen)}:{sorted(members)}"
            for z in (x, y):
                z.evidence["layouts"] = z.evidence.get("layouts", []) + [key]
            sites = _sites_taken(x.child, x.parent, x.evidence) | _sites_taken(y.child, y.parent, y.evidence)
            ev = {**ev, "layouts": [key], "taken": sorted([list(z) for z in sites])}
            out += [Candidate(o, x.parent, x.R, x.t, "saved", ev, score) for o in members]
    return out


def _layout_gain(cand: Candidate, laid, paid: dict) -> tuple[float, dict]:
    """What a tree gains by an edge, a saved layout's two witnesses counted once whichever edges carry them
    (``paid``: layout key -> (whether a layout edge has credited the pair, own score its witnesses' edges have
    credited)). A layout's first edge credits what its witnesses' own edges have not; its later edges add nothing
    (two interfaces are not worth more for a larger frame). A witness's own edge credits its own score, less what a
    layout edge already counted of it. Returns the gain and the new ``paid``."""
    if not laid:
        return cand.score, paid
    paid = dict(paid)
    if cand.evidence.get("kind") == "saved layout":
        gain = 0.0
        for k in laid:
            done, witnessed = paid.get(k, (False, 0.0))
            if not done:
                gain = max(gain, cand.score - witnessed)
                paid[k] = (True, witnessed)
        return max(0.0, gain), paid
    own = own_score(_as_edge(cand))
    counted = 0.0
    for k in laid:
        done, witnessed = paid.get(k, (False, 0.0))
        counted = max(counted, own if done else 0.0)
        paid[k] = (done, round(witnessed + own, 6))
    return cand.score - counted, paid


def rooted_score(st: dict) -> float:
    """A finished state's score from the edges that reach the root alone, in the order they were added, a saved
    layout's witnesses counted once (``_layout_gain``): a sub-assembly the tree left out is no part of it (the
    search ranks partial states on every edge, so that a sub-assembly can grow before it attaches)."""
    total, paid = 0.0, {}
    for e in st["edges"]:
        if not _reaches_root(e, st):
            continue
        ev = e.get("evidence") or {}
        gain, paid = _layout_gain(Candidate(e["child"], e["parent"], np.eye(3), np.zeros(3), e["source"], ev,
                                            e["score"]), ev.get("layouts", ()), paid)
        total += gain
    return total


def _turn_between(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(A.T @ B) - 1) / 2, -1, 1))))


def witnessed(edge: dict, placed: dict, centre) -> bool:
    """Whether a ``saved layout`` edge's two witnesses (the members whose own evidence bore the layout out) are both
    placed, in ``placed`` (the root unit's poses), by the layout's move: within AGREE_MM at each one's centre
    (``centre(o)``) and AGREE_DEG. Any other edge: True."""
    ev = edge.get("evidence") or {}
    if ev.get("kind") != "saved layout":
        return True
    M = np.array(ev["move"])
    for w, *_ in ev["borne_out_by"]:
        if w not in placed:
            return False
        P, c = placed[w], np.append(centre(w), 1.0)
        if float(np.linalg.norm((P @ c - M @ c)[:3])) > TREE.agree_mm or _turn_between(P[:3, :3], M[:3, :3]) > TREE.agree_deg:
            return False
    return True


def unwitnessed(edge: dict) -> bool:
    """A ``saved layout`` edge whose tree does not place both its witnesses by its move: no proof."""
    ev = edge.get("evidence") or {}
    return ev.get("kind") == "saved layout" and ev.get("witnessed") is False


def _solid_pairs(solid: list) -> tuple:
    ids = {o: i for i, o in enumerate(sorted({o for c in solid for o in (c.child, c.parent)}))}
    return ids, np.array([ids[c.child] for c in solid], int), np.array([ids[c.parent] for c in solid], int)


def borne_out(st: dict, solid: list, root=(), flex=frozenset(), centres=None, pairs=None, memo=None) -> int:
    """How many solid interfaces a partial state of the forest search bears out: on the root (``agreeing``) and
    within each unit not yet attached (rigid already, so they still hold once it attaches). A unit holding a chain
    is left out: it moves on hanging. Only candidates whose two parts share a unit are looked at, so every state of
    a step can be counted. ``pairs``: ``_solid_pairs(solid)``, when already built."""
    ids, sc, sp = pairs or _solid_pairs(solid)
    own = np.full(len(ids), -2)
    for o, k in st["owner"].items():
        if o in ids:
            own[ids[o]] = k
    same = (own[sc] == own[sp]) & (own[sc] != -2)
    if not same.any():
        return 0
    by_unit: dict = {}                          # each unit's candidates: agreeing reads no pair across units
    for i in np.flatnonzero(same):
        by_unit.setdefault(int(own[sc[i]]), []).append(solid[i])
    n = 0
    if -1 in by_unit:
        n = len(agreeing(st["units"][-1], [e for e in st["edges"] if _reaches_root(e, st)], by_unit[-1], st["used"],
                         root, flex, centres, memo))
    for k, u in st["units"].items():
        if k != -1 and k in by_unit and len(u) > 1 and not (flex & set(u)):
            n += len(agreeing(u, [e for e in st["edges"] if st["owner"].get(e["child"]) == k], by_unit[k],
                              st["used"], centres=centres, memo=memo))
    return n


def borne_bound(st: dict, pairs: tuple) -> int:
    """An upper bound on ``borne_out`` of a state, read without posing anything: the distinct pairs of parts that
    share a unit, that a solid candidate joins and that no edge of the state joins already (``agreeing`` counts each
    pair once at most and never a joined one). ``pairs``: ``_solid_pairs(solid)``."""
    ids, sc, sp = pairs
    own = np.full(len(ids), -2)
    for o, k in st["owner"].items():
        if o in ids:
            own[ids[o]] = k
    same = (own[sc] == own[sp]) & (own[sc] != -2)
    if not same.any():
        return 0
    found = set(zip(np.minimum(sc[same], sp[same]).tolist(), np.maximum(sc[same], sp[same]).tolist()))
    for e in st["edges"]:
        a, b = ids.get(e["child"]), ids.get(e["parent"])
        if a is not None and b is not None:
            found.discard((min(a, b), max(a, b)))
    return len(found)


def by_bonus(states: list, rank, bound, value) -> Iterator:
    """``states`` whose bonus ``value(s)`` is not zero, in the order of ``sorted(..., key=lambda s: -(rank(s) +
    value(s)))``, with ``value`` read lazily: ``bound(s)`` is a cheap upper bound on it, so a state is yielded once
    its total beats every bound not yet read, and the reading stops when the consumer does."""
    order = sorted(((-(rank(s) + b), i, s) for i, s in enumerate(states) for b in (bound(s),) if b), key=lambda t: t[:2])
    ready, at = [], 0
    while ready or at < len(order):
        if at < len(order) and (not ready or ready[0][0] >= order[at][0]):
            _, i, s = order[at]
            at += 1
            v = value(s)
            if v:
                heapq.heappush(ready, (-(rank(s) + v), i, s))
            continue
        yield heapq.heappop(ready)[2]


def select_tree(root: list[int], free: list[int], cands: dict, fields: dict, samples: dict, log=print,
                beam: int = None, flex: frozenset = frozenset(), kin=None) -> list[dict]:
    """Beam search over forests. A state is a set of units: the root (placed, its parts at their saved poses) and
    groups of free parts held together by joints, each with its members' poses in the unit's own frame. A move
    applies one candidate joint between parts of two different units: it either joins two free units into a
    sub-assembly or hangs a free unit from the root. Every move checks that no member of the moving unit lands
    inside a member of the other (the joint's own two parts excepted: their joint evidence already bounds that)
    and that no connector site takes two partners. Several alternative groupings are kept at each step, so an
    early strong pairing cannot shut out the arrangement the rest of the chain needs. Parts hanging beyond a
    flexible rod (``flex``) are not checked while their unit moves: ``hang`` settles them once it is placed.
    ``kin(child, parent)``: what the two parts' names say of each other (+1, 0, -1), weighed by ``_named``."""
    beam = TREE.forest_beam if beam is None else beam
    kin = kin or (lambda c, p: 0)
    R0 = -1                                                     # the root unit's key
    start = {"units": {R0: {o: np.eye(4) for o in root}, **{o: {o: np.eye(4)} for o in free}},
             "owner": {**{o: R0 for o in root}, **{o: o for o in free}},
             "edges": [], "score": 0.0, "used": frozenset(), "named": 0, "owned": {}, "paid": {}}
    rejected: dict = {}

    def reject(child_unit, cand, why, collides=None):
        rows = rejected.setdefault(tuple(sorted(child_unit)), [])
        if len(rows) < 40:
            rows.append({"member": cand.child, "parent": cand.parent, "source": cand.source,
                         "score": round(cand.score, 3), "sites": cand.evidence.get("sites"), "why": why,
                         **({"collides": list(collides)} if collides else {})})

    def attached(st):
        return len(st["units"][R0]) - len(root)

    def rank(st):
        return st["score"] + TREE.attach_weight * attached(st) + _named(st["named"])

    middles: dict = {}

    def middle(o):
        if o not in middles:
            middles[o] = _weighted(samples[o])[0].mean(0)
        return middles[o]

    def short(e, st):                               # short of proof, a layout's witnesses not in place included
        return not proven(e) or not witnessed(e, st["units"][R0], middle)

    def unproven(st):
        return sum(short(e, st) for e in st["edges"])

    states, finished = [start], []
    all_cands = [c for v in cands.values() for c in v]
    solid = [c for c in all_cands if c.source in ("joint", "cut") and proven(_as_edge(c))]
    centres = {o: _weighted(samples[o])[0].mean(0) for o in {c.child for c in solid} if o in samples}

    agree_memo: dict = {}                       # (candidate, its two poses) -> whether they agree

    def agrees(st):
        return agreeing(st["units"][R0], [e for e in st["edges"] if _reaches_root(e, st)], solid, st["used"], root,
                        flex, centres, agree_memo)

    pairs = _solid_pairs(solid)

    def agrees_anywhere(st):
        return borne_out(st, solid, root, flex, centres, pairs, agree_memo)
    shares: dict = {}
    inner: dict = {}

    def collides(o, M, placed, depth=None, seats=True):
        """``_collides`` of part ``o`` posed by ``M`` against ``placed`` [(part, pose)]: each pair's share is read once
        for every state and step that poses the two alike (most moves recur unchanged from state to state). A pair
        whose surfaces pass shares no volume either (``_inner_share``)."""
        depth = EVID.collide_depth if depth is None else depth
        pw, out = None, []
        for k, Mk in placed:
            key = (o, M.tobytes(), k, Mk.tobytes(), depth, seats)
            if key not in shares:
                if pw is None:
                    pw = _posed(samples[o], M)
                share = _share(*pw, fields[k], Mk, depth, seats)
                if share <= TREE.collide_share:
                    share = max(share, _inner_share(_inner_of(o, fields, samples, inner), M, fields[k], Mk, depth))
                shares[key] = share
            out.append(shares[key])
        return _verdict(out, [k for k, _ in placed])
    began = heard = time.time()

    def pulse(where):
        """A line at least every PROGRESS_SECONDS inside a long step; ``where()`` says how far it got."""
        nonlocal heard
        if time.time() - heard >= PROGRESS_SECONDS:
            heard = time.time()
            log(f"graph: tree step {step}: {where()}, {heard - began:.0f}s")
    for step in range(1, 2 * len(free) + 1):
        nxt, tried = [], 0
        for i, st in enumerate(states, 1):
            grown = False
            for cand in all_cands:
                a, b = st["owner"].get(cand.child), st["owner"].get(cand.parent)
                if a is None or b is None or a == b or a == R0:
                    continue                                    # the root never moves
                tried += 1
                where = lambda: f"state {i} of {len(states)}, {tried} moves tried, {len(nxt)} grown"
                pulse(where)                                    # a long step still says where it is
                taken = _sites_taken(cand.child, cand.parent, cand.evidence)
                # a saved layout's sites are reserved once for it: its witnesses' own edges and its edges share them
                laid = cand.evidence.get("layouts", ())
                ours = frozenset().union(*(st["owned"].get(k, frozenset()) for k in laid))
                if taken & (st["used"] - ours):
                    reject(st["units"][a], cand, f"connector already used: {sorted(taken & (st['used'] - ours))}")
                    continue
                ua, ub = st["units"][a], st["units"][b]
                child_in_b = ub[cand.parent] @ cand.matrix()
                move = child_in_b @ _inverse(ua[cand.child])
                moved = {o: move @ M for o, M in ua.items()}
                # only pairs that keep their relative pose once chains hang are checked: hanging turns a chain
                # and what lies beyond it, so a pair across a chain is settled by ``hang``
                if flex:
                    group = _hang_groups(_unit_edges(st["edges"] + [{"child": cand.child, "parent": cand.parent}],
                                                     {**ub, **ua}, root), flex, root[0] if b == R0 else None)
                    pair = {cand.child, cand.parent}

                    def rigid(o, k):
                        return group[o] == group[k] or (b != R0 and {o, k} == pair)
                else:
                    def rigid(o, k):
                        return True
                hit, worst = False, 0.0
                # a frame placed by its own layout keeps its file's overlaps, as deep as the audit allows any pair
                # (a wisp sunk half a millimetre into the base it was sculpted on)
                deep = EVID.audit_depth if cand.evidence.get("kind") == "saved layout" else None
                for o, M in moved.items():
                    # a joint's or a cut's own pair was fitted with bounded penetration (checked both ways below);
                    # any other evidence (a saved pose) is checked against its parent like any placed part
                    keys = [k for k in ub if rigid(o, k) and
                            not (o == cand.child and k == cand.parent and cand.source in ("joint", "cut"))]
                    if not keys:
                        continue
                    h, w, who = collides(o, M, [(k, ub[k]) for k in keys], deep)
                    pulse(where)                                # a large unit's checks can take a while
                    worst = max(worst, w)
                    if h:
                        hit = True
                        reject(ua, cand, f"part {o} would be {w:.1%} inside part {who}", (o, who))
                        break
                if not hit:
                    # and the other way: a large moving part can enclose a small placed one whose surface then
                    # lies inside it while its own surface stays outside
                    for k, Mk in ub.items():
                        keys = [o for o in moved if rigid(o, k) and not (k == cand.parent and o == cand.child)]
                        if not keys and not (k == cand.parent and rigid(cand.child, k)):
                            continue
                        h, w, who = collides(k, Mk, [(o, moved[o]) for o in keys], deep)
                        if not h and k == cand.parent and rigid(cand.child, k):
                            # the edge's own parent too: its evidence only looked at the child's surface, so a
                            # child enclosing its parent would pass (a joint's press fit may bite PLUG_BITE, no
                            # deeper; any other evidence gets the normal collision depth)
                            h, w2, who = collides(k, Mk, [(cand.child, moved[cand.child])],
                                                  {"joint": JOINT.plug_bite, "cut": EVID.audit_depth}.get(
                                                      cand.source, deep or EVID.collide_depth), seats=False)
                            w = max(w, w2)
                        pulse(where)
                        worst = max(worst, w)
                        if h:
                            hit = True
                            reject(ua, cand, f"part {k} would be {w:.1%} inside part {who}", (k, who))
                            break
                if hit:
                    continue
                grown = True
                units = {k: v for k, v in st["units"].items() if k != a}
                units[b] = {**ub, **moved}
                owner = {**st["owner"], **{o: b for o in moved}}
                edge = {"child": cand.child, "parent": cand.parent, "source": cand.source, "tier": TIERS[cand.source],
                        "score": round(cand.score, 4), "evidence": cand.evidence,
                        "collision_with_others": round(worst, 4), "joins": "root" if b == R0 else "sub-assembly"}
                said = kin(cand.child, cand.parent)
                if said:
                    edge["names"] = said
                gain, paid = _layout_gain(cand, laid, st["paid"])
                nxt.append({"units": units, "owner": owner, "edges": st["edges"] + [edge],
                            "score": st["score"] + gain, "used": st["used"] | taken, "paid": paid,
                            "owned": {**st["owned"], **{k: st["owned"].get(k, frozenset()) | taken for k in laid}},
                            "named": st["named"] + said})
            if not grown:
                finished.append(st)
        if not nxt:
            break
        nxt.sort(key=lambda s: -rank(s))
        seen, kept = set(), []

        def keep(order, n):
            took = 0
            for s_ in order if n > 0 else ():           # stops pulling from ``order`` once n are taken
                # the same partial assembly: same groupings, same poses (rotation and position) and same connector
                # sites used; alternatives that differ in any of these are kept for later attachments to decide
                key = (tuple(sorted((k if k == R0 else min(u),
                                     tuple(sorted((o, tuple(np.round(M[:3, :3], 2).ravel()),
                                                   tuple(np.round(M[:3, 3], 1)))
                                                  for o, M in u.items() if o not in root)))
                                    for k, u in s_["units"].items())), s_["used"],
                       s_["named"], tuple(sorted((k, tuple(sorted(v))) for k, v in s_["owned"].items())),
                       tuple(sorted(s_["paid"].items())))           # uncapped: later edges may bring a capped total back under the cap
                if key in seen:
                    continue
                seen.add(key)
                kept.append(s_)
                took += 1
                if took == n:
                    break

        keep(nxt, beam)
        # the final choice puts proof before score, so the beam keeps a few of the best-proven states too: many
        # high-scoring placements that prove nothing (bare cuts, resting contact) must not crowd out a
        # lower-scoring solid joint before that choice sees it
        keep(sorted(nxt, key=lambda s: (unproven(s), -rank(s))), TREE.proof_beam)
        # and a few with the strongest evidence however little hangs on the root yet: a handle gripped in a fist is
        # a sub-assembly until the arm is placed, outranked at first by the handle hung weakly on the root directly
        keep(sorted(nxt, key=lambda s: -s["score"]), TREE.sub_beam)
        # and a few that the evidence they bear out would put ahead, so the final choice still sees them
        # (each state's count is bounded by its solid pairs within a unit, so only the states that can still make the
        # beam are posed)
        if solid:
            read = [0]

            def bonus(s_):
                read[0] += 1
                pulse(lambda: f"evidence borne out read for {read[0]} of {len(nxt)} grown states")
                return TREE.agree_weight * agrees_anywhere(s_)
            keep(by_bonus(nxt, rank, lambda s_: TREE.agree_weight * borne_bound(s_, pairs), bonus), TREE.agree_beam)
        heard = time.time()
        log(f"graph: tree step {step}: {len(states)} states, {tried} moves tried, {len(nxt)} grown, {len(kept)} kept, "
            f"best attaches {max(attached(s_) for s_ in kept)} of {len(free)}, {heard - began:.0f}s")
        states = kept
    finished += states
    agree = {id(s_): agrees(s_) for s_ in finished}
    rooted = {id(s_): rooted_score(s_) for s_ in finished}
    # names count on the tree as chosen: a sub-assembly that never attached is not part of it
    named = {id(s_): sum(e.get("names", 0) for e in s_["edges"] if _reaches_root(e, s_)) for s_ in finished}
    # as many parts attached as possible, then as few attachments short of proof as possible (a bare cut's close
    # fit scores high and proves nothing, nor does resting contact: a solid joint for the same part wins), then the
    # strongest evidence, counting the solid evidence the tree did not use but its poses bear out and, least of all,
    # what the parts' names say
    finished.sort(key=lambda s: (-attached(s), sum(short(e, s) for e in s["edges"] if _reaches_root(e, s)),
                                 -(rooted[id(s)] + TREE.agree_weight * len(agree[id(s)]) + _named(named[id(s)]))))
    out = []
    for s_ in finished:
        out.append({"poses": dict(s_["units"][R0]), "score": rooted[id(s_)], "used": s_["used"],
                    "agreeing": agree[id(s_)], "named": named[id(s_)],
                    "edges": [e if (e.get("evidence") or {}).get("kind") != "saved layout" else
                              {**e, "evidence": {**e["evidence"], "witnessed": witnessed(e, s_["units"][R0], middle)}}
                              for e in s_["edges"] if _reaches_root(e, s_)],
                    "units": [sorted(u) for k, u in s_["units"].items() if k != R0],
                    # the edges holding each unit left out together (the tree's edges reach the root only)
                    "unit_links": [[e["child"], e["parent"]] for e in s_["edges"] if not _reaches_root(e, s_)],
                    "rejected": {",".join(map(str, k)): v for k, v in rejected.items()
                                 if not any(o in s_["units"][R0] for o in k)}})
    return out


# Rods: a part reaching end to end between two pieces (tier 3), and a flexible one hanging
# ---------------------------------------------------------------------------------------------------------------


def rod_axis(sample) -> Optional[tuple]:
    """(centre, axis, length) of a rod-like part's material samples, or None when it is not rod-like."""
    pts = _weighted(sample)[0]
    c = pts.mean(0)
    vt = np.linalg.svd(pts - c, full_matrices=False)[2]
    along, across = (pts - c) @ vt[0], (pts - c) @ vt[1]
    length = float(np.ptp(along))
    if length < ROD.rod_elongation * float(np.ptp(across)):
        return None
    return c + vt[0] * float(along.max() + along.min()) / 2, vt[0], length


def flexible(mesh: Mesh) -> bool:
    """A rod made of many separate pieces (a chain of links) bends, so it hangs rather than standing stiff.
    Pieces count physically: shells that overlap (one solid built from several shells, a share of one's surface
    inside the other) are one piece; interlocked links, which at most touch where they hook, stay separate."""
    from .contact import inside_any
    pieces = _split(mesh)
    if len(pieces) < ROD.flex_pieces:
        return False
    sets = DisjointSets(range(len(pieces)))
    surface = [area_samples(p, 400, seed=k) for k, p in enumerate(pieces)]
    boxes = [p.bounds for p in pieces]
    for i in range(len(pieces)):
        for j in range(i + 1, len(pieces)):
            if np.any(boxes[i][0] > boxes[j][1]) or np.any(boxes[j][0] > boxes[i][1]):
                continue
            if max(float(inside_any(surface[i], [pieces[j]]).mean()),
                   float(inside_any(surface[j], [pieces[i]]).mean())) > ROD.fused_share:
                sets.union(i, j)
    return len({sets.find(i) for i in range(len(pieces))}) >= ROD.flex_pieces


def bridge_frames(groups: list, cores: list) -> list[list[int]]:
    """The saved frames a rod may span, each without the members its validation found sunk into the others: a
    parked member's geometry neither makes nor blocks a span. ``cores``: ``validated_root`` of each frame of two or
    more members, in order."""
    sunk = {o for _, report in cores for o in report["sunk"]}
    return [[o for o in g.members if o not in sunk] for g in groups if g.size > 1]


def rod_candidates(rods: list[int], frames: list[list[int]], fields: dict, samples: dict,
                   sites=None) -> list[Candidate]:
    """Tier 3: a rod (a chain, a pole) reaching end to end between two parts of one saved frame (a handle and the
    weapon it holds, stored apart). The gap between the two parts' facing surfaces is the rod's length within
    ROD_REACH at each end; the rod lies along it, its middle touching nothing of the frame and nothing deeper than
    the collision depth inside any part. Each meeting is one edge either way (rod to end piece, end piece to rod),
    so the selection can build the span from either side; the frame's own relation between the ends is kept.

    ``sites(o)``: the part's (pockets, pegs, flat faces) in its frame. Each meeting records in ``meets`` what the
    rod's end meets there (``rod_end_site``); a length that merely matches a gap meets nothing, and that edge is not
    solid (``weak_edges``)."""
    out = []
    trees = {o: cKDTree(_weighted(samples[o])[0]) for f in frames for o in f}
    for r in rods:
        shape = rod_axis(samples[r])
        if shape is None:
            continue
        c0, a0, L = shape
        pts, w = _weighted(samples[r])
        s0 = (pts - c0) @ a0                                    # along the rod, from its middle
        zone = ROD.rod_end_zone * L
        for frame in frames:
            members = [o for o in frame if o != r]
            for i, A in enumerate(members):
                for B in members[i + 1:]:
                    small, big = (A, B) if len(trees[A].data) <= len(trees[B].data) else (B, A)
                    d, j = trees[big].query(trees[small].data)
                    k = int(np.argmin(d))
                    gap = float(d[k])
                    if not (L - ROD.rod_overlap <= gap <= L + 2 * ROD.rod_reach):
                        continue
                    pa, pb = (trees[small].data[k], trees[big].data[j[k]]) if small == A else \
                        (trees[big].data[j[k]], trees[small].data[k])
                    u = (pb - pa) / gap
                    viable = []                                 # every collision-free pose reaching both pieces
                    for flip in (1.0, -1.0):                    # which end of the rod faces A
                        R0 = _between(flip * a0, u)
                        for spin in np.radians(np.arange(0, 360, 360 / ROD.rod_spins)):
                            R = _about(u, spin) @ R0
                            t = (pa + pb) / 2 - R @ c0
                            q = pts @ R.T + t
                            s = (q - (pa + pb) / 2) @ u          # along the span, from its middle
                            end_a, end_b, mid = s < -L / 2 + zone, s > L / 2 - zone, np.abs(s) <= L / 2 - zone
                            ga, gb = float(fields[A](q[end_a]).min()), float(fields[B](q[end_b]).min())
                            if max(ga, gb) > ROD.rod_reach:
                                continue
                            near = [o for o in frame if o != r]
                            hit, worst = _collides((q, w), [(fields[o], np.eye(4)) for o in near])
                            if hit or any(float(fields[o](q[mid]).min()) <= ROD.rod_reach for o in near):
                                continue
                            viable.append(((max(ga, gb), worst), R, t, ga, gb, flip))
                    if not viable:
                        continue
                    site = f"rod{r}"
                    posed = []
                    for (meet, worst), R, t, ga, gb, flip in viable:
                        # what each end meets, for each pose: an asymmetric rod (a pin with a collar) may meet its
                        # pockets one way round only, or at one spin only, however close the other poses' gaps
                        q = pts @ R.T + t
                        s = (q - (pa + pb) / 2) @ u
                        met = []
                        for end_piece, at, out_of in ((A, s < -L / 2 + zone, u), (B, s > L / 2 - zone, -u)):
                            tip = q[at][fields[end_piece](q[at]) <= ROD.rod_reach]
                            met.append(None if sites is None else rod_end_site(tip, out_of, *sites(end_piece),
                                                                               _section(q[at], u)))
                        posed.append(((-sum(m is not None for m in met), meet, worst), R, t, ga, gb, flip, met))
                    (_, meet, _w), R, t, ga, gb, flip, met = min(posed, key=lambda x: x[0])
                    ends = ("end_hi", "end_lo") if flip < 0 else ("end_lo", "end_hi")   # the rod's end at A, at B
                    score = ROD.rod_score * (1.5 - 0.5 * max(meet, 0.0) / ROD.rod_reach)
                    ev = {"kind": "rod", "ends": [A, B], "rod_length_mm": round(L, 2), "gap_mm": round(gap, 2),
                          "end_gaps_mm": [round(ga, 2), round(gb, 2)], "penetrating": 0.0}
                    M = np.eye(4)
                    M[:3, :3], M[:3, 3] = R, t
                    Mi = _inverse(M)
                    for end_piece, end, meets in ((A, ends[0], met[0]), (B, ends[1], met[1])):
                        e = {**ev, "meets": meets}
                        out.append(Candidate(r, end_piece, R, t, "bridge", {**e, "sites": [end, site]}, score))
                        out.append(Candidate(end_piece, r, Mi[:3, :3], Mi[:3, 3], "bridge",
                                             {**e, "sites": [site, end]}, score))
    return out


def _section(pts: np.ndarray, axis: np.ndarray) -> float:
    """The area of an ellipse spanning ``pts`` across ``axis``: about a rod end's cross-section."""
    across = pts - np.outer(pts @ axis, axis)
    if len(across) < 3:
        return 0.0
    vt = np.linalg.svd(across - across.mean(0), full_matrices=False)[2]
    return float(np.pi / 4 * np.ptp(across @ vt[0]) * np.ptp(across @ vt[1]))


def rod_end_site(tip: np.ndarray, out_of: np.ndarray, pockets: list, pegs: list, faces: list,
                 section: float = 0.0) -> Optional[str]:
    """What a rod's end meets on the piece it reaches, each lined up with the rod within ROD_FACE_DEG:
    ``"pocket"`` (an open pocket opening towards the rod, wide enough for its end, the end in it or at its mouth),
    ``"peg"`` (a peg pointing along the rod, no wider than its end, reaching past its end into it), ``"flat face"`` (a flat face
    at least as large as the rod's end, square to the rod and facing it, under its end: a cut face or a seat), or
    None: the rod only comes near the piece's surface. ``tip``: the rod end's samples within ROD_REACH of the
    piece; ``out_of``: from the piece towards the rod; ``section``: the rod end's cross-section. All in the
    piece's frame."""
    if not len(tip):
        return None
    square = np.cos(np.radians(ROD.rod_face_deg))
    radius = float(np.sqrt(section / np.pi))
    for p in pockets:
        if p.axis @ out_of < square or p.radius + ROD.rod_reach < radius:
            continue
        if (np.linalg.norm(tip - p.mouth, axis=1).min() <= p.radius + ROD.rod_reach
                or (len(p.points) and cKDTree(p.points).query(tip, distance_upper_bound=ROD.rod_reach)[0].min()
                    <= ROD.rod_reach)):
            return "pocket"
    end = float((tip @ out_of).min())                   # the rod's end, along the rod
    for g in pegs:
        if g.axis @ out_of < square or g.radius > radius + ROD.rod_reach or not len(g.points):
            continue
        # it reaches into the rod: past the rod's end (the rod's own material was kept clear of the piece's, so
        # what lies there is an opening), not just against its end face
        into = g.points[g.points @ out_of > end + ROD.rod_reach] - tip.mean(0)
        if len(into) and np.linalg.norm(into - np.outer(into @ out_of, out_of), axis=1).min() <= radius + ROD.rod_reach:
            return "peg"
    for f in faces:
        if f["area"] < section or f["normal"] @ out_of < square:
            continue
        u, v = f["frame"]
        d = tip - f["centre"]
        on = np.abs(d @ f["normal"]) <= ROD.rod_reach
        if any(_in_triangles(np.array([x @ u, x @ v]), f["triangles"]) for x in d[on][:: max(1, int(on.sum()) // 40)]):
            return "flat face"
    return None


def in_seat(pts: np.ndarray, w: np.ndarray, field, d: Optional[np.ndarray] = None, own=None) -> Optional[dict]:
    """Whether a part's surface samples ``pts`` (weights ``w``, posed) sit in another part's surface ``field``: in
    contact (within 0.3 mm) over SEATED_SHARE of the part's surface, the contact's normals spread every way, so the
    part cannot slide off in any direction without lifting (an eye-slit insert in its faceplate's slot, a faceplate
    over the helmet's front). Two flat faces of one outline prove no cut (two boxes share a face size); a part held
    in a seat that closes round it does. None when not seated, else the share and the least eigenvalue of the
    contact normals' moment (1/3 for normals spread evenly, 0 for a flat face). ``d``: the field at ``pts``.
    ``own``: the part's own field at posed points; a part whose surface meets the other's because the two share
    their volume (a duplicate at the same pose: stepping into the other part from the contact steps into this one
    too) is not seated."""
    d = field(pts) if d is None else d
    on = np.abs(d) <= 0.3
    share = float(w[on].sum() / w.sum())
    if share < CONTACT.seated_share:
        return None
    q, h = pts[on], 0.25
    g = np.stack([x / (2 * h) for x in _differences(field, q, h)], 1)
    n = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
    lock = float(np.linalg.eigvalsh((n * w[on, None]).T @ n / w[on].sum())[0])
    if own is not None and float(w[on][own(q - CONTACT.seated_step * n) < -0.1].sum() / w[on].sum()) > CONTACT.seated_shared:
        return None
    return {"share": round(share, 3), "lock": round(lock, 3)} if lock >= CONTACT.seated_lock else None


CONTACT_CHUNK = 400        # ... read this many at once (400 x 300 samples)


class _Union:
    """Several parts' fields as one: the least of their values at each point."""

    def __init__(self, fields: list):
        self.fields = fields

    def __call__(self, q):
        return np.min(np.stack([f(q) for f in self.fields]), axis=0)

    def reads(self, q, rows: int) -> list:
        """``self(block)`` for each block of ``rows`` points, read in one pass per field (``_reads``)."""
        return [np.min(np.stack(r), axis=0) for r in zip(*(_reads(f, q, rows) for f in self.fields))]


def contact_candidates(c: int, root: list[int], W: dict, fields: dict, samples: dict,
                       keep: Optional[int] = ...) -> list[Candidate]:
    """Tier 4: a part with no saved place, kept in its stored orientation (as printed: a belt half lies flat as it
    is worn), moved to where its surface rests against the root closest all over: a translation grid, the
    closest-fitting settings seated (translation-only point-to-plane on the root's surface) and judged by the
    share of the part's surface within contact of the root and the share inside it. One candidate per distinct
    seat, its parent the root part it touches most."""
    keep = EVID.mate_keep_per_sites if keep is ... else keep
    pts, w = _weighted(samples[c])
    box = {k: W[k].bounds for k in root}
    lo, hi = pts.min(0), pts.max(0)
    rlo, rhi = np.min([b[0] for b in box.values()], 0), np.max([b[1] for b in box.values()], 0)

    def near(t, margin=2.0):
        return [k for k in root if np.all(box[k][0] <= hi + t + margin) and np.all(box[k][1] >= lo + t - margin)]

    def union(q, ks):
        return _Union([fields[k] for k in ks])(q)
    light = pts[:300]
    half = (hi - lo) / 2                    # the part's centre may lie outside the root by half its own size
    grid = np.stack(np.meshgrid(*[np.arange(rlo[i] - half[i], rhi[i] + half[i] + 1e-6, CONTACT.contact_grid)
                                  for i in range(3)], indexing="ij"), -1).reshape(-1, 3) - (lo + hi) / 2
    # the grid read in blocks of translations with the same root parts ``near``: the same comparisons for every
    # translation at once, then each block's union read as its own call reads it (``_reads``), its rows scored in
    # one pass per number type (a row reaching outside a grid reads in float64, as its own call does)
    nearby = np.zeros((len(grid), len(root)), bool)
    for j, k in enumerate(root):
        nearby[:, j] = (np.all(box[k][0] <= hi + grid + 2.0, axis=1) & np.all(box[k][1] >= lo + grid - 2.0, axis=1))
    found = {}
    m = len(light)
    for pattern in (np.unique(nearby, axis=0) if len(grid) and len(light) else ()):
        if not pattern.any():
            continue
        union_ks = _Union([fields[k] for k, on in zip(root, pattern) if on])
        at = np.flatnonzero((nearby == pattern).all(1))
        for i in range(0, len(at), CONTACT_CHUNK):
            ts = at[i:i + CONTACT_CHUNK]
            rows = union_ks.reads((light[None] + grid[ts][:, None]).reshape(-1, 3), m)
            for dt in {r.dtype for r in rows}:
                which = [j for j, r in enumerate(rows) if r.dtype == dt]
                d = np.stack([rows[j] for j in which])
                ok = (d < -0.5).mean(1) <= CONTACT.contact_seed_pen
                # closest all over; a bite deeper than a millimetre counts as far (a snug part bites at an off-grid
                # offset, a part passing through the root is not resting on it)
                fit = np.where(d < -1.0, 3.0, np.minimum(np.abs(d), 3.0)).mean(1)
                found.update((int(ts[j]), float(f)) for j, f, o in zip(which, fit, ok) if o)
    seeds = [(found[i], grid[i]) for i in sorted(found)]
    seeds.sort(key=lambda x: x[0])
    seated, out = [], []
    lined = pts[:800]
    for _, t in seeds[:CONTACT.contact_seeds]:
        t = t.copy()
        for band in CONTACT.contact_bands:
            for _ in range(CONTACT.contact_steps):
                ks = near(t)
                q = lined + t
                d = union(q, ks)
                sel = d < band
                if sel.sum() < 10:
                    break
                h = 0.25
                g = np.stack([x / (2 * h) for x in _differences(_Union([fields[k] for k in ks]), q[sel], h)], 1)
                n = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
                r = d[sel] - EVID.seat_clearance
                wt = np.where(r < 0, 4.0, np.exp(-(r / band) ** 2))
                A = (n * wt[:, None]).T @ n + 1e-3 * wt.sum() * np.eye(3)
                v = np.linalg.solve(A, -(n * (wt * r)[:, None]).sum(0))
                if np.linalg.norm(v) > EVID.seat_max_move:
                    v *= EVID.seat_max_move / np.linalg.norm(v)
                t += v
        if any(np.linalg.norm(t - u) < 1.0 for u in seated):
            continue
        seated.append(t)
        ks = near(t)
        if not ks:
            continue
        q = pts + t
        per = {k: fields[k](q) for k in ks}
        d = np.min(np.stack(list(per.values())), axis=0)
        share = float(w[np.abs(d) <= 0.3].sum() / w.sum())
        pen = float(w[d < -EVID.collide_depth].sum() / w.sum())
        if share < CONTACT.contact_min_share or pen > EVID.mate_max_pen or CONTACT.contact_weight * share - 20 * pen <= 0:
            continue
        parent = max(ks, key=lambda k: float(w[np.abs(per[k]) <= 0.3].sum()))
        touches = sorted(k for k in ks if (np.abs(per[k]) <= 0.3).any())
        seat = in_seat(q, w, _Union([fields[k] for k in ks]), d, own=lambda x, t=t: fields[c](x - t))
        ev = {"kind": "contact", "contact_share": round(share, 3), "contact_mm2": round(share * float(w.sum()), 1),
              "penetrating": round(pen, 4), "touches": touches, "sites": ["rest", f"rest{c}"],
              "root_index": root.index(parent), "touch_index": [root.index(k) for k in touches],
              **({"seated": seat} if seat else {})}
        out.append(Candidate(c, parent, np.eye(3), t, "contact", ev,
                             CONTACT.contact_weight * share - 20 * pen + CONTACT.seated_weight * bool(seat)))
    out.sort(key=lambda x: -x.score)
    return out if keep is None else out[:keep]


def distinct_rest(cands: list) -> Optional[int]:
    """The part a part tied to nothing by any evidence clearly rests on: the parent of its closest-fitting rest,
    when that rest scores REST_DISTINCT times its best on any other part; None when there is no such part. A tiny
    featureless part (a fly's body or wing) rests about as well on every surface; hung wherever it scores best, it
    lands on an arbitrary part."""
    top: dict = {}
    for x in cands:
        if x.source == "contact":
            top[x.parent] = max(top.get(x.parent, 0.0), x.score)
    ranked = sorted(top, key=top.get, reverse=True)
    if ranked and (len(ranked) == 1 or top[ranked[0]] >= TREE.rest_distinct * top[ranked[1]]):
        return ranked[0]
    return None


def turn_kept(cands: list) -> list:
    """A part's candidates in a layout that kept orientations (``orientation_kept``): those turning it at most
    LAYOUT_KEPT_DEG from its saved turn; when every one turns it further, the part was turned in the layout itself
    (a hand laid on its wrist to print, an accessory laid flat beside its pegs) and keeps its cut faces (an outline
    met is no coincidence of shape) and its solid joints (a peg filling its pocket, SOLID before any structure
    bonus, is none either): the layout says nothing of such a part's turn, so its evidence decides. A candidate
    with no ``layout_turn`` (its partner is outside the saved frame) says nothing of the turn: it stays, and does
    not count as keeping it. Nor does resting contact count (it keeps the stored turn by its making): a part
    resting where its cut faces turn it was turned in the layout, and its rests go; a part with nothing but rests
    keeps those that keep its turn."""
    told = [x.evidence["layout_turn"] for x in cands if "layout_turn" in x.evidence and x.source != "contact"]
    near = not told or min(told) <= LAYOUT.layout_kept_deg

    def evidence(x):
        if x.source == "cut":
            return True
        edge = _as_edge(x)
        return x.source == "joint" and own_score(edge) >= TREE.solid and not empty_plug(edge)
    return [x for x in cands if "layout_turn" not in x.evidence
            or (x.evidence["layout_turn"] <= LAYOUT.layout_kept_deg if near else evidence(x))]


def layout_turned(cands: list) -> bool:
    """A part the layout itself turned (see ``turn_kept``): some candidate within the saved frame, resting contact
    aside, and every such one turning it over LAYOUT_KEPT_DEG from its saved turn."""
    framed = [x.evidence["layout_turn"] for x in cands if "layout_turn" in x.evidence and x.source != "contact"]
    return bool(framed) and min(framed) > LAYOUT.layout_kept_deg


def layout_heights(best: dict, W: dict, skip=(), framed=None, root=None):
    """In an exploded layout that kept its parts' order up the figure (a statue's head laid above its belt, its feet
    below), the parts the tree places by proof (and its root) relate their saved heights to their assembled ones by
    a line: fitted robustly (median of pairwise slopes, then median offset), rising, with at least LAYOUT_HEIGHT_MIN
    parts on LAYOUT_LEVELS separate saved levels and more than half of them within LAYOUT_HEIGHT_TOL of the figure's height of it. Returns (predict, tolerance,
    parts): ``predict(saved_height)`` the assembled height the layout gives one of ``parts``; None when it keeps no such
    order (a print plate lays its parts side by side). Only parts the ``root`` (None: the parts no edge holds)
    reaches through proven edges count (a proven cut below an unproven rest is no surer than the rest), and only
    parts the saved view posed (``framed``, None: all; an unanchored import's height says nothing of the layout).
    ``skip``: parts about to move (a turned leaf)."""
    if root is None:
        held = {e["child"] for e in best["edges"]}
        root = [o for o in best["poses"] if o not in held]
    sure = [o for o in root if o in best["poses"]]
    todo = list(sure)
    while todo:                                      # outward from the root along proven edges only, either way
        p = todo.pop()                               # round (an edge joining a sub-assembly may point inward)
        for e in best["edges"]:
            for a, b in ((e["parent"], e["child"]), (e["child"], e["parent"])):
                if a == p and b in best["poses"] and b not in sure and proven(e):
                    sure.append(b)
                    todo.append(b)
    sure = [o for o in sure if o not in skip and (framed is None or o in framed)]
    if len(sure) < LAYOUT.layout_height_min:
        return None
    mid = lambda v: (v[:, 2].min() + v[:, 2].max()) / 2
    s = np.array([mid(W[o].vertices) for o in sure])
    # each part posed in turn: only its height is kept
    a = np.array([mid(W[o].vertices @ best["poses"][o][:3, :3].T + best["poses"][o][:3, 3]) for o in sure])
    # the figure's height: every part placed where the saved view posed it (not only the proven few, which may lie
    # together round the head)
    span = [(v.min(), v.max()) for v in (W[o].vertices @ best["poses"][o][2, :3] + best["poses"][o][2, 3]
                                         for o in best["poses"] if o not in skip and (framed is None or o in framed))]
    tall = max(hi for _, hi in span) - min(lo for lo, _ in span)
    i, j = np.triu_indices(len(s), 1)
    keep = np.abs(s[i] - s[j]) > 1e-6
    if not keep.any():
        return None
    levels, start = 0, None                          # levels: each starts over the gap above the last one's start
    for h in np.sort(s):
        if start is None or h - start > LAYOUT.layout_level_gap * (s.max() - s.min()):
            levels, start = levels + 1, h
    if levels < LAYOUT.layout_levels:
        return None
    m = float(np.median((a[i] - a[j])[keep] / (s[i] - s[j])[keep]))
    b = float(np.median(a - m * s))
    tol = LAYOUT.layout_height_tol * tall
    if m <= 0 or (np.abs(a - (m * s + b)) <= tol).sum() < max(LAYOUT.layout_height_min, len(s) // 2 + 1):
        return None
    return (lambda h: m * h + b), tol, (set(W) if framed is None else set(framed))


def rest_on_figure(best: dict, free: list, W: dict, fields: dict, samples: dict, framed=None,
                   root=None, fixed=()) -> dict:
    """In a saved layout that kept every part's orientation (``orientation_kept``), a part the tree leaves unattached,
    or holds only as a leaf by an attachment turning it out of its saved orientation (over LAYOUT_TURN_DEG), still
    faces the way it is assembled: it rests, in that orientation, where it fits closest against the assembled figure
    (every placed part where the tree put it), when that rest is clearly best (``distinct_rest``) and, for a held
    leaf, scores over the attachment it replaces. The best rest is taken first and the figure grows with it (glasses
    on the face, then their arm against them); when that leaves out a part the tree left out, the parts it left out
    are also tried first, and the order resting more of them (then scoring higher) is kept. Updates ``best`` (poses,
    edges, score); returns {part: (parent, replaced edge or None)}. A part bearing out a saved frame's place (a
    ``saved layout`` witness) stays where it is; a rest that would take a placed part inside it is no rest (the part
    it rests on may press into it as deep as the audit allows); every seat on every part is compared (not only the
    best few); a rest at a height the layout's order up the figure (``layout_heights``) puts the part far from is
    none (a moustache laid out at the head's height does not rest on the belt); and a rest is proof only in a seat
    (``proven``). ``fixed``: parts a later rest may neither move nor lean on (hanging chains and what hangs from
    them: their pose was chosen for the load they carry). The pass whose rests leave out fewer parts, then rank
    higher as the tree choice ranks (``_ranked``), is kept; a unit left out that a rested part joined splits where
    it did."""
    edges = best["edges"]
    parents = {e["parent"] for e in edges}
    witnesses = {w for e in edges if (e.get("evidence") or {}).get("kind") == "saved layout"
                 for w, *_ in e["evidence"]["borne_out_by"]}
    turned = {e["child"]: e for e in edges if e["child"] not in parents and e["child"] in free
              and e["child"] not in witnesses and e["child"] not in fixed
              and e["evidence"].get("layout_turn", 0.0) > LAYOUT.layout_turn_deg}
    left = [c for c in free if c not in best["poses"]]
    # hanging parts hang by gravity, not where the layout put them: they say nothing of its heights either
    height = layout_heights(best, W, skip=set(turned) | set(fixed), framed=framed, root=root)
    # best rest first (glasses on the face, then their arm on them); when that leaves a part out that adding
    # the parts the tree left out first would place, that order wins (more parts, then the higher score)
    runs, searched = [], {}
    for added_first in (False, True):
        trial = {**best, "poses": dict(best["poses"]), "edges": list(edges),
                 "agreeing": list(best.get("agreeing", []))}
        rested = _rest_pass(trial, left, turned, W, fields, samples, added_first, height, fixed, searched)
        runs.append((sum(c in rested for c in left), _ranked(trial), trial, rested))
        if all(c in rested for c in left):
            break
    *_, trial, rested = max(runs, key=lambda r: r[:2])
    best["poses"].clear()
    best["poses"].update(trial["poses"])
    edges[:] = trial["edges"]
    best["score"], best["agreeing"] = trial["score"], trial["agreeing"]
    if "named" in trial:
        best["named"] = trial["named"]
    if "units" in best:                              # a rested part is in the tree, no longer in a unit left out:
        units = []                                   # what it joined there falls apart where it did
        for u in best["units"]:
            rest = [o for o in u if o not in rested]
            if len(rest) == len(u):
                units.append(u)
                continue
            adj = _unit_edges(edges + [{"child": a, "parent": b} for a, b in best.get("unit_links", [])], rest)
            while rest:
                comp, todo = [], [rest[0]]
                while todo:
                    o = todo.pop()
                    if o not in comp:
                        comp.append(o)
                        todo += [k for k in adj[o] if k not in comp]
                units.append([o for o in rest if o in comp])
                rest = [o for o in rest if o not in comp]
        best["units"] = units
    return rested


def _rest_pass(best: dict, left: list, turned: dict, W: dict, fields: dict, samples: dict,
               added_first: bool, height=None, fixed=(), searched: Optional[dict] = None) -> dict:
    """One pass of ``rest_on_figure`` over ``best`` (updated in place): the clear rest gaining most is taken first
    (a leaf's over the edge it replaces), or, with ``added_first``, a part the tree left out before any leaf it
    placed. ``height``: ``layout_heights``; ``fixed``: parts no rest leans on. ``searched``: a part's clear rests
    against a figure posed alike, kept across passes (both passes begin on the same figure)."""
    searched = {} if searched is None else searched
    poses, edges = best["poses"], best["edges"]
    inner: dict = {}                                # each part's ``inner_samples``, drawn once
    todo = list(left) + sorted(turned)
    rested = {}
    used = {}                                       # vertices the faces use, as ``Mesh.bounds``: no stray one
    while todo:
        # a turned leaf not moved yet stands where the tree put it, for every part but itself
        box, field = {}, {}
        for k in poses:
            M = poses[k]
            if k not in used:
                used[k] = W[k].vertices[np.unique(W[k].faces)]
            v = used[k] @ M[:3, :3].T + M[:3, 3]
            box[k] = SimpleNamespace(bounds=np.array([v.min(0), v.max(0)]))
            field[k] = lambda q, f=fields[k], M=M: f((q - M[:3, 3]) @ M[:3, :3])
        pick, pick_gain = None, 0.0
        for c in todo:
            placed = [o for o in poses if o != c]
            settled = [o for o in placed if o not in todo and o not in fixed]   # a leaf that may still move
            #                                                                   carries no rest, nor a chain
            if not settled:
                continue

            def clear(x, c=c, placed=placed, settled=settled):
                M = np.eye(4)
                M[:3, 3] = x.t
                # no placed part inside the resting one (the part it rests on as deep as the audit allows: the
                # rest pressed into it that far), nor the resting one inside a leaf that has not moved yet, nor
                # deeper in a settled part than the audit allows (the contact fit bounds only a shallow press)
                pc = _posed(samples[c], M)
                return (not any(_collides(_posed(samples[k], poses[k]), [(fields[c], M)],
                                          depth=EVID.audit_depth if k == x.parent else None)[0] for k in placed)
                        and not _collides(pc, [(fields[k], poses[k]) for k in placed if k not in settled])[0]
                        and not _collides(pc, [(fields[k], poses[k]) for k in settled], depth=EVID.audit_depth)[0]
                        # nor sharing their volume, which surfaces need not show (one dowel laid on another)
                        and not _sinks(c, M, [(k, poses[k]) for k in placed if k not in settled and k != x.parent],
                                       fields, samples, inner)
                        and not _sinks(c, M, [(k, poses[k]) for k in placed if k in settled or k == x.parent],
                                       fields, samples, inner, depth=EVID.audit_depth)
                        # either way, as the surfaces are checked: a small placed part inside a large resting one
                        # is a small share of the large one's volume
                        and not any(_sinks(k, poses[k], [(c, M)], fields, samples, inner,
                                           depth=EVID.audit_depth if k == x.parent else None) for k in placed))
            own = {**field, c: fields[c]}                 # a resting part's own field, where it was saved
            if height is not None and c in height[2]:
                v = W[c].vertices[:, 2]
                at = (v.min() + v.max()) / 2
                want, tol = height[0](at), height[1]
                level = lambda x, at=at, want=want, tol=tol: abs(at + x.t[2] - want) <= tol
            else:
                level = lambda x: True
            key = (c, tuple(placed), tuple(settled), tuple(poses[k].tobytes() for k in placed))
            if key in searched:
                cs = copy.deepcopy(searched[key])         # a pass's own candidates, as a search of its own gives
            else:
                cs = searched[key] = [x for x in contact_candidates(c, settled, box, own, samples, keep=None)
                                      if level(x) and clear(x)]
            on = distinct_rest(cs)
            x = next((x for x in cs if x.parent == on), None)
            if x is None or (c in turned and x.score <= turned[c]["score"]):
                continue
            if x.evidence.get("seated") and any(
                    y is not x and y.parent == on and y.evidence.get("seated") and x.score < TREE.rest_distinct * y.score
                    and np.linalg.norm(y.t - x.t) > TREE.rest_same_mm for y in cs):
                # another seat on the same part about as good (either of two eye sockets): the seat proves nothing
                x = replace(x, evidence={**{k: v for k, v in x.evidence.items() if k != "seated"},
                                         "seat_rivalled": True})
            gain = x.score - (turned[c]["score"] if c in turned else 0.0)
            if pick is None or ((added_first and c not in turned, gain)
                                > (added_first and pick.child not in turned, pick_gain)):
                pick, pick_gain = x, gain
        if pick is None:
            if not any(c in turned for c in todo) or all(c in turned for c in todo):
                break
            # the leaves that stay where the tree put them are parents like any placed part for the parts left
            todo = [c for c in todo if c not in turned]
            continue
        c = pick.child
        M = np.eye(4)
        M[:3, 3] = pick.t
        poses[c] = M
        old = turned.get(c)
        if old is not None:
            edges.remove(old)
            best["score"] -= old["score"]
            best["named"] = best.get("named", 0) - old.get("names", 0)     # what its names said goes with it
            # an unused interface the leaf bore out where the tree put it bears nothing out where it rests
            best["agreeing"] = [p for p in best.get("agreeing", []) if c not in p]
        edges.append({**_as_edge(pick), "tier": TIERS["contact"], "score": round(pick.score, 4),
                      "evidence": {**pick.evidence, "rests_on_figure": True}, "joins": "root"})
        best["score"] += pick.score
        rested[c] = (pick.parent, old)
        todo.remove(c)
    return rested


def rebind_contacts(cached: list, c: int, root: list) -> list[Candidate]:
    """Contact candidates from the shape-keyed cache, rebound to this run's part and root parts (the cache may
    hold another project's ids for the same shapes; root parts are found by their place in the root)."""
    return [replace(x, child=c, parent=root[x.evidence["root_index"]],
                    evidence={**x.evidence, "touches": [root[i] for i in x.evidence["touch_index"]],
                              "sites": ["rest", f"rest{c}"]}) for x in cached]


def _unit_edges(edges: list, unit, root=()) -> dict:
    """Adjacency of the parts of ``unit`` through ``edges`` among them; the members of ``root`` in it are one rigid
    piece (they share no edges: the saved frame holds them together)."""
    adj = {o: set() for o in unit}
    held = [o for o in root if o in adj]
    for o in held:
        adj[o] |= set(held) - {o}
    for e in edges:
        if e["child"] in adj and e["parent"] in adj:
            adj[e["child"]].add(e["parent"])
            adj[e["parent"]].add(e["child"])
    return adj


def _hang_groups(adj: dict, flex: set, anchor=None) -> dict:
    """Which parts of a unit keep their relative pose when its chains hang: one label per part, equal labels
    moving together. Seen from the ``anchor`` (a root part), each chain turns with everything beyond it up to the
    next chain. Without an anchor (a sub-assembly not yet on the root) it is not known which end of a chain will
    pivot: the parts between chains are groups and each chain is a group of its own."""
    group = {}
    if anchor is not None and anchor in adj:
        group[anchor], todo = None, [anchor]
        while todo:
            x = todo.pop()
            for o in adj[x]:
                if o not in group:
                    group[o] = o if o in flex else group[x]
                    todo.append(o)
    for s in adj:                                   # parts the anchor does not reach, or no anchor at all
        if s in group:
            continue
        group[s] = ("chain", s) if s in flex else ("piece", s)
        todo = [] if s in flex else [s]
        while todo:
            for o in adj[todo.pop()]:
                if o not in group and o not in flex:
                    group[o] = ("piece", s)
                    todo.append(o)
    return group


def _clash(moving: list, posed: dict, others: list, poses: dict, fields: dict, samples: dict, T=None,
           inner: Optional[dict] = None) -> bool:
    """Whether parts ``moving`` (their world samples ``posed``; their poses ``T @ poses[o]``) collide with any of
    ``others``, either way: a moving part inside a placed one, or a placed one enclosed by a moving one, or a moving
    one sharing a placed one's volume, either way (``_sinks``; ``inner``: the parts' interior samples, kept across
    calls)."""
    T = np.eye(4) if T is None else T
    inner = {} if inner is None else inner
    for o in moving:
        if _collides(posed[o], [(fields[k], poses[k]) for k in others], others)[0]:
            return True
        if _sinks(o, T @ poses[o], [(k, poses[k]) for k in others], fields, samples, inner):
            return True
    q = np.vstack([posed[o][0] for o in moving])
    lo, hi = q.min(0) - 1.0, q.max(0) + 1.0
    for k in others:
        pk = _posed(samples[k], poses[k])
        if not np.all((pk[0] >= lo) & (pk[0] <= hi), axis=1).any():
            continue
        if _collides(pk, [(fields[o], T @ poses[o]) for o in moving], moving)[0]:
            return True
        if _sinks(k, poses[k], [(o, T @ poses[o]) for o in moving], fields, samples, inner):
            return True
    return False


def hang(state: dict, root: list, flex: set, fields: dict, samples: dict, log=print) -> list[dict]:
    """Let each flexible rod (a chain) and what lies beyond it hang from the piece it is attached to: turned about
    the rod's end there, under gravity (-Z of the saved frame, the frame the figure stands in), as low as it goes
    without reaching below the floor (the root's lowest point) or into a placed part. Among equally low poses the
    one nearest the body wins (a weapon on a chain rests by the figure, not out on the plate). Updates
    ``state["poses"]``; returns what was done, one entry per rod."""
    poses = state["poses"]
    inner: dict = {}                                 # each part's ``inner_samples``, drawn once
    adj = _unit_edges(state["edges"], poses, root)
    floor = min(float(_posed(samples[o], poses[o])[0][:, 2].min()) for o in root)
    body = np.mean([_posed(samples[o], poses[o])[0].mean(0) for o in root], axis=0)
    # from the root outward: turning a chain carries everything beyond it, so a chain further out settles after
    # the one it hangs from
    hops, todo = {o: 0 for o in root if o in adj}, [o for o in root if o in adj]
    while todo:
        x = todo.pop(0)
        for o in adj[x]:
            if o not in hops:
                hops[o] = hops[x] + 1
                todo.append(o)
    done = []
    for r in sorted(flex & set(poses), key=lambda o: (hops.get(o, len(adj)), o)):
        for anchor in sorted(adj[r]):
            rest = {k: v - {r} for k, v in adj.items() if k != r}
            side, todo = {anchor}, [anchor]                     # the anchor's side without the rod
            while todo:
                for o in rest[todo.pop()]:
                    if o not in side:
                        side.add(o)
                        todo.append(o)
            if not any(o in side for o in root):
                continue
            spans = [e["evidence"].get("ends", []) for e in state["edges"]
                     if e.get("source") == "bridge" and r in (e["child"], e["parent"])]
            if any(len(ends) == 2 and all(o in side for o in ends) for ends in spans):
                # held at both ends: it spans, it does not hang. Pairs across it were not checked while the tree
                # was chosen (a chain turns what lies beyond it), so its fixed pose is checked here: the rod and
                # whatever hangs from it alone, against everything else
                pend = sorted(set(poses) - side)
                others = [o for o in poses if o not in pend]
                if _clash(pend, {o: _posed(samples[o], poses[o]) for o in pend}, others, poses, fields, samples,
                          inner=inner):
                    log(f"graph: rod {r} spans its two ends but collides with a placed part")
                    state.setdefault("hang_failed", []).append(r)
                break
            pend = sorted(set(poses) - side)                    # the rod and what hangs from it
            c, a, L = rod_axis(samples[r])
            M = poses[r]
            ends = [M[:3, :3] @ (c + h * a * L / 2) + M[:3, 3] for h in (-1, 1)]
            near = [float(np.abs(fields[anchor]((e - poses[anchor][:3, 3]) @ poses[anchor][:3, :3])).min())
                    for e in ends]
            pivot, tip = (ends[0], ends[1]) if near[0] <= near[1] else (ends[1], ends[0])
            d0 = (tip - pivot) / np.linalg.norm(tip - pivot)
            pts = {o: _posed(samples[o], poses[o]) for o in pend}
            P, Wt = np.vstack([p for p, _ in pts.values()]), np.concatenate([w for _, w in pts.values()])
            mean = (P - pivot).T @ Wt / Wt.sum()
            others = [o for o in poses if o not in pend]
            tried = []
            # every hanging direction, and every turn about it: a payload that is not round may fit at some only.
            # Only height is computed here; poses are built as they are checked, lowest first
            for polar in np.radians(np.arange(0, 180.1, ROD.hang_polar_deg)):
                for az in np.radians(np.arange(0, 360, ROD.hang_azimuth_deg) if polar > 0 else [0.0]):
                    d = np.array([np.sin(polar) * np.cos(az), np.sin(polar) * np.sin(az), -np.cos(polar)])
                    for roll in np.radians(np.arange(0, 360, ROD.hang_roll_deg)):
                        Q = _about(d, roll) @ _between(d0, d)
                        if float(((P - pivot) @ Q[2]).min()) + pivot[2] < floor - ROD.floor_tol:
                            continue
                        tried.append((float(mean @ Q[2]) + pivot[2], len(tried), Q))
            tried.sort(key=lambda x: x[:2])
            chosen, low = None, None
            for height, _, Q in tried:
                if low is not None and height > low + ROD.hang_tie:
                    break
                T = np.eye(4)
                T[:3, :3], T[:3, 3] = Q, pivot - Q @ pivot
                moved = {o: ((p - pivot) @ Q.T + pivot, w) for o, (p, w) in pts.items()}
                if _clash(pend, moved, others, poses, fields, samples, T, inner=inner):
                    continue
                low = height if low is None else low
                reach = float(np.linalg.norm((np.vstack([p for p, _ in moved.values()]).mean(0) - body)[:2]))
                if chosen is None or reach < chosen[0]:
                    chosen = (reach, Q, height)
            if chosen is None:
                log(f"graph: rod {r} found no free hanging pose; left as attached")
                state.setdefault("hang_failed", []).append(r)
                break
            _, Q, height = chosen
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = Q, pivot - Q @ pivot
            for o in pend:
                poses[o] = T @ poses[o]
            turned = float(np.degrees(np.arccos(np.clip((np.trace(Q) - 1) / 2, -1, 1))))
            done.append({"rod": r, "from": anchor, "hanging": pend, "turned_deg": round(turned, 1),
                         "lowest_mm_above_floor": round(float(min(_posed(samples[o], poses[o])[0][:, 2].min()
                                                                  for o in pend)) - floor, 2)})
            log(f"graph: rod {r} hangs from {anchor} with {pend}, turned {turned:.0f} deg")
            break
    return done


def _ranked(state: dict) -> float:
    """A tree's score as the final choice weighs it: with the solid evidence it bears out and its parts' names."""
    return state["score"] + TREE.agree_weight * len(state.get("agreeing", [])) + _named(state.get("named", 0))


def close_alternatives(states: list, best: dict, root: list, samples: dict, exempt=(), settle=None,
                       hangs=None, moves: Optional[list] = None, looks: Optional[dict] = None) -> list[dict]:
    """Other trees that attach as many parts, score within ``AMBIGUOUS_MARGIN`` of the chosen one and put some part
    elsewhere on other parts: the evidence does not single out one arrangement (two eyes' sockets swapped, a part
    fitting two neighbours alike). A part counts when it is joined to other neighbours than in the chosen tree and
    its surface ends up over AMBIGUOUS_MM away, or keeps its neighbours but moves over AMBIGUOUS_MM on what holds it
    (``reseated``: an insert in the other of two sockets on one host) on other sites than the chosen tree's and by
    more than ``socket_step`` (the same joint, or a site beside it, refined a little differently is one arrangement); the same pair joined from the other
    side at the same pose is one arrangement, a pin turned about its own axis or flipped end for end fills the same
    space, and so do alike parts swapped between their places (``_same_space``) when they also look alike:
    ``looks``, part -> how it prints (``part_looks``); parts that look different are compared look by look, so a
    red and a blue eye swapped stay an alternative (without ``looks``, every part looks alike).
    ``exempt``: parts whose pose another rule settles (hanging chains). ``settle(state)``: the state as it ends up
    (its chains hung), or None when it cannot (a chain finds no free pose): only states that can are alternatives,
    compared as they end up. ``hangs(state)``: whether that tree holds a chain to hang; only those are settled and
    count toward AMBIGUOUS_SETTLES (without it, every tree does). ``moves``: when given, gets one entry per
    alternative returned, each part it places elsewhere -> its move on top of the chosen pose (the world frame), or
    None when it attaches other parts than the chosen tree (as many, not the same). A tree resting on more doubtful
    edges than the chosen one (``_doubtful``: weak, or a joint under TRUSTED_JOINT) is not as well supported, however
    close its score: a whole figure hung off a hammer by its axe's tip (a joint of 0.82) instead of standing on its
    feet (two soles on their footprints)."""
    def neighbours(state, o):
        return {e["parent"] if e["child"] == o else e["child"]
                for e in state["edges"] if o in (e["child"], e["parent"])}

    def reseated(s, o):
        """How far part ``o`` moved on what holds it (its parents in ``s``, else its neighbours; the least over
        them): an insert in the other of two sockets of one host moves on it; a part carried along by the part it
        hangs on, which moved, does not."""
        held = {e["parent"] for e in s["edges"] if e["child"] == o} or neighbours(s, o)
        near = held & set(s["poses"]) & set(best["poses"])
        if not near:
            return 0.0
        pts = _weighted(samples[o])[0]
        return min(_surface_moved(pts, np.linalg.inv(best["poses"][n]) @ best["poses"][o],
                                  np.linalg.inv(s["poses"][n]) @ s["poses"][o]) for n in near)
    def seats(state, o):
        """Where part ``o`` is joined, edge by edge: the other part, the edge's source and the sites it pairs;
        None when an edge names no sites (a contact, a rest), which only the distance can tell apart."""
        out = set()
        for e in state["edges"]:
            if o in (e["child"], e["parent"]):
                sites = (e.get("evidence") or {}).get("sites")
                if not sites:
                    return None
                out.add((e["parent"] if e["child"] == o else e["child"], e.get("source"), tuple(sites)))
        return out

    steps: dict = {}

    def socket_step(o):
        """How far an insert must move to sit in another socket of its host: two sockets cannot overlap, so at least
        RESEAT_WIDTH of the part's narrowest width (its surface samples' least spread along their principal axes);
        less is the same socket, its pose refined a little differently."""
        if o not in steps:
            pts = _weighted(samples[o])[0]
            c = pts - pts.mean(axis=0)
            axes = np.linalg.svd(c, full_matrices=False)[2] if len(pts) > 2 else np.eye(3)
            steps[o] = RESEAT_WIDTH * float(np.ptp(c @ axes.T, axis=0).min()) if len(pts) > 2 else 0.0
        return steps[o]

    def same_seats(s, o):
        """Whether ``o`` sits on the same sites of the same parts in both trees: the same joint, its pose only
        refined a little differently (not an insert in the other of two sockets)."""
        mine = seats(s, o)
        return mine is not None and mine == seats(best, o)
    out, seen, settled = [], set(), 0
    for s in states:
        if s is best or len(s["poses"]) != len(best["poses"]) or abs(_ranked(best) - _ranked(s)) > TREE.ambiguous_margin:
            continue
        free = [o for o in best["poses"] if o not in root and o not in exempt and o in s["poses"]]
        rejoined = [o for o in free if neighbours(s, o) != neighbours(best, o)]
        moved_on = {o: d for o in free if o not in rejoined and not np.allclose(s["poses"][o], best["poses"][o])
                    and not same_seats(s, o) and (d := reseated(s, o)) > max(TREE.ambiguous_mm, socket_step(o))}
        rejoined += list(moved_on)
        if not rejoined:
            continue
        if settle and (hangs is None or hangs(s)):  # hanging is costly: only trees that rejoin a part, a few at most
            if settled >= TREE.ambiguous_settles:
                continue                            # trees without a chain are still compared as they are
            settled += 1
            if (s := settle(s)) is None:
                continue
        if _doubtful(s) > _doubtful(best):          # as it ends up: hanging may leave a layout's witnesses apart
            continue
        moved, by = [], []
        for o in rejoined:
            M = best["poses"][o]
            d = reseated(s, o) if o in moved_on else _surface_moved(_weighted(samples[o])[0], M, s["poses"][o])
            if d > TREE.ambiguous_mm:
                moved.append(o)
                by.append(round(d, 2))
        alike: dict = {}
        for o in moved:
            alike.setdefault(tuple((looks or {}).get(o, ())), []).append(o)
        if moved and all(_same_space([_weighted(samples[o])[0] for o in g], [best["poses"][o] for o in g],
                                     [s["poses"][o] for o in g]) for g in alike.values()):
            continue                                # alike parts swapped between their places: the same build
        if moved and tuple(moved) not in seen:
            seen.add(tuple(moved))
            out.append({"parts": moved, "moved_mm": by, "score": round(float(s["score"]), 3),
                        "chosen_score": round(float(best["score"]), 3),
                        "agreeing": len(s.get("agreeing", [])), "chosen_agreeing": len(best.get("agreeing", [])),
                        "named": s.get("named", 0), "chosen_named": best.get("named", 0)})
            if moves is not None:   # every part this tree puts elsewhere, as a move on top of the chosen pose
                moves.append(None if set(s["poses"]) != set(best["poses"]) else   # other parts: not one move
                             {o: s["poses"][o] @ np.linalg.inv(best["poses"][o]) for o in best["poses"]
                              if not np.allclose(s["poses"][o], best["poses"][o])})
    return out


LOOK_DECIMALS = 2       # the distances between a part's volumes in its look: rounded to 0.01 mm
LOOK_AREA_DECIMALS = 1  # a volume's surface area in its part's look: rounded to 0.1 mm2


def part_looks(project) -> dict:
    """Part -> how it prints, for ``close_alternatives``: each model volume's filament (colour, material and
    profile: a TPU insert is not a PLA one of the same colour), painting (``painted_volumes``) and, in a part of
    several volumes, the printed surface it adds and where it sits among the others, in the part's own order. Alike
    parts look alike only when they print alike volume for volume, each filament in the same place.

    The place is read from the placed surface, never from how a file encodes it: each volume's surface area and
    principal second moments (its shape) and the distances from its surface centroid to the other volumes' (area-weighted, so the triangulation and unused
    vertices do not count; in millimetres as placed, so an offset, turn or scale baked into the vertices and one
    carried by the component transform are the same). Distances do not tell a layout from its mirror image."""
    paint = painted_volumes(project)
    looks: dict = {}
    members: dict = {}
    for v in project.volumes:
        if v.is_model:
            fil = project.filament(v.extruder)
            looks.setdefault(v.object_id, []).append((
                str(fil.get("colour") or v.extruder).upper(), fil.get("type"), fil.get("profile"),
                paint.get((v.member, v.part_id))))
            members.setdefault(v.object_id, []).append(v)
    for o, volumes in members.items():
        if len(volumes) > 1:                    # a part of one volume has no layout: its surface is not read
            surfaces = [_placed_surface(getattr(v, "mesh", None), v.component_matrix) for v in volumes]
            centres = np.array([c for c, _ in surfaces])
            gaps = np.round(np.linalg.norm(centres[:, None] - centres[None], axis=2), LOOK_DECIMALS)
            looks[o] = [look + (shape, tuple(gaps[i].tolist()))
                        for i, (look, (_, shape)) in enumerate(zip(looks[o], surfaces))]
    return looks


def _placed_surface(mesh, matrix) -> tuple[np.ndarray, tuple]:
    """(area-weighted surface centroid, shape) of a volume's mesh placed by ``matrix``: the shape is its surface
    area and the principal second moments of that surface about its centroid (exact per triangle, so independent of
    the triangulation and of how the volume is turned). Without a mesh: its placed origin and no shape."""
    m = np.asarray(matrix, float)
    faces = None if mesh is None else np.asarray(mesh.faces)
    if faces is None or not len(faces):
        return m[:3, 3].copy(), ()
    vertices = np.asarray(mesh.vertices, float) @ m[:3, :3].T + m[:3, 3]
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    total = float(areas.sum())
    if total <= 0:
        return vertices[np.unique(faces)].mean(axis=0), ()
    centre = (areas[:, None] * (a + b + c) / 3.0).sum(axis=0) / total
    a, b, c = a - centre, b - centre, c - centre
    s = a + b + c
    outer = lambda p: p[:, :, None] * p[:, None, :]                              # noqa: E731
    moments = np.einsum("i,ijk->jk", areas / 12.0, outer(a) + outer(b) + outer(c) + outer(s)) / total
    return centre, (round(total, LOOK_AREA_DECIMALS),
                    tuple(np.round(np.linalg.eigvalsh(moments), LOOK_DECIMALS).tolist()))


def painted_volumes(project) -> dict:
    """(member, resource id) -> a digest of the volume's per-triangle painting (Bambu's ``paint_color`` and the
    like), for the volumes that carry any: a painted part does not print in its one filament colour, and two alike
    parts painted differently look different. Empty, without reading the members, when nothing is painted."""
    from ..threemf.assembled_writer import triangle_extras_in
    from .photos import painted
    path = getattr(project, "path", None)
    if path is None or not painted(str(path)):
        return {}
    wanted: dict = {}
    for v in project.volumes:
        if v.is_model:
            wanted.setdefault(v.member, set()).add(v.part_id)
    out = {}
    with zipfile.ZipFile(path) as z:
        for member, ids in wanted.items():
            data = z.read(member)
            for i in ids:
                extras = triangle_extras_in(data, i)
                if extras is not None:
                    out[(member, i)] = hashlib.sha1(b"\n".join(extras)).hexdigest()
            del data
    return out


RESEAT_WIDTH = 0.75     # share of a part's narrowest width it must move on its host to count as in another socket


def _doubtful(state: dict) -> int:
    """How many of a tree's edges the verdict doubts: weak ones (``weak_edges``) and joints under TRUSTED_JOINT
    (``untrusted_joints``)."""
    return len(weak_edges(state["edges"])) + len(untrusted_joints(state["edges"]))


def _same_space(pts: list, before: list, after: list) -> bool:
    """Whether parts' surface samples ``pts`` posed by ``after`` fill the space they fill posed by ``before``, taken
    together (both ways, 95th percentile, less the samples' own spacing, within AMBIGUOUS_MM): two alike eyes
    swapped between their sockets build the same model."""
    a = np.vstack([p @ M[:3, :3].T + M[:3, 3] for p, M in zip(pts, before)])
    b = np.vstack([p @ N[:3, :3].T + N[:3, 3] for p, N in zip(pts, after)])
    ta, tb = cKDTree(a), cKDTree(b)
    gap = max(np.percentile(tb.query(a)[0], 95), np.percentile(ta.query(b)[0], 95))
    spacing = max(np.percentile(ta.query(a, k=2)[0][:, 1], 95), np.percentile(tb.query(b, k=2)[0][:, 1], 95)) \
        if len(a) > 1 else 0.0
    return gap - spacing <= TREE.ambiguous_mm


def _surface_moved(pts: np.ndarray, M: np.ndarray, N: np.ndarray) -> float:
    """How far a part's surface samples posed by ``N`` lie from the same part posed by ``M`` (both ways, 95th
    percentile), less the samples' own spacing: about 0 when the two poses differ only by a symmetry of the part."""
    if np.allclose(M, N):
        return 0.0
    a, b = pts @ M[:3, :3].T + M[:3, 3], pts @ N[:3, :3].T + N[:3, 3]
    ta, tb = cKDTree(a), cKDTree(b)
    gap = max(np.percentile(tb.query(a)[0], 95), np.percentile(ta.query(b)[0], 95))
    spacing = np.percentile(ta.query(a, k=2)[0][:, 1], 95) if len(a) > 1 else 0.0
    return float(max(gap - spacing, 0.0))


def _reaches_root(edge: dict, state: dict) -> bool:
    """An edge belongs to the chosen tree when its child ended up on the root (sub-assembly edges of units that
    never got attached are not part of the assembly)."""
    return state["owner"].get(edge["child"]) == -1


def _field(mesh: Mesh, cutters: list = ()):
    from ..mesh.sdf import SDF
    from .recess import _fingerprint
    f = SDF(mesh, voxel=max(0.25, float(mesh.extents.max()) / 200.0))
    if not len(cutters):
        return f
    return _CutField(f, SDF(Mesh.concatenate(list(cutters)), voxel=f.voxel),
                     ("cut",) + tuple(_fingerprint(c) for c in cutters))


class _CutField:
    """A part's material as a signed distance: its solid minus its own negative volumes. Called like an SDF; the
    grid (``field``, ``lo``, ``voxel``, ``shape``) is the solid's, with the cutters' space marked outside."""

    def __init__(self, solid, cut, cut_key: tuple):
        self.solid, self.cut = solid, cut
        self.voxel, self.lo, self.shape = solid.voxel, solid.lo, solid.shape
        self.closed = solid.closed
        self.cut_key = cut_key                     # the cutters' content and placement: keys the feature cache
        self._grid = None
        self._negative = None

    def __call__(self, q):
        q = np.asarray(q, float)
        return np.maximum(self.solid(q), -self.cut(q))

    def reads(self, q, rows: int) -> list:
        """``self(block)`` for each block of ``rows`` points, read in one pass (``SDF.reads``)."""
        q = np.asarray(q, float)
        return [np.maximum(a, -b) for a, b in zip(self.solid.reads(q, rows), self.cut.reads(q, rows))]

    def _slices(self):
        """The material grid one z slice at a time (k, values): the full grid of points is large."""
        ii, jj = np.meshgrid(np.arange(self.shape[0]), np.arange(self.shape[1]), indexing="ij")
        for k in range(self.shape[2]):
            pts = self.lo + np.stack([ii, jj, np.full_like(ii, k)], -1).reshape(-1, 3) * self.voxel
            g = self.solid.field[:, :, k].copy()
            g[...] = np.maximum(g, -self.cut(pts).reshape(ii.shape))
            yield k, g

    @property
    def field(self):
        """The material grid. Kept once built: a part's feature search reads it again; a long-lived part field
        (the graph's) asks only ``negative_voxels``, which keeps no second grid."""
        if self._grid is None:
            g = np.empty_like(self.solid.field)
            for k, s in self._slices():
                g[:, :, k] = s
            self._grid = g
        return self._grid

    def negative_voxels(self) -> int:
        """``(self.field < 0).sum()``, counted slice by slice without holding the grid."""
        if self._negative is None:
            self._negative = int((self._grid < 0).sum()) if self._grid is not None else \
                sum(int((s < 0).sum()) for _, s in self._slices())
        return self._negative


def _negative_voxels(field) -> int:
    """Voxels of a field's grid inside its material (a part field with cutters counts without keeping its grid)."""
    return field.negative_voxels() if isinstance(field, _CutField) else int((field.field < 0).sum())


FEATURE_CELLS = 250       # most voxels across a piece's feature grid (memory: an EDT runs on it)


def _split(mesh: Mesh) -> list:
    from .contact import connected_pieces
    return connected_pieces(mesh)

def _piece_pegs(mesh: Mesh, cutters: list) -> list:
    """Pegs found piece by piece, each at its own feature resolution (a pin on a large part, or on one of an
    object's far-apart pieces, is not lost to a grid sized by the whole object), cutters subtracted."""
    return [p for piece, f, _ in _piece_fields(mesh, list(cutters)) for p in pegs(piece, f)]


def _feature_key(f) -> tuple:
    return (tuple(np.round(f.centre, 1)), tuple(np.round(f.axis, 2)), round(float(f.volume), 1))


def boundary_samples(mesh: Mesh, cutters, n: int, seed: int = 0) -> tuple:
    """(samples, area each stands for) of a part's material boundary: its solid's faces outside its own cutters,
    plus each cutter's wall inside the solid and inside no other cutter. Without cutters: ``area_samples``
    unchanged, each standing for an equal share of the area."""
    pts, faces = area_samples(mesh, n, seed=seed, return_faces=True)
    cutters = list(cutters or ())
    # an object of several overlapping volumes: a piece's faces inside another piece are buried, not boundary
    keep, pieces = _unburied(mesh, pts, faces)
    if not cutters and keep.all():
        return pts, np.full(len(pts), float(mesh.area) / n)
    if cutters:
        keep[keep] = _outside_cutters(pts[keep], cutters)
    pts = pts[keep]
    parts, weights = [pts], [np.full(len(pts), float(mesh.area) / n)]
    inside = _inside_material(mesh, pieces) if cutters else None
    for i, c in enumerate(cutters):
        m = int(min(n, max(50, round(n * float(c.area) / max(float(mesh.area), 1e-9)))))
        w = area_samples(c, m, seed=seed + 1 + i)
        w = w[inside.contains(w)]
        others = [e for j, e in enumerate(cutters) if j != i]
        if others and len(w):                    # inside another cutter it is open space, not a wall
            w = w[_outside_cutters(w, others)]
        parts.append(w)
        weights.append(np.full(len(w), float(c.area) / m))
    pts, wt = np.vstack(parts), np.concatenate(weights)
    order = np.random.default_rng(seed).permutation(len(pts))     # any prefix is a fair subsample
    return pts[order], wt[order]


def shared_volume(mesh, field, pose, other, other_pose, depth: float = None, n: int = 20000) -> float:
    """Share of a part's material deeper than ``depth`` (sampled in its own frame, ``mesh`` its bounds) that is that
    deep inside the other part too, both as posed: solids that coincide put no surface sample inside each other,
    but their volumes are one."""
    depth = EVID.collide_depth if depth is None else depth
    lo, hi = mesh.bounds
    pts = np.random.default_rng(31).uniform(lo, hi, (n, 3))
    pts = pts[field(pts) < -depth]
    if not len(pts):
        return 0.0
    w = pts @ pose[:3, :3].T + pose[:3, 3]
    return float((other((w - other_pose[:3, 3]) @ other_pose[:3, :3]) < -depth).mean())


def audit_collisions(poses: dict, fields: dict, samples: dict, names: dict, apart=lambda a, b: False,
                     split=None):
    """Every pair of placed parts, root members and jointed pairs included: the share of one part's surface deeper
    than AUDIT_DEPTH inside the other, kept when above COLLIDE_SHARE (a press-fit pin bites into its pocket by
    less than PLUG_BITE, well within AUDIT_DEPTH). ``apart(a, b)``: a pair audited elsewhere, skipped here.
    ``split(a, b)``: pairs reported in a second list, returned with the first (one pass for both); a pair whose
    surface is nowhere near the other's material (``_near_material``) is not read. A pair whose surfaces pass but
    that shares volume (``_inner_share``: two identical dowels placed one on the other) is a collision too
    (``volume``: the share of the part's volume inside the other)."""
    ids = list(poses)
    out, other = [], []
    for a in ids:
        Ma = poses[a]
        pw, wt = _posed(samples[a], Ma)
        inner: dict = {}                                       # drawn once for ``a``, None (too thin) included
        for b in ids:
            if a == b or apart(a, b):
                continue
            Mb = poses[b]
            local = (pw - Mb[:3, 3]) @ Mb[:3, :3]
            if not _near_material(local, fields[b]):
                continue
            d = fields[b](local)
            deep = d < -EVID.audit_depth
            share = float(wt[deep].sum() / wt.sum())          # of the material surface's area
            hit = {}
            if share <= TREE.collide_share:
                vol = _inner_share(_inner_of(a, fields, samples, inner), Ma, fields[b], Mb)
                if vol > TREE.collide_share:
                    hit = {"volume": round(vol, 4)}
            if share > TREE.collide_share or hit:
                (other if split is not None and split(a, b) else out).append(
                    {"part": f"{names.get(a, a)}#{a}", "other": f"{names.get(b, b)}#{b}",
                     "share": round(share, 4), "max_depth_mm": round(float(-d.min()), 2), **hit})
    if split is not None:
        return sorted(out, key=lambda c: -c["share"]), sorted(other, key=lambda c: -c["share"])
    return sorted(out, key=lambda c: -c["share"])


def open_pegs(node: Node, others_field) -> list[Peg]:
    """The pegs of a placed part that are not already inside another part."""
    return [g for g in node.pegs if float((others_field(g.points) < 0).mean()) <= FEAT.open_max_fill]


def own_score(edge: dict) -> float:
    """An edge's score before any structure bonus: what its own evidence is worth."""
    return edge["score"] - (TREE.twin_bonus if "structure" in (edge.get("evidence") or {}) else 0)


def bare_cut(edge: dict) -> bool:
    """A cut edge whose faces carry no pocket or peg meeting across them, that meets on no other face, whose turn
    the source file does not bear out (``saved_turn``, or ``layout_kept``: a layout that kept every part's orientation
    and a cut keeping it) and whose child is not held in a seat (``in_seat``): two flat faces of the same outline prove
    no cut on their own (two boxes share a face size), unless the fit is a fingerprint (``fingerprint_cuts``: a long
    outline matched very closely, by no other face nearly as well)."""
    ev = edge.get("evidence") or {}
    return edge["source"] == "cut" and not (ev.get("connector") or ev.get("faces_met") or ev.get("saved_turn")
                                            or ev.get("seated") or ev.get("layout_kept") or ev.get("fingerprint"))


# an import piece's name with Studio's suffix for an edit after its number (_A, _B, _Boolean): a cut or Boolean
# re-centred it
EDITED_PIECE = re.compile(r"\.(?:stl|obj|3mf|step|stp|ply|amf|off|glb|gltf)_\d+[_\- ].+$", re.IGNORECASE)


def saved_turn(c: int, p: int, R: np.ndarray, pose: dict, saved: dict, files: dict, names: dict) -> Optional[float]:
    """Degrees between the turn a cut pose ``R`` gives the child ``c`` relative to its parent ``p`` and the turn the
    saved view gives them (None when it says nothing). Only for a child that is a piece of the parent's import which
    Studio edited (its name carries a cut or Boolean suffix after the piece number): the edit re-centred it, so its
    saved offset says nothing, but it kept the orientation its import gave it, and a pose that reproduces that turn
    is borne out by the source file (a fly's thorax cut from its body, set back on it face to face, the right way
    round of the two its outline allows). An unedited piece's offset places it already, so pieces of one file that
    merely share a turn (all of a file's pieces do) prove nothing. Scale is stripped (the polar rotation) first."""
    if not (files.get(c) and files.get(c) == files.get(p) and c in saved and p in saved
            and EDITED_PIECE.search(names.get(c) or "")):
        return None
    from .saved import _rotation
    want = _rotation(saved[p][0][:3, :3]).T @ _rotation(saved[c][0][:3, :3])
    got = _rotation(pose[p][:3, :3]).T @ R @ _rotation(pose[c][:3, :3])
    return float(np.degrees(np.arccos(np.clip((np.trace(got.T @ want) - 1) / 2, -1, 1))))


def empty_plug(edge: dict) -> bool:
    """A peg-in-pocket joint whose peg fills (almost) none of the pocket: contact and lining around a pocket the
    peg is not in prove no joint, however well they score."""
    ev = edge.get("evidence") or {}
    if edge["source"] != "joint" or ev.get("kind") not in ("peg-pocket", "pocket-peg"):
        return False
    fill = ev.get("fill_parent_pocket") if ev["kind"] == "peg-pocket" else ev.get("fill_child_pocket")
    return fill is not None and fill < TREE.plug_fill


def proven(edge: dict) -> bool:
    """An edge whose evidence holds its part on its own: a rod's meeting whose ends meet something, or a solid
    joint, saved pose or cut with a pocket or peg. Resting contact, however broad, is the last resort and no proof,
    unless the part rests in a seat that closes round it (``in_seat``: a faceplate over the helmet's front)."""
    if edge["source"] == "bridge":
        return _rod_meets(edge)
    if (edge.get("evidence") or {}).get("rests_on_figure") and not edge["evidence"].get("seated"):
        return False                    # inferred after the tree from where the part fits best (``rest_on_figure``)
    return ((edge["source"] != "contact" or bool((edge.get("evidence") or {}).get("seated")))
            and not bare_cut(edge) and not empty_plug(edge) and not unwitnessed(edge) and own_score(edge) >= TREE.solid)


def weak_edges(edges: list) -> list:
    """The tree's edges weaker than SOLID (before any structure bonus), cut edges with no pocket or peg meeting
    across them, and peg joints whose peg fills no pocket (``empty_plug``): evidence that cannot hold a part on its own, so a tree built on one is a judgment, never solved. A
    rod's meeting is geometry and stands apart, when its end meets something there (``rod_end_site``)."""
    return [e for e in edges
            if (not _rod_meets(e) if e["source"] == "bridge"
                else own_score(e) < TREE.solid or bare_cut(e) or empty_plug(e) or unwitnessed(e)
                or bool((e.get("evidence") or {}).get("rests_on_figure") and not e["evidence"].get("seated")))]


def untrusted_joints(edges: list) -> list:
    """The tree's joints that are solid (they anchor the search) but score under TRUSTED_JOINT: the verdict names
    them so a reviewer can check their placements."""
    weak = {id(e) for e in weak_edges(edges)}
    return [e for e in edges if e["source"] == "joint" and id(e) not in weak and own_score(e) < TREE.trusted_joint]


def riders(edges: list, root: list[int], edge: dict) -> list[int]:
    """Other parts that lose every path to a root if this attachment is removed.

    Follow both directions because either endpoint of a bridge can face the root.
    Report nearer parts first. The edge must be the actual record from ``edges``.
    """
    adjacent = {}
    for link in edges:
        child, parent = link["child"], link["parent"]
        adjacent.setdefault(child, []).append((parent, link))
        adjacent.setdefault(parent, []).append((child, link))

    def reachable(skip):
        queue = deque(root)
        seen = set(root)
        while queue:
            for other, link in adjacent.get(queue.popleft(), ()):
                if link is skip or other in seen:
                    continue
                seen.add(other)
                queue.append(other)
                yield other

    independent = set(reachable(edge))
    independent.update((edge["parent"], edge["child"]))
    return [part for part in reachable(None) if part not in independent]


def _rod_meets(edge) -> bool:
    """A rod's meeting whose end meets a pocket, a peg or a flat face (edges recorded before ``meets`` count)."""
    ev = edge["evidence"] if isinstance(edge, dict) else edge.evidence
    return (ev or {}).get("meets", "") is not None


# ---------------------------------------------------------------------------------------------------------------
# Cut faces left apart: the two faces of one cut, both bare in the assembled result
# ---------------------------------------------------------------------------------------------------------------


def _frame(n: np.ndarray) -> tuple:
    u = np.cross(n, [1.0, 0, 0]) if abs(n[0]) < 0.9 else np.cross(n, [0, 1.0, 0])
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def _shattered(m, n, a, lab, area, f1, f2, min_area) -> list:
    """Flat faces a mesh broke into pieces each under ``min_area``: a cut cap whose triangles include slivers
    (normals of near-zero-area triangles point anywhere) and flipped ones (a hand's wrist). Pieces of at least
    FLAT_SHARD_MM2 in one plane are joined across every triangle whose corners all lie within FLAT_EXACT_MM of that
    plane, so close that only an exactly flat face (not a curved one) has any. One region per joined face of at
    least ``min_area``, its planes the pieces it joined; faces whole already are left as they were."""
    shards = np.flatnonzero((area >= CUT.flat_shard_mm2) & (area < min_area))
    if len(shards) < 2:
        return []
    k = len(area)
    rn = np.zeros((k, 3))
    np.add.at(rn, lab, n * a[:, None])
    rp = np.zeros((k, 3))
    np.add.at(rp, lab, m.triangles_center * a[:, None])
    rn, rp = rn[shards], rp[shards] / area[shards, None]
    rn /= np.maximum(np.linalg.norm(rn, axis=1, keepdims=True), 1e-12)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    shard_of = {int(r): j for j, r in enumerate(shards)}

    def grown(tris):
        # the triangles on the plane fitted to ``tris``' corners (a turned part's coordinates tilt its pieces' mean
        # normal a little), connected to them: None when ``tris`` are not one plane
        q = m.vertices[np.unique(m.faces[tris])]
        mid = q.mean(0)
        nrm = np.linalg.svd(q - mid, full_matrices=False)[2][2]
        if np.abs((q - mid) @ nrm).max() >= CUT.flat_exact_mm:
            return None
        # one plane's triangles and their connected pieces are found once: every later piece whose corners lie on
        # a plane already split reads its own piece there (hundreds of pads on one plane cost one pass, not one each)
        # each plane is kept as its own triangles (sorted) and their piece labels, not as arrays over the whole
        # mesh: a figure with hundreds of planes would otherwise hold hundreds of mesh-length arrays
        for pmid, pnrm, on, cl in planes:
            if (np.abs((q - pmid) @ pnrm).max() < CUT.flat_exact_mm / 2 and abs(float(nrm @ pnrm)) > np.cos(np.radians(CUT.flat_deg))):
                at = np.minimum(np.searchsorted(on, tris), len(on) - 1)
                if (on[at] == tris).all():
                    break
        else:
            mask = (np.abs((m.vertices - mid) @ nrm) < CUT.flat_exact_mm)[m.faces].all(1)
            mask[tris] = True
            both = mask[f1] & mask[f2]
            _, labels = connected_components(coo_matrix((np.ones(int(both.sum())), (f1[both], f2[both])),
                                                        shape=(len(mask),) * 2), directed=False)
            on = np.flatnonzero(mask)
            cl = labels[on]
            del mask, both, labels
            planes.append((mid, nrm, on, cl))
            at = np.searchsorted(on, tris)
        return on[np.isin(cl, np.unique(cl[at]))]
    planes = []
    used, out = set(), []
    for i in np.argsort(-area[shards]):
        if i in used:
            continue
        # a cheap first look: other pieces in its plane, either winding (``flat_faces`` turns them to its largest)
        same = np.flatnonzero((np.abs(rn @ rn[i]) > np.cos(np.radians(CUT.flat_deg)))
                              & (np.abs((rp - rp[i]) @ rn[i]) < CUT.flat_mm))
        if len(same) < 2 or area[shards[same]].sum() < min_area / 2:
            continue
        # grown from this piece alone, then refitted to all it reached: two faces near one plane but apart stay two
        idx = grown(np.flatnonzero(lab == shards[i]))
        idx = None if idx is None else grown(idx)
        if idx is None:
            continue
        labels = np.unique(lab[idx])
        used.update(shard_of[int(r)] for r in labels if int(r) in shard_of)
        if (area[labels] >= min_area).any():
            continue                    # a face whole already, a few flipped specks in it: it stands as it is
        pieces = frozenset(int(r) for r in labels if int(r) in shard_of)
        if len(pieces) > 1 and a[idx].sum() >= min_area:
            out.append((idx, pieces))
    return out


def flat_faces(mesh: Mesh, cutters: list = (), min_area: float = None, bent: bool = False) -> list[dict]:
    """The part's flat faces of at least ``min_area`` (FLAT_MIN_MM2): connected triangles in one plane. Each with its
    outward normal, a point on it, area, outline (its boundary edges, outer and holes) and samples of its area. A
    face mostly inside the part's own cutters is not material boundary and is left out. ``bent``: neighbouring
    faces bent against each other by at most FLAT_MERGE_DEG (a belt's top sculpted as two planes) are also offered
    as one face, after the single ones (whose indices stay as they were), for cut faces to match."""
    min_area = CUT.flat_min_mm2 if min_area is None else min_area
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    m = mesh.merged(5)
    F, n, a, c = m.faces, m.face_normals, m.area_faces, m.triangles_center
    if not len(F):
        return []
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    fid = np.tile(np.arange(len(F)), 3)
    key = e[:, 0].astype(np.int64) * (len(m.vertices) + 1) + e[:, 1]
    o = np.argsort(key, kind="stable")
    same = key[o][1:] == key[o][:-1]
    f1, f2 = fid[o][:-1][same], fid[o][1:][same]
    ok = ((np.einsum("ij,ij->i", n[f1], n[f2]) > np.cos(np.radians(CUT.flat_deg)))
          & (np.abs(np.einsum("ij,ij->i", n[f1], c[f2] - c[f1])) < CUT.flat_mm) & (a[f1] > 1e-9) & (a[f2] > 1e-9))
    k, lab = connected_components(coo_matrix((np.ones(int(ok.sum())), (f1[ok], f2[ok])), shape=(len(F),) * 2),
                                  directed=False)
    area = np.bincount(lab, weights=a, minlength=k)
    # each region's triangles, ascending (as ``np.flatnonzero(lab == r)``), found in one sort: a mesh of a million
    # triangles may have as many regions
    order = np.argsort(lab, kind="stable")
    cuts = np.searchsorted(lab[order], np.arange(k + 1))

    def faces_of(r):
        return order[cuts[r]:cuts[r + 1]]
    regions = [(faces_of(r), frozenset([int(r)])) for r in np.flatnonzero(area >= min_area)]
    regions += _shattered(m, n, a, lab, area, f1, f2, min_area)
    # a cut face bent a little along a seam (a belt's top, sculpted in two planes) is also offered whole: neighbouring
    # faces within FLAT_MERGE_DEG of each other, each at least a quarter of ``min_area``, joined into one
    part = np.flatnonzero(area >= min_area / 4)
    if bent and len(part) > 1:
        rn = np.zeros((k, 3))
        np.add.at(rn, lab, n * a[:, None])
        rn /= np.maximum(np.linalg.norm(rn, axis=1, keepdims=True), 1e-12)
        big = np.zeros(k, bool)
        big[part] = True
        l1, l2 = lab[f1], lab[f2]
        nb = (l1 != l2) & big[l1] & big[l2]
        nb &= np.einsum("ij,ij->i", rn[l1], rn[l2]) > np.cos(np.radians(CUT.flat_merge_deg))
        if nb.any():
            j, jl = connected_components(coo_matrix((np.ones(int(nb.sum())), (l1[nb], l2[nb])), shape=(k, k)),
                                         directed=False)
            # each joined face's members (ascending, as ``np.flatnonzero((jl == g) & big)``), in one sort
            bigs = np.flatnonzero(big)
            bigs = bigs[np.argsort(jl[bigs], kind="stable")]
            ends = np.searchsorted(jl[bigs], np.arange(j + 1))
            for g in np.flatnonzero(np.diff(ends) >= 2):
                members = bigs[ends[g]:ends[g + 1]]
                if area[members].sum() < min_area:
                    continue
                # the whole face within FLAT_MERGE_DEG of one plane, not only each neighbour of the next (the facets
                # of a finely tessellated cylinder each differ by less)
                mean = (rn[members] * area[members, None]).sum(0)
                if np.linalg.norm(mean) < 1e-9:
                    continue
                if np.min(rn[members] @ (mean / np.linalg.norm(mean))) >= np.cos(np.radians(CUT.flat_merge_deg)):
                    regions.append((np.sort(np.concatenate([faces_of(r) for r in members])),
                                    frozenset(int(r) for r in members)))
    rng = np.random.default_rng(0)
    out = []
    for idx, planes in regions:
        w = a[idx]
        # a joined face's flipped triangles (``_shattered``) turn to its largest piece's side before they count
        big = faces_of(max(planes, key=lambda r: area[r]))
        ref = (n[big] * a[big, None]).sum(0)
        nn = n[idx] * np.where(n[idx] @ ref < 0, -1.0, 1.0)[:, None]
        normal = (nn * w[:, None]).sum(0)
        normal /= np.linalg.norm(normal)
        tri = m.vertices[F[idx]]
        pick = rng.choice(len(idx), CUT.flat_samples, p=w / w.sum())
        uu, vv = rng.random(CUT.flat_samples), rng.random(CUT.flat_samples)
        flip = uu + vv > 1
        uu[flip], vv[flip] = 1 - uu[flip], 1 - vv[flip]
        t = tri[pick]
        pts = t[:, 0] + uu[:, None] * (t[:, 1] - t[:, 0]) + vv[:, None] * (t[:, 2] - t[:, 0])
        if len(cutters) and _outside_cutters(pts, list(cutters)).mean() < 0.5:
            continue
        fe = np.sort(np.concatenate([F[idx][:, [0, 1]], F[idx][:, [1, 2]], F[idx][:, [2, 0]]]), 1)
        u_, cnt = np.unique(fe, axis=0, return_counts=True)
        b = u_[cnt == 1]                                 # edges of one triangle of the face: its outline
        p, q = m.vertices[b[:, 0]], m.vertices[b[:, 1]]
        L = np.linalg.norm(q - p, axis=1)
        steps = np.maximum(1, np.ceil(L / CUT.outline_step)).astype(int)
        s = np.concatenate([(np.arange(j) + 0.5) / j for j in steps])
        j = np.repeat(np.arange(len(b)), steps)
        line = p[j] + s[:, None] * (q[j] - p[j])
        centre = pts.mean(0)
        u, v = _frame(normal)
        out.append({"planes": planes,      # the planes it is made of: a bent face shares them with its own planes
                    "normal": normal, "centre": centre, "area": float(w.sum()), "length": float(L.sum()),
                    "outline": np.stack([(line - centre) @ u, (line - centre) @ v], 1), "samples": pts,
                    "frame": (u, v), "triangles": np.stack([(tri - centre) @ u, (tri - centre) @ v], -1)})
    return out


def cut_face_min(area: float) -> float:
    """The smallest flat face of a part of ``area`` mm2 of material boundary (``boundary_samples``' weights: faces
    buried where its volumes overlap left out) compared as a possible cut face: FLAT_MIN_MM2, or on a part too small
    for that (a fly whose body and thorax were cut apart, faces of 7 mm2) CUT_FACE_SHARE of its surface, never under
    CUT_FACE_MIN_MM2."""
    return min(CUT.flat_min_mm2, max(CUT.cut_face_min_mm2, CUT.cut_face_share * float(area)))


def small_faces(W: dict, Wc: dict, faces: dict, floor: dict, low: float) -> dict:
    """Each part's ``faces`` followed by the flat faces its own floor (``floor``, from ``cut_face_min``) left out,
    down to the smallest a face of ``low`` mm2 is compared with (SEAT_AREA smaller, never under CUT_FACE_MIN_MM2);
    a face already there (the same planes) is not repeated, while one plane of a bent face already there is
    offered on its own, as ``flat_faces`` offers both."""
    least = max(CUT.cut_face_min_mm2, (1 - CUT.seat_area) * low)
    out = {}
    for o, own in faces.items():
        extra = []
        if least < floor[o]:
            have = {g.get("planes") for g in own}
            extra = [f for f in flat_faces(W[o], Wc[o], min_area=least, bent=True)
                     if f["area"] < floor[o] and f.get("planes") not in have]
        out[o] = own + extra
    return out


def cover_touch(face: dict) -> float:
    """How near another part's material must come to a face's lifted samples to cover it: ROOT_TOUCH_MM, and on a
    face under FLAT_MIN_MM2 less in proportion to its size (a fly's wings, a millimetre off its body's cut face,
    do not cover that 7 mm2 face; they sit beside the thorax that does)."""
    return LAYOUT.root_touch_mm * min(1.0, float(np.sqrt(face["area"] / CUT.flat_min_mm2)))


def _lengths_differ(a: dict, b: dict, share: float = None) -> bool:
    """Two faces' outline lengths too far apart for one cut (OUTLINE_LENGTH; SEAT_LENGTH for a seat's looser
    pairing). Faces under FLAT_MIN_MM2 are not
    compared so: a small face's outline is dominated by its triangles' steps (a fly's 7 mm2 faces, one finely
    tessellated, measure 11 and 13.6 mm round the same shape), and their outline fit decides alone."""
    share = CUT.outline_length if share is None else share
    if max(a["area"], b["area"]) < CUT.flat_min_mm2:
        return False
    return abs(a["length"] - b["length"]) > share * max(a["length"], b["length"])


def outline_distance(a: dict, b: dict) -> float:
    """``b`` laid face to face on ``a`` (its outline mirrored, as a face pressed onto another is), turned and
    shifted to fit: the mean distance between the two outlines, per mm of the larger face's size. Two faces of one
    cut fit closely; so do a left and a right part's matching faces, which callers exclude by shape."""
    return outline_fit(a, b)[0]


def outline_fit(a: dict, b: dict) -> tuple:
    """``outline_distance`` and the fit itself: (distance, R, t) with ``R @ (x, -y) + t`` taking a point of
    ``b``'s face (in its own face coordinates) onto ``a``'s face coordinates."""
    return OutlineSearch(a, b).best()


def _spun(th: float) -> np.ndarray:
    return np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])


def _angle_gap(a: float, b: float) -> float:
    return abs((a - b + np.pi) % (2 * np.pi) - np.pi)


OUTLINE_BATCH = 1 << 19   # outline points refined at once (all starts together), so memory stays bounded


class OutlineSearch:
    """``b``'s face laid on ``a``'s (``outline_fit``), searched once: the coarse spins are scored on creation, the
    best fit is refined on first use, and ``alternatives`` refines further spins from the same search."""

    def __init__(self, a: dict, b: dict):
        self.a, self.b = a, b
        self.A, self.B = a["outline"], b["outline"] * [1.0, -1.0]
        self.tree = cKDTree(self.A)
        probe = self.B[::max(1, len(self.B) // 300)]
        self.grid = np.radians(np.arange(0, 360, CUT.outline_spin_deg))
        spun = np.concatenate([probe @ _spun(t).T for t in self.grid])           # every coarse spin in one query
        self.cost = self.tree.query(spun)[0].reshape(len(self.grid), len(probe)).mean(1)
        self._best = None

    def refine(self, th: float) -> tuple:
        """(distance, R, t) refined by closest points in the plane from the spin ``th``."""
        return self.refine_many([th])[0]

    def refine_many(self, ths) -> list:
        """``refine`` from each spin of ``ths``, all at once: each step queries the closest points of every start
        together and fits each start's turn in closed form (a plane rotation needs no SVD)."""
        ths = np.asarray(list(ths), float)
        if not len(ths):
            return []
        S, n = len(ths), len(self.B)
        per = max(1, OUTLINE_BATCH // max(n, 1))       # starts at once, so many starts on a detailed face stay bounded
        if S > per:
            return [fit for k in range(0, S, per) for fit in self.refine_many(ths[k:k + per])]
        R = np.stack([np.stack([np.cos(ths), -np.sin(ths)], -1), np.stack([np.sin(ths), np.cos(ths)], -1)], 1)
        t = np.zeros((S, 2))
        for _ in range(15):
            q = self.B @ R.transpose(0, 2, 1) + t[:, None]
            P = self.A[self.tree.query(q.reshape(-1, 2))[1]].reshape(S, n, 2)
            mq, mp = q.mean(1), P.mean(1)
            H = np.einsum("sni,snj->sij", q - mq[:, None], P - mp[:, None])
            a = np.arctan2(H[:, 0, 1] - H[:, 1, 0], H[:, 0, 0] + H[:, 1, 1])
            dR = np.stack([np.stack([np.cos(a), -np.sin(a)], -1), np.stack([np.sin(a), np.cos(a)], -1)], 1)
            R, t = dR @ R, (dR @ (t - mq)[:, :, None])[:, :, 0] + mp
        out = []
        for k in range(S):
            q = self.B @ R[k].T + t[k]
            d = 0.5 * (self.tree.query(q)[0].mean() + cKDTree(q).query(self.A)[0].mean())
            out.append((float(d / np.sqrt(max(self.a["area"], self.b["area"]))), R[k], t[k]))
        return out

    def best(self) -> tuple:
        if self._best is None:
            self._best = self.refine(self.grid[int(np.argmin(self.cost))])
        return self._best

    def unique(self, within: float) -> bool:
        """Whether no spin but the best fits within ``within``: every local minimum of the coarse spin cost (none
        pruned, none capped) is refined, and one refining elsewhere than the best (another turn or place) to within
        ``within`` makes the fit not unique (a square or round face fits alike at several)."""
        d, R, t = self.best()
        ang, n = np.arctan2(R[1, 0], R[0, 0]), len(self.grid)
        lows = [k for k in range(n) if self.cost[k] <= min(self.cost[k - 1], self.cost[(k + 1) % n])]
        for d2, R2, t2 in self.refine_many(self.grid[lows]):
            if d2 <= within and (_angle_gap(np.arctan2(R2[1, 0], R2[0, 0]), ang) >= np.radians(1.0)
                                 or np.linalg.norm(t2 - t) >= CUT.outline_step):
                return False
        return True

    def alternatives(self, starts=()) -> list:
        """Fits other than ``best``: at the other spins nearly as good (a square or round face fits at several:
        up to OUTLINE_ALTS, each at least OUTLINE_ALT_GAP_DEG from the others) and from the given ``starts``
        (spins in radians, each refined from there however near the best it lies). Fits that refine to the
        same place are given once."""
        first = self.grid[int(np.argmin(self.cost))]
        coarse, n, low = [first], len(self.grid), float(self.cost.min())
        for k in np.argsort(self.cost, kind="stable"):
            if len(coarse) > CUT.outline_alts or self.cost[k] > CUT.outline_alt_share * low + CUT.outline_step:
                break
            if (self.cost[k] <= min(self.cost[k - 1], self.cost[(k + 1) % n])
                    and all(_angle_gap(self.grid[k], x) >= np.radians(CUT.outline_alt_gap_deg) for x in coarse)):
                coarse.append(self.grid[k])
        tried = list(coarse)
        gap = np.radians(1.0)
        for th in starts:                                # every derived spin, each distinct one once
            if _angle_gap(th, np.asarray(tried)).min() >= gap:
                tried.append(th)
        seen = [self.best()]
        out = []
        for fit in self.refine_many(tried[1:]):
            ang = np.arctan2(fit[1][1, 0], fit[1][0, 0])
            if any(_angle_gap(ang, np.arctan2(f[1][1, 0], f[1][0, 0])) < np.radians(1.0)
                   and np.linalg.norm(fit[2] - f[2]) < CUT.outline_step for f in seen):
                continue
            seen.append(fit)
            out.append(fit)
        return out


def face_to_face(child: dict, parent: dict, R2: np.ndarray, t2: np.ndarray) -> tuple:
    """The rigid move (R, t) pressing ``child``'s flat face onto ``parent``'s: normals opposed, the child's outline
    where ``outline_fit(parent, child)`` laid it (both faces as ``flat_faces`` gives them, in their parts' frames)."""
    (uc, vc), (up, vp) = child["frame"], parent["frame"]
    # the fit mirrors the child's second face axis, so the child's (u, v, n) turn into (u', v', -n_parent),
    # still right-handed
    u2 = R2[0, 0] * up + R2[1, 0] * vp
    v2 = -(R2[0, 1] * up + R2[1, 1] * vp)
    R = np.stack([u2, v2, -parent["normal"]], 1) @ np.stack([uc, vc, child["normal"]], 1).T
    t = parent["centre"] + t2[0] * up + t2[1] * vp - R @ child["centre"]
    return R, t


def _in_triangles(p: np.ndarray, tri: np.ndarray) -> bool:
    """The 2-D point ``p`` lies in one of the 2-D triangles ``tri`` (n, 3, 2)."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]

    def side(x, y):
        return (y[:, 0] - x[:, 0]) * (p[1] - x[:, 1]) - (y[:, 1] - x[:, 1]) * (p[0] - x[:, 0])
    d = np.stack([side(a, b), side(b, c), side(c, a)], 1)
    return bool(np.any(np.all(d >= -1e-9, 1) | np.all(d <= 1e-9, 1)))


def _face_connectors(face: dict, node: Node) -> list[tuple[np.ndarray, float]]:
    """The pockets that open on the face and the pegs that leave it (in the part's frame, like the face), as (mouth
    or base point, radius): on the face's plane, facing out, and inside the face or within the connector's radius
    (plus FACE_CONNECTOR_MM) of the outline. Tested against the face itself, so a small connector on a large face
    is never missed."""
    u, v = face["frame"]
    out = []
    for f, at in [(p, p.mouth) for p in node.ports] + [(g, g.base) for g in node.pegs]:
        if abs(face["normal"] @ (at - face["centre"])) > CUT.face_connector_mm or f.axis @ face["normal"] < 0.8:
            continue
        p = np.array([(at - face["centre"]) @ u, (at - face["centre"]) @ v])
        if (_in_triangles(p, face["triangles"])
                or np.linalg.norm(face["outline"] - p, axis=1).min() <= f.radius + CUT.face_connector_mm):
            out.append((np.asarray(at, float), float(f.radius)))
    return out


def _carries_connector(face: dict, node: Node) -> bool:
    """A pocket opens on the face, or a peg leaves it (``_face_connectors``)."""
    return bool(_face_connectors(face, node))


def parted_faces(meshes: dict, poses: dict, fields: dict, shapes: dict, features, cutters: Optional[dict] = None,
                 names: Optional[dict] = None, floors: Optional[dict] = None) -> list[dict]:
    """Pairs of flat faces on two placed parts that match in outline, are both bare in the assembled result and of
    which at least one carries an open pocket or peg: the two faces of a connector cut, never put back together.

    ``meshes``, ``fields``: each part in its own frame; ``poses``: frame to assembly. ``shapes``: descriptors;
    parts alike in shape (twins, copies) are not paired, their matching faces being mirror or copy images.
    ``features(o)``: the part's Node with the pockets and pegs that nothing fills yet, in the part's frame; it is
    asked for only for parts in a bare matching pair. A face is bare when less than COVER_SHARE of it has another
    placed part within ``cover_touch`` of a point COVER_LIFT off it. An open feature (an eye socket, a decorative
    recess) on a face with no matching face on another part raises nothing. ``floors``: each part's smallest face
    compared (``cut_face_min``, as the cut candidates use), FLAT_MIN_MM2 where not given."""
    names = names or {}
    floors = floors or {}
    ids = list(poses)
    faces = {o: flat_faces(meshes[o], (cutters or {}).get(o, ()), min_area=floors.get(o, CUT.flat_min_mm2)) for o in ids}

    def bare(o, f) -> bool:
        if "bare" not in f:
            M = poses[o]
            q = (f["samples"] + CUT.cover_lift * f["normal"]) @ M[:3, :3].T + M[:3, 3]
            near = np.zeros(len(q), bool)
            for k in ids:
                if k != o:
                    Mk = poses[k]
                    near |= fields[k]((q - Mk[:3, 3]) @ Mk[:3, :3]) < cover_touch(f)
            f["bare"] = float(near.mean()) < CUT.cover_share
        return f["bare"]
    found = []
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if shape_diff(shapes, a, b) <= TREE.twin_diff:
                continue
            for fa in faces[a]:
                for fb in faces[b]:
                    if (abs(fa["area"] - fb["area"]) > CUT.outline_area * max(fa["area"], fb["area"])
                            or _lengths_differ(fa, fb)):
                        continue
                    if not (bare(a, fa) and bare(b, fb)):
                        continue
                    d = outline_distance(fa, fb)
                    if d > CUT.outline_match:
                        continue
                    if not (_carries_connector(fa, features(a)) or _carries_connector(fb, features(b))):
                        continue
                    found.append({"part": f"{names.get(a, a)}#{a}", "face_mm2": round(fa["area"], 1),
                                  "other": f"{names.get(b, b)}#{b}", "other_face_mm2": round(fb["area"], 1),
                                  "outline_distance": round(d, 4)})
    return sorted(found, key=lambda x: x["outline_distance"])


def _inside(p: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Which of the 2-D points ``p`` (n, 2) lie in one of the 2-D triangles ``tri`` (m, 3, 2)."""
    out = np.zeros(len(p), bool)
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    for s in range(0, len(tri), 2000):
        a_, b_, c_ = a[s:s + 2000], b[s:s + 2000], c[s:s + 2000]

        def side(x, y):
            return ((y[None, :, 0] - x[None, :, 0]) * (p[:, None, 1] - x[None, :, 1])
                    - (y[None, :, 1] - x[None, :, 1]) * (p[:, None, 0] - x[None, :, 0]))
        d = np.stack([side(a_, b_), side(b_, c_), side(c_, a_)], -1)
        out |= np.any(np.all(d >= -1e-9, -1) | np.all(d <= 1e-9, -1), 1)
    return out


def _share_on(pts: np.ndarray, face: dict) -> float:
    """Share of the points (in the face's part frame) on the flat face: within MET_PLANE_MM of its plane and
    inside its outline."""
    d = pts - face["centre"]
    u, v = face["frame"]
    near = np.abs(d @ face["normal"]) <= CUT.met_plane_mm
    return float((near & _inside(np.stack([d @ u, d @ v], 1), face["triangles"])).mean())


def _overlap(a: dict, b: dict) -> bool:
    """Two flat faces sharing a plane: a bent face (``flat_faces(bent=True)``) and one of the planes it is made of."""
    return bool(a.get("planes", frozenset()) & b.get("planes", frozenset()))


def _face_table(faces: list) -> SimpleNamespace:
    """Flat faces' normals, centres and areas as arrays, so that pairing reads every face of a part at once (a kit's
    parts carry hundreds). ``cut_candidates`` builds one per parent and passes it on; nothing keeps it after."""
    table = SimpleNamespace(normal=np.array([f["normal"] for f in faces], float).reshape(-1, 3),
                            centre=np.array([f["centre"] for f in faces], float).reshape(-1, 3),
                            area=np.array([f["area"] for f in faces], float))
    table.size = np.sqrt(table.area)
    return table


def _faces_met(child_faces: list, parent_faces: list, i: int, j: int, R: np.ndarray, t: np.ndarray,
               offered=None, tab: SimpleNamespace | None = None) -> list:
    """Further flat faces of the child that meet one of the parent's when the child is posed by ``R, t`` so that
    its face ``i`` lies on the parent's face ``j``: opposed, in the same plane, centred alike and overlapping
    (MET_SHARE of the smaller face's samples on the larger). Each face meets one partner; ``offered(m)``: whether
    the parent's face ``m`` is still open; ``tab``: the parent's ``_face_table``, built here if not given. Returns
    [child face, parent face] index pairs."""
    met, used = [], {j}
    tab = _face_table(parent_faces) if tab is None else tab
    for k, gc in enumerate(child_faces):
        if k == i or (i >= 0 and _overlap(gc, child_faces[i])):     # a bent face and its planes are one surface
            continue
        n, x = R @ gc["normal"], R @ gc["centre"] + t
        # opposed, in the same plane, centred alike and of a like area: read for every parent face at once
        d = x - tab.centre
        near = np.flatnonzero((tab.normal @ n <= -0.97)
                              & (np.abs(np.einsum("ij,ij->i", tab.normal, d)) <= CUT.met_plane_mm)
                              & (np.linalg.norm(d, axis=1) <= CUT.met_centre * tab.size)
                              & (np.abs(gc["area"] - tab.area) <= CUT.met_area * np.maximum(gc["area"], tab.area)))
        for m in near.tolist():
            gp = parent_faces[m]
            if (m in used or (j >= 0 and _overlap(gp, parent_faces[j]))
                    or (offered is not None and not offered(m))):
                continue
            if gc["area"] <= gp["area"]:
                share = _share_on(gc["samples"][:64] @ R.T + t, gp)
            else:
                share = _share_on((gp["samples"][:64] - t) @ R, gc)
            if share < CUT.met_share:
                continue
            met.append([k, m])
            used.add(m)
            break
    return met


def _seat_spins(fc: dict, fp: dict, child_faces: list, parent_faces: list, i: int, j: int, R2: np.ndarray,
                t2: np.ndarray, tab: SimpleNamespace | None = None) -> list:
    """Spins (radians, as ``OutlineSearch.alternatives`` takes them) that would turn the child's face ``i``, laid on the
    parent's face ``j`` by ``R2, t2``, about its centre until another of its faces lands on a parent face: one
    facing the same way on a face of the same height, size and distance from the centre (a further foot on its
    footprint), or one facing sideways turned to face a wall the same way and of the same size (a round base
    turned until its tab meets the wall). The spin the other faces set when the first is round or square and
    fits at any or several spins."""
    (uc, vc), (up, vp) = fc["frame"], fp["frame"]
    at = np.arctan2(R2[1, 0], R2[0, 0])
    a = fp["normal"]
    R0, _ = face_to_face(fc, fp, R2, t2)
    out = []
    # every parent face is screened at once (its tilt to the axis, its height and distance from the centre, its
    # area); the spins of those that pass are worked out one by one, in face order
    tab = _face_table(parent_faces) if tab is None else tab
    other = np.arange(len(parent_faces)) != j
    tilt = tab.normal @ a
    side = -tab.normal + tilt[:, None] * a
    level = other & (tab.normal @ fp["normal"] >= 0.97)
    dps = tab.centre - fp["centre"]
    pms = np.stack([dps @ up, dps @ vp], 1) - t2
    for k, gc in enumerate(child_faces):
        if k == i:
            continue
        alike = np.abs(gc["area"] - tab.area) <= CUT.met_area * np.maximum(gc["area"], tab.area)
        if gc["normal"] @ fc["normal"] < 0.97:
            # a side face: the spin that turns its posed normal to oppose a parent face's (their tilt to the
            # axis alike)
            n0 = R0 @ gc["normal"]
            u = n0 - (n0 @ a) * a
            if np.linalg.norm(u) < 0.2:
                continue
            for m in np.flatnonzero(other & (np.abs(n0 @ a + tilt) <= 0.05)
                                    & (np.linalg.norm(side, axis=1) >= 0.2) & alike).tolist():
                gp = parent_faces[m]
                w = -gp["normal"] - (-gp["normal"] @ a) * a
                out.append(at + np.arctan2(a @ np.cross(u, w), u @ w))
            continue
        dc = gc["centre"] - fc["centre"]
        ck = R2 @ np.array([dc @ uc, -(dc @ vc)])        # where the fit puts it, about the child face's centre
        if np.linalg.norm(ck) < 1.0:
            continue
        for m in np.flatnonzero(level & (np.abs(dps @ fp["normal"] + dc @ fc["normal"]) <= CUT.met_plane_mm)
                                & (np.abs(np.linalg.norm(pms, axis=1) - np.linalg.norm(ck))
                                   <= CUT.met_centre * tab.size) & alike).tolist():
            dp = parent_faces[m]["centre"] - fp["centre"]
            pm = np.array([dp @ up, dp @ vp]) - t2
            out.append(at + np.arctan2(pm[1], pm[0]) - np.arctan2(ck[1], ck[0]))
    return out


def _connectors_meet(fc: dict, child: Node, fp: dict, parent: Node, R: np.ndarray, t: np.ndarray) -> bool:
    """A connector on the child's face lands on one on the parent's face when the child is posed by ``R, t``: a
    dowel hole meets its twin, a peg its pocket. A connector on one face only, or one the pose turns away from its
    counterpart (an outline with a symmetry fits several ways), proves nothing."""
    theirs = _face_connectors(fp, parent)
    return bool(theirs) and any(np.linalg.norm(R @ a + t - b) <= max(ra, rb) + CUT.face_connector_mm
                                for a, ra in _face_connectors(fc, child) for b, rb in theirs)


EXTENT_BATCH = 1 << 20   # points along edges read at once, so a detailed part's edges don't all sit in memory


def _cutter_crossings(start: np.ndarray, step: np.ndarray, n: np.ndarray, cutters: list, testers: dict) -> np.ndarray:
    """Where edges (``start`` + t ``step``, t in 0..1, read at ``n`` steps each) change side of the cutters: the
    point on the material side of each change, halved down to it. ``testers``: kept across calls (``_outside_cutters``)."""
    edge = np.repeat(np.arange(len(n)), n + 1)
    first = np.cumsum(n + 1) - (n + 1)
    t = (np.arange(len(edge)) - first[edge]) / n[edge]
    pts = start[edge] + t[:, None] * step[edge]
    ok = _outside_cutters(pts, cutters, testers)
    j = np.nonzero((ok[:-1] != ok[1:]) & (edge[:-1] == edge[1:]))[0]
    a, b, keep = pts[j], pts[j + 1], ok[j][:, None]
    hi, lo = np.where(keep, a, b), np.where(keep, b, a)        # hi: the material side, lo: the cut side
    for _ in range(CUT.extent_halvings if len(j) else 0):
        mid = (lo + hi) / 2
        material = _outside_cutters(mid, cutters, testers)[:, None]
        hi = np.where(material, mid, hi)
        lo = np.where(material, lo, mid)
    return hi


def material_extent(mesh: Mesh, cutters: list, samples) -> Optional[np.ndarray]:
    """Points bounding a part's material once its cutters apply: its vertices outside every cutter (the exact
    extremes that survive), where its edges enter or leave a cutter, and its boundary samples (the cutters' walls). None without cutters:
    the vertices alone are exact."""
    if not len(cutters):
        return None
    cutters, testers = list(cutters), {}      # each cutter's tester is built once, for every batch and halving
    v = np.asarray(mesh.vertices)
    out = _outside_cutters(v, cutters, testers)
    # where an edge enters or leaves a cutter the material ends: each edge with a vertex cut away is read at points
    # along it (material may survive between two cutters, or a cutter end within it) and each change halved down,
    # so an extreme a cutter slices off (a spike's tip) leaves its new end here even when no sample lands on it
    e = np.unique(np.sort(np.concatenate([mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]]]), 1),
                  axis=0)
    e = e[~(out[e[:, 0]] & out[e[:, 1]])]
    start, step = v[e[:, 0]], v[e[:, 1]] - v[e[:, 0]]
    n = np.maximum(CUT.extent_steps, np.ceil(np.linalg.norm(step, axis=1) / CUT.extent_mm)).astype(np.int64)
    reach = np.cumsum(n + 1)
    ends, i = [np.zeros((0, 3))], 0
    while i < len(e):
        j = max(i + 1, int(np.searchsorted(reach, (reach[i - 1] if i else 0) + EXTENT_BATCH, side="right")))
        ends.append(_cutter_crossings(start[i:j], step[i:j], n[i:j], cutters, testers))
        i = j
    return np.concatenate([v[out]] + ends + [_weighted(samples)[0]])


def print_faces(mesh: Mesh, faces: list, to_part, points=None) -> list[int]:
    """The part's flat faces that lie on the print bed in the project's plate layout (``to_part``: the plate frame
    into the part's frame here), facing down at its lowest point: where a designer laid a cut part, its cut face.
    ``points``: where the part's material ends once its cutters apply (``material_extent``), which sets the lowest
    point; without it, the mesh's vertices do."""
    # the bed is a plane: its normal maps by the inverse transpose (a scaled part's faces turn with it otherwise)
    try:
        down = np.linalg.inv(np.asarray(to_part, float)[:3, :3]).T @ np.array([0.0, 0.0, -1.0])
    except np.linalg.LinAlgError:
        return []
    if not np.linalg.norm(down):
        return []
    # unnormalised, it measures height above the bed in the plate's millimetres; the angle takes its direction
    if points is None:
        low = float((mesh.vertices @ down).max())
    else:
        low = float((np.asarray(points) @ down).max())
    unit = down / np.linalg.norm(down)
    cos = np.cos(np.radians(CUT.print_face_deg))
    return [i for i, f in enumerate(faces)
            if float(f["normal"] @ unit) >= cos and low - float(f["centre"] @ down) <= CUT.print_face_mm]


def cut_candidates(c: int, parents: list, faces: dict, fields: dict, samples: dict, shapes: dict,
                   offered=None, features=None, turn=None, kept_turn: float | None = None,
                   fresh=None) -> list[Candidate]:
    """Tier 2 as well: a part's flat face pressed onto another part's flat face of the same outline, the two faces of
    a planar cut (a statue split at the neck, the waist, the shoulders). ``faces``: each part's ``flat_faces`` in its
    own frame; ``offered(p, j)``: whether the parent's face ``j`` is still open (a face another placed part already
    covers is taken). Parts alike in shape are not paired: a left and a right part's faces mirror each other. Each
    candidate is scored on its outline fit, on further face pairs that meet in its pose (``faces_met``: feet on their
    footprints, a waist in its skirt's opening, each pair then fitting more loosely) and on the posed pair's contact
    and interpenetration; its faces are its sites, so a face takes one partner. ``features(o)``: the part's Node with
    its open pockets and pegs; a candidate records whether a connector on one face meets one on the other in its
    pose (``connector``): one on a single face, or turned away from its twin, proves nothing. A connector or a
    further face met is what tells a cut or a seat from two faces that merely match (``bare_cut``). ``kept_turn``:
    the saved view kept every part's orientation (see ``orientation_kept``), so only the single faces fitting as
    loosely as a seat's (SEAT_*) and turning the part no more than this many degrees are offered (a beard's face
    left a little rough against the chin it was cut from)."""
    pts, w = _weighted(samples[c])
    out = []
    for p in parents:
        if p == c or shape_diff(shapes, c, p) <= TREE.twin_diff:
            continue
        pp, wp = _weighted(samples[p])
        tab = _face_table(faces[p])
        for j, fp in enumerate(faces[p]):
            if offered is not None and not offered(p, j):
                continue
            for i, fc in enumerate(faces[c]):
                if (abs(fc["area"] - fp["area"]) > CUT.seat_area * max(fc["area"], fp["area"])
                        or _lengths_differ(fc, fp, CUT.seat_length)):
                    continue
                search = OutlineSearch(fp, fc)
                d, R2, t2 = search.best()
                if d > CUT.seat_match:
                    continue
                # which of the two faces carry a connector (a dowel hole, a peg) whatever the pose
                keyed = [features is not None and (node := features(o)) is not None and bool(_face_connectors(f, node))
                         for o, f in ((c, fc), (p, fp))]

                def open_(m, p=p):
                    return offered is None or offered(p, m)
                R, t = face_to_face(fc, fp, R2, t2)
                alts = search.alternatives(_seat_spins(fc, fp, faces[c], faces[p], i, j, R2, t2, tab))
                # an outline that fits at one spin as one cut's two faces do (OUTLINE_EXACT) and at no other even as
                # a cut is offered (CUT_MATCH; ``one_spin``): no square or disc, whose spins all fit alike, nor an
                # oval whose half turn fits well enough to be offered too
                one = (d <= CUT.outline_exact and all(d2 > CUT.cut_match for d2, _, _ in alts)
                       and search.unique(CUT.cut_match))
                poses = [(d, R, t, _faces_met(faces[c], faces[p], i, j, R, t, open_, tab), one)]
                # a round or square face fits at several spins: each distinct one is tried too, even when the first
                # meets faces already (it may collide where another spin does not)
                for d2, R3, t3 in alts:
                    if d2 <= CUT.seat_match:
                        Rb, tb = face_to_face(fc, fp, R3, t3)
                        poses.append((d2, Rb, tb, _faces_met(faces[c], faces[p], i, j, Rb, tb, open_, tab), False))
                valid = []
                for d, R, t, met, one in poses:           # each pose on its own: the best valid ones are kept
                    loose = not met and (d > CUT.cut_match
                                         or abs(fc["area"] - fp["area"]) > CUT.outline_area * max(fc["area"], fp["area"])
                                         or _lengths_differ(fc, fp))
                    if kept_turn is None and loose:
                        continue                          # one face alone must fit as a cut does
                    if kept_turn is not None and not (loose and _turn_deg(R) <= kept_turn
                                                      or not loose and fresh is not None
                                                      and any(fresh(p, m) for m in [j] + [m for _, m in met])):
                        continue                          # the first pass offered the rest (``fresh(p, m)``: a
                                                          # parent face it did not see, the pair's own or one met
                                                          # that makes the fit a cut: offered here as it would be)
                    dd = fields[p](pts @ R.T + t)
                    # pieces split from a sculpt often overlap a little along the seam (a cape's lining sunk into
                    # the torso it lies on)
                    pen = float(w[dd < -EVID.audit_depth].sum() / w.sum())
                    if pen > TREE.collide_share:               # no deeper than the audit allows any placed pair
                        continue
                    back = fields[c]((pp - t) @ R)        # and the other way: the parent's surface in the child
                    if float(wp[back < -EVID.audit_depth].sum() / wp.sum()) > TREE.collide_share:
                        continue
                    contact = float(w[np.abs(dd) <= 0.3].sum())
                    printed = [bool(fc.get("printed")), bool(fp.get("printed"))]
                    score = (joint_score(0.0, 0.0, contact, pen, float(w.sum()))
                             + CUT.cut_weight * max(0.0, 1 - d / CUT.cut_match) + CUT.met_weight * min(len(met), 2)
                             + CUT.print_face_weight * sum(printed))
                    joined = features is not None and _connectors_meet(fc, features(c), fp, features(p), R, t)
                    valid.append((score, d, R, t, met, contact, pen, joined, printed, one))
                # the best few distinct spins, each its own candidate: the best may collide with a third part where
                # the next does not, and only the tree's collision check knows (they share the pair's sites, so
                # one at most is used). Spins whose connectors meet come first: a square face fits alike at every
                # quarter turn, and only one of them lines its dowel holes up
                # ``turn(p, R)``: degrees from the turn the source file saved (``saved_turn``), None when it says
                # nothing; a spin within SAVED_TURN_DEG is borne out, scores SAVED_TURN_WEIGHT more and is kept first
                # with those whose connectors meet (of a square face's four spins it may be the fourth)
                turns = [turn(p, v[2]) if turn is not None else None for v in valid]
                borne = [a is not None and a <= CUT.saved_turn_deg for a in turns]
                shared = ([[f"face{k}", None] for k, g in enumerate(faces[c]) if k != i and _overlap(g, fc)]
                          + [[None, f"face{m}"] for m, g in enumerate(faces[p]) if m != j and _overlap(g, fp)])
                # a spin that seats the child is proof too (``in_seat``): judged on every spin before any is dropped
                seats = [in_seat(pts @ v[2].T + v[3], w, fields[p], own=lambda x, v=v: fields[c]((x - v[3]) @ v[2]))
                         for v in valid]
                kept = []
                order = sorted(range(len(valid)), key=lambda k: (not (valid[k][7] or borne[k] or seats[k]),
                                                                 -(valid[k][0] + CUT.saved_turn_weight * borne[k]
                                                                   + CONTACT.seated_weight * bool(seats[k]))))
                for k in order:
                    score, d, R, t, met, contact, pen, joined, printed, one = valid[k]
                    if len(kept) == CUT.seat_spins_keep:
                        break
                    if any(np.degrees(np.arccos(np.clip((np.trace(R.T @ Rk) - 1) / 2, -1, 1))) < CUT.seat_spin_same_deg
                           for Rk in kept):
                        continue
                    kept.append(R)
                    seat = seats[k]
                    out.append(Candidate(c, p, R, t, "cut", {
                        "kind": "cut faces", "outline_distance": round(d, 4), "face_mm2": round(fc["area"], 1),
                        "parent_face_mm2": round(fp["area"], 1), "contact_mm2": round(contact, 1),
                        "penetrating": round(pen, 4), "sites": [f"face{i}", f"face{j}"], "faces_met": met,
                        "more_sites": [[f"face{k}", f"face{m}"] for k, m in met],
                        # a bent face and its planes are one surface: taking one takes the others
                        **({"shared_sites": shared} if shared else {}),
                        "connector": joined, "print_face": printed, **({"seated": seat} if seat else {}),
                        **({"one_spin": True} if one else {}),
                        **({"face_connectors": keyed} if any(keyed) else {}),
                        **({"saved_turn_deg": round(turns[k], 2), "saved_turn": borne[k]} if turns[k] is not None
                           else {}), **({"layout_fit": True} if kept_turn else {})},
                        score + CUT.saved_turn_weight * borne[k] + CONTACT.seated_weight * bool(seat)))
    out.sort(key=lambda x: -x.score)
    return out


def face_rivals(x, cands: list) -> list:
    """The part's other cut candidates whose outline fits its face of ``x`` to another face (on the same parent or
    another one) within CUT_MATCH: a face fitting two places proves neither, however singly each fits by spin."""
    def surface(y, k):          # a face with its aliases (``shared_sites``: a bent face and its planes are one)
        return {y.evidence["sites"][k]} | {pair[k] for pair in y.evidence.get("shared_sites", ()) if pair[k]}
    own, there = surface(x, 0), surface(x, 1)
    return [y for y in cands if y is not x and y.source == "cut" and y.evidence.get("sites")
            and surface(y, 0) & own and (y.parent != x.parent or not surface(y, 1) & there)
            and y.evidence["outline_distance"] <= CUT.cut_match]


def fingerprint_cuts(cands: dict) -> list:
    """Marks the cut candidates whose outline fit is a fingerprint (evidence ``fingerprint``): within
    FINGERPRINT_MATCH on two faces of FINGERPRINT_MM2 or more, with no other cut candidate taking either face, nor
    the same pair at another spin, within FINGERPRINT_RIVAL times as closely (nor within FINGERPRINT_MATCH), and no
    connector on either face that the pose leaves unmatched (``face_connectors`` without ``connector``: a dowel hole
    across from nothing says the pieces meet otherwise). Such a cut is no bare cut: a cape's 3,000 mm2 outline laid
    on the torso's to 0.003 per mm, one way only, proves the cut as a dowel would. The same pair the other way round
    is no rival. Marks are made afresh on each call (new candidates may be rivals). Returns the (child, parent)
    pairs marked."""
    cuts = [x for xs in cands.values() for x in xs if x.source == "cut" and x.evidence.get("sites")]

    def faces(x):
        return frozenset(zip((x.child, x.parent), x.evidence["sites"]))

    def surfaces(x):        # its two faces with their aliases: a bent face and its planes are one surface
        return faces(x) | {(o, f) for pair in x.evidence.get("shared_sites", ())
                           for o, f in zip((x.child, x.parent), pair) if f is not None}

    def rivals(x, y):
        if faces(y) != faces(x):
            return bool(surfaces(y) & surfaces(x))
        return y.child == x.child and _turn_between(x.R, y.R) > CUT.seat_spin_same_deg     # another spin of the pair
    marked = []
    for x in cuts:
        x.evidence.pop("fingerprint", None)
    for x in cuts:
        # the evidence is rounded (distances to 4 places, areas to 0.1 mm2): each value is read at the end of its
        # rounding that tells against a fingerprint, so a rounded value never passes a limit its measure fails
        ev, d = x.evidence, x.evidence["outline_distance"] + 0.00005
        if (d > CUT.fingerprint_match or min(ev["face_mm2"], ev["parent_face_mm2"]) - 0.05 < CUT.fingerprint_mm2
                or (any(ev.get("face_connectors", ())) and not ev.get("connector"))):
            continue
        rival = min((y.evidence["outline_distance"] - 0.00005 for y in cuts if y is not x and rivals(x, y)),
                    default=None)
        if rival is None or rival >= max(CUT.fingerprint_match, CUT.fingerprint_rival * d):
            ev["fingerprint"] = True
            marked.append((x.child, x.parent))
    return sorted(set(marked))


def _turn_deg(R: np.ndarray) -> float:
    """The angle of the rotation ``R``, in degrees."""
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def orientation_kept(cands: dict, same_frame) -> list:
    """The parts whose best proven cut-face match keeps the turn the saved view gave them against its parent (both
    posed by the saved view: ``same_frame(child, parent)``), when they are at least LAYOUT_KEPT_MIN and LAYOUT_KEPT_SHARE
    of the parts with such a match; else []. Cut faces are the surest evidence (two outlines that match), so when
    those all keep the saved turn, the saved view is an exploded layout that kept every part's orientation."""
    best = {}
    for c, xs in cands.items():
        cut = [x for x in xs if x.source == "cut" and same_frame(c, x.parent) and not bare_cut(vars(x))
               and x.score >= TREE.solid]
        if cut:
            best[c] = _turn_deg(max(cut, key=lambda x: x.score).R)
    kept = sorted(c for c, v in best.items() if v <= LAYOUT.layout_turn_deg)
    return kept if len(kept) >= LAYOUT.layout_kept_min and len(kept) >= LAYOUT.layout_kept_share * len(best) else []


def root_laid_with(cands: dict, kept: list, root):
    """The cut that shows the ``root`` was laid turned in a file that kept its parts' stored orientations with no
    saved frame (``orientation_kept`` gave ``kept``): its best proven cut with a part that kept its turn, when that
    turns the part over LAYOUT_KEPT_DEG (the root was laid turned by the cut's turn: a cape laid flat to print) and
    scores at least TRUSTED_JOINT: every attachment onto the root is then measured from that one cut's turn, so a
    face that merely matches (a single face pair met, scoring under 1) must not turn them all. None otherwise."""
    onto = [x for c in kept for x in cands[c] if x.parent == root and x.source == "cut" and not bare_cut(vars(x))
            and x.score >= TREE.solid]
    best = max(onto, key=lambda x: x.score, default=None)
    if best is None or best.score < TREE.trusted_joint or _turn_deg(best.R) <= LAYOUT.layout_kept_deg:
        return None
    return best


def _sites_taken(child, parent, evidence: dict) -> set:
    """The (part, connector site) pairs an attachment occupies: its own pair plus any further faces it seats on."""
    return ({(o, x) for pair in ([evidence.get("sites") or ()] + evidence.get("more_sites", [])
                                 + evidence.get("shared_sites", []))
             for o, x in zip((child, parent), pair) if x is not None}
            | {(o, x) for o, x in evidence.get("taken", ())})


def _same_shape(c, t, samples: dict, fields: dict) -> float:
    """The share of part ``c``'s surface that lies on part ``t``'s once the two are centred on each other, as stored
    or turned onto ``t``'s principal axes (the better): a decorated mug and a plain one share most of it, a cloud and
    a rock of the same size and spreads (alike by ``descriptor``) share little. Where two principal variances of
    either part nearly coincide (SPARE_ISOTROPIC: a cube, a cylinder) the axes are noise, not the part's: turns
    spread over every rotation are read too, and the best few refined by closest-point fitting onto ``t``'s
    samples, so the answer does not depend on how the part is turned."""
    pc, wc = _weighted(samples[c])
    pt, wt = _weighted(samples[t])
    # centroids and axes by the surface each sample stands for: a small cutter wall's many samples do not pull them
    mc, mt = np.average(pc, axis=0, weights=wc), np.average(pt, axis=0, weights=wt)
    near = TREE.spare_near * float(np.linalg.norm(np.ptp(pt, axis=0)))
    ec, Vc = np.linalg.eigh(np.cov((pc - mc).T, aweights=wc))
    et, Vt = np.linalg.eigh(np.cov((pt - mt).T, aweights=wt))
    Vc, Vt = Vc[:, ::-1].T, Vt[:, ::-1].T
    hand = np.sign(np.linalg.det(Vt) * np.linalg.det(Vc))      # axis flips that keep it a turn, not a mirror
    turns = [np.eye(3)] + [Vt.T @ np.diag(hand * np.array(f)) @ Vc
                           for f in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))]
    share = lambda R: float(wc[np.abs(fields[t]((pc - mc) @ R.T + mt)) <= near].sum() / wc.sum())
    best = max(share(R) for R in turns)
    if min(np.diff(e).min() / max(float(e.max()), 1e-12) for e in (ec, et)) >= TREE.spare_isotropic:
        return best
    from scipy.spatial.transform import Rotation
    spread = list(Rotation.random(TREE.spare_turns, random_state=0).as_matrix())
    tree, qt = cKDTree(pt - mt), pt - mt
    ranked = sorted(((share(R), k, R) for k, R in enumerate(spread + turns)), key=lambda x: -x[0])
    for *_, R in ranked[:TREE.spare_refine[0]]:
        for _ in range(TREE.spare_refine[1]):                # closest points, then the turn that best lays them on them
            q = (pc - mc) @ R.T
            H = (q * wc[:, None]).T @ qt[tree.query(q)[1]]
            U, _, W = np.linalg.svd(H)
            R = W.T @ np.diag([1, 1, np.sign(np.linalg.det(W.T @ U.T))]) @ U.T @ R
        best = max(best, share(R))
    return best


def spare_variants(unattached: list, best: dict, cands: dict, shapes: dict, fields: dict, samples: dict) -> dict:
    """Unattached parts with no saved place that are spare variants of a placed part (a plain mug beside the
    decorated one, only one of which the figure holds). Every attachment the part has is tried again on the chosen
    tree: if one fits (its parent placed, its connector free, no collision either way) the part is just unattached;
    if none does and the strongest sinks into a placed part alike in shape (TWIN_DIFF), it is that part's variant.
    Variants are left out of the assembly and reported for judgment, not as parts the engine failed to attach.
    Returns {part: {"variant_of"}}."""
    out = {}
    placed = best["poses"]
    used = set()                                      # connectors of the placed tree only: a discarded
    for e in best["edges"]:                           # sub-assembly's uses are not on the model
        if e["child"] in placed and e["parent"] in placed:
            used |= _sites_taken(e["child"], e["parent"], e["evidence"])
    for c in unattached:
        tried = []                                    # (score, parts it sinks into or that sink into it)
        for x in sorted(cands.get(c, []), key=lambda x: -x.score):
            if x.parent not in placed:
                continue
            if _sites_taken(x.child, x.parent, x.evidence) & used:
                continue
            M = placed[x.parent] @ x.matrix()
            own = x.source in ("joint", "cut")       # a joint's or cut's own pair was fitted with bounded bite
            who = set()
            keys = [k for k in placed if not (own and k == x.parent)]
            h, _, k1 = _collides(_posed(samples[c], M), [(fields[k], placed[k]) for k in keys], keys)
            if h:
                who.add(k1)
            for k in placed:
                depth = {"joint": JOINT.plug_bite, "cut": EVID.audit_depth}.get(x.source) if k == x.parent else None
                if _collides(_posed(samples[k], placed[k]), [(fields[c], M)], [c], depth=depth)[0]:
                    who.add(k)
            if not who:
                tried = None                          # it fits: a part the tree failed to attach, not a spare
                break
            tried.append((x.score, who))
        if not tried:
            continue
        for t in sorted(tried[0][1]):
            if t != c and shape_diff(shapes, c, t) <= TREE.twin_diff and _same_shape(c, t, samples, fields) >= TREE.spare_share:
                out[c] = {"variant_of": t}
                break
    return out


def shipped_alone(spares: dict, files: dict, placed) -> dict:
    """Marks each spare variant imported as a file of its own (a plain mug beside twenty pieces of the figure's file)
    with ``own_file``: an alternative the designer shipped, not a question for the person judging. Its file must
    differ from its twin's and give no placed part; where its name or its twin's names no file (``import_files``),
    the files cannot be shown to differ and it is not marked. Returns ``spares``."""
    for c, v in spares.items():
        f = files.get(c)
        twin = files.get(v["variant_of"])
        if f and twin and f != twin and not any(files.get(o) == f for o in placed):
            v["own_file"] = f
    return spares


def descriptor(mesh: Mesh) -> np.ndarray:
    """Pose-free shape summary: size of the volume and the area, and the spreads along the principal axes."""
    pts = area_samples(mesh, 6000, seed=0)
    ev = np.sqrt(np.clip(np.sort(np.linalg.eigvalsh(np.cov((pts - pts.mean(0)).T)))[::-1], 0, None))
    return np.array([abs(float(mesh.volume)) ** (1 / 3), float(mesh.area) ** 0.5, *ev])


def material_descriptor(mesh: Mesh, field, cutters: list) -> np.ndarray:
    """``descriptor`` of a part with negative volumes or overlapping pieces, from its actual material: volume from
    the material grid, surface and spreads from samples of the solid outside its cutters and not buried in
    another of its pieces, plus the cutter walls inside its solid."""
    pts, faces = area_samples(mesh, 6000, seed=0, return_faces=True)
    keep, pieces = _unburied(mesh, pts, faces)
    if cutters:
        keep[keep] = field.cut(pts[keep]) > 0
    pts = pts[keep]
    inside = _inside_material(mesh, pieces) if cutters else None
    total = sum(float(c.area) for c in cutters) or 1.0
    walls, area = [], float(mesh.area) * len(pts) / 6000    # surface area: the solid's share that survives ...
    weights = [np.full(len(pts), float(mesh.area) / 6000)]  # each sample stands for its share of the area
    for i, c in enumerate(cutters):
        n = max(50, int(round(3000 * float(c.area) / total)))
        w = area_samples(c, n, seed=1 + i)
        w = w[inside.contains(w)]
        others = [d for j, d in enumerate(cutters) if j != i]
        if others and len(w):                    # inside another cutter it is open space, not a wall
            w = w[_outside_cutters(w, others)]
        walls.append(w)
        weights.append(np.full(len(w), float(c.area) / n))
        area += float(c.area) * len(w) / n       # ... plus each wall's share that bounds material
    surf, wt = np.vstack([pts] + walls), np.concatenate(weights)
    v = field.voxel
    volume = float(_negative_voxels(field)) * v ** 3
    # spreads weighted by represented area (as ``descriptor``'s area-uniform samples are): a tiny hole does not
    # count as much as the shell
    ev = np.sqrt(np.clip(np.sort(np.linalg.eigvalsh(np.cov(surf.T, aweights=wt)))[::-1], 0, None))
    return np.array([volume ** (1 / 3), area ** 0.5, *ev])


def shape_descriptors(meshes: dict, fields: Optional[dict] = None, cutters: Optional[dict] = None) -> dict:
    """Each part's ``descriptor``. Parts with negative volumes or overlapping pieces are described by their actual
    material (the union, clipped)."""
    fields, cutters = fields or {}, cutters or {}

    def described(o, m):
        f = fields.get(o)
        if cutters.get(o) and isinstance(f, _CutField):
            return material_descriptor(m, f, cutters[o])
        if f is not None and not cutters.get(o) and len(_pieces(m)[0]) > 1:
            return material_descriptor(m, f, [])
        return descriptor(m)
    return {o: described(o, m) for o, m in meshes.items()}


def shape_diff(D: dict, a, b) -> float:
    """How far apart two parts' descriptors are (relative, worst component): TWIN_DIFF or less is alike."""
    return float(np.max(np.abs(D[a] - D[b]) / ((D[a] + D[b]) / 2)))


def twins(meshes: dict, fields: Optional[dict] = None, cutters: Optional[dict] = None,
          descriptors: Optional[dict] = None) -> dict:
    """Mutually closest parts by descriptor, within TWIN_DIFF: a figure's left and right counterparts."""
    D = descriptors if descriptors is not None else shape_descriptors(meshes, fields, cutters)
    best = {a: min(((shape_diff(D, a, b), b) for b in D if b != a), default=(np.inf, None)) for a in D}
    return {a: b for a, (d, b) in best.items() if b is not None and d <= TREE.twin_diff and best[b][1] == a}


def touching_pairs(meshes: dict, touch: float = None, n: int = 8000, cutters: Optional[dict] = None) -> set:
    """Pairs of parts in contact, judged on material: faces a part's own cutters remove do not touch anything."""
    touch = LAYOUT.root_touch_mm if touch is None else touch
    cutters = cutters or {}
    pts = _material_points(meshes, cutters, n)          # cavity walls included: an insert touches its socket
    trees = {o: cKDTree(p) for o, p in pts.items()}
    out = set()
    ids = list(meshes)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if np.any(pts[a].min(0) > pts[b].max(0) + touch) or np.any(pts[b].min(0) > pts[a].max(0) + touch):
                continue
            if _touch(a, b, meshes, pts, trees, touch, cutters):
                out |= {(a, b), (b, a)}
    return out


def structure_parents(c: int, twin: dict, root_touch: set, root: list) -> set:
    """Parents the figure's own structure suggests for free part ``c``: the twin of each part its twin touches
    (the right arm goes where the left arm's shoulder's twin is)."""
    tc = twin.get(c)
    if tc is None or tc not in root:
        return set()
    return {twin[q] for (a, q) in root_touch if a == tc and q in twin}


def assemble_graph(project, log=print, export: Optional[str] = None, audit: bool = True, progress=None) -> dict:
    """Assemble ``project`` as a tree of evidence-backed attachments (see the module docstring). Evidence is used
    in tiers, cheapest and most certain first; a part reaches a brute-force search only when nothing earlier
    placed it:

    1. saved frame: verified members are the root (without a saved frame relating two parts, the largest part);
       other saved relations are candidates, scored like any other;
    2. joint features: pockets and pegs paired along their axes, spin and slide searched; cut faces: a flat face
       pressed onto another part's flat face of the same outline;
    3. rods: a rod reaching end to end between two parts of one saved frame;
    4. contact: a part with no saved place resting against the root in its stored orientation (translation only).

    Rods and contact are computed first (cheap); joints are searched against suggested parents and free parts,
    and against every root part only for parts nothing solid anchors yet. Flexible rods (chains) hang afterwards.

    ``export``: write the graph (nodes, every candidate with its evidence, the chosen tree) as JSON there.
    ``progress``: called after each joint search with every search so far (part, pass, seconds, candidates, stage
    times) and the parts this pass has not reached, so a run stopped at its time limit keeps how far it got."""
    import json
    from .names import part_name, relation
    from .saved import decode_saved_groups
    t0 = time.time()
    stamp = log                                     # the caller's log carries time and memory

    def begin(what):
        """Log a long stage as it starts; the returned call logs it done with its seconds."""
        t0 = time.time()
        stamp(f"graph: {what} ...")
        return lambda: stamp(f"graph: {what} done in {time.time() - t0:.0f}s")
    model, cutters, names, object_names, volume_names = {}, {}, {}, {}, {}
    looks = part_looks(project)
    for v in project.volumes:
        if v.is_model:
            model.setdefault(v.object_id, []).append((v.mesh, v.component_matrix))
            names[v.object_id] = v.name
            volume_names.setdefault(v.object_id, []).append(v.name)
            object_names[v.object_id] = v.object_name
        elif v.subtype == "negative_part":
            cutters.setdefault(v.object_id, []).append((v.mesh, v.component_matrix))
    groups, decode = decode_saved_groups(project, model, cutters)

    def rootless(why):
        # the graph grows from a validated saved frame; without one there is no root to attach anything to
        stamp(f"graph: {why}")
        if export:                                  # the requested troubleshooting output, saying why it is empty
            Path(export).parent.mkdir(parents=True, exist_ok=True)
            Path(export).write_text(json.dumps({"unsolved": why, "decode": decode, "tree": [], "candidates": [],
                                                "nodes": [{"id": o, "name": names[o], "role": "free"} for o in model]},
                                               indent=1))
        return {"unsolved": why, "root": [], "root_report": {}, "edges": [], "unattached": list(model),
                "world": {}, "seconds": round(time.time() - t0, 1)}
    if not model:
        return rootless("no model parts")
    from .saved import RigidGroup, _stretch, import_files
    build = {}
    for v in project.volumes:
        if v.is_model:
            build.setdefault(v.object_id, v.build_matrix)
    for o in model:
        # a part the decoding left out (fewer than two saved poses: nothing to decode) has no saved place; it keeps
        # its stored orientation and its as-printed scale and handedness (the saved view's, else the build
        # transform's own stretch), as the loose parts do
        if not any(o in g.members for g in groups):
            P = np.eye(4)
            P[:3, :3] = (project.saved_assembly[o][0][:3, :3] if o in project.saved_assembly
                         else _stretch(build[o][:3, :3]))
            groups.append(RigidGroup([o], {o: P}, "unanchored"))
    pose = {o: g.poses[o] for g in groups for o in g.members}
    group_of = {o: k for k, g in enumerate(groups) for o in g.members}
    W = {o: Mesh.concatenate([m.copy().apply_transform(pose[o] @ c) for m, c in model[o]]) for o in model}
    # a part's own negative volumes (sockets, bores, connector holes) are not material
    Wc = {o: [m.copy().apply_transform(pose[o] @ c) for m, c in cutters.get(o, [])] for o in model}
    # every saved frame is validated first; the root is the largest trusted core (volume breaks ties), not the
    # frame with the most members before its floating and sunk ones are set aside
    fields = {o: _field(W[o], Wc[o]) for o in model}

    def material(o):
        return material_volume(W[o], fields[o], Wc[o])
    cores = [validated_root({o: W[o] for o in g.members}, {o: Wc[o] for o in g.members}, volume=material)
             for g in groups if g.size > 1]
    if cores:
        root, rr = max(cores, key=lambda c: (len(c[0]), sum(material(o) for o in c[0])))
        if not root:
            return rootless("every saved member is sunk into another: no trusted root")
    else:
        # no saved frame relates any two parts (a plate layout, a default row): the largest part is the root and
        # every other part is attached by its own evidence
        root, rr = [max(model, key=material)], {"floating": [], "sunk": {}}
        stamp(f"graph: no saved frame of two or more parts; the largest part, {root[0]}, is the root")
    # a floating piece of a split import whose other pieces are in the root keeps its place: its offset from them is
    # the source file's own (a statue's base apart from the figure it carries through the cloud between them). As
    # when imports are joined (``_join_imports``), only a piece with a nonzero offset, turned as a root piece of its
    # file is, counts: a piece a Boolean edit re-centred, or one turned by hand, is offered to the graph instead
    files = import_files(object_names)          # Studio names the objects, not their parts, after the file
    saved = project.saved_assembly
    framed = lambda o: o in files and o in saved and float(np.linalg.norm(saved[o][1])) > 1e-9
    turns = {}
    for o in root:
        if framed(o):
            turns.setdefault(files[o], []).append(saved[o][0][:3, :3])
    in_frame = lambda o: framed(o) and any(float(np.abs(saved[o][0][:3, :3] - A).max()) <= SAVED.same_turn
                                           for A in turns.get(files[o], []))
    # a file laid out as a print layout (its pieces apart on the plate, each to be joined later) has most of its
    # pieces floating: only a file with fewer pieces floating than in the trusted core keeps them in its frame. A
    # piece left to the graph anyway (re-centred, turned by hand) counts for neither. A laid-out file's saved
    # places say nothing of where its pieces meet: they give no saved candidates and no frame for a rod to span
    held, loose = {}, {}
    for o in root:
        if framed(o):
            held[files[o]] = held.get(files[o], 0) + 1
    for o in (o for c in rr["floating"] for o in c):
        if in_frame(o):
            loose[files[o]] = loose.get(files[o], 0) + 1
    laid = {f for f, n in loose.items() if n >= held.get(f, 0)}
    kept = [c for c in rr["floating"] if all(in_frame(o) and files[o] not in laid for o in c)]
    if kept:
        root = root + [o for c in kept for o in c]
        rr = {**rr, "floating": [c for c in rr["floating"] if c not in kept], "import_kept": kept}
        stamp(f"graph: floating pieces kept with their import in the root: {kept}")
    # each part's import within a saved frame whose imports were joined (or a source scene's own parts): overlaps
    # between two of them are judged as joined imports, not as collisions
    imported = {}
    for k, g in enumerate(groups):
        if g.evidence.get("shared_frame"):
            for i, j in enumerate(g.evidence["shared_frame"], 1):
                imported.update({o: (k, i) for o in j["members"]})
            imported.update({o: (k, 0) for o in g.members if o not in imported})
        elif g.convention == "source":
            imported.update({o: (k, o) for o in g.members})
    imported = {o: v for o, v in imported.items() if files.get(o) not in laid}     # a print layout joins nothing
    # so does a piece sunk into the others but still showing: an inlay of one colour set into another's surface
    # (for example a coloured insert in a panel). Only in a frame of joined imports, where its overlap is judged
    # as theirs (anywhere else it would fail the audit as a collision); buried deeper it shows too little to be
    # placed by its file
    def joined(a, b):
        return a in imported and b in imported and imported[a][0] == imported[b][0] and imported[a] != imported[b]

    # a saved frame whose members interpenetrate as no assembled pair may (the audit's own bar), imports joined into
    # it aside, is a layout. Its contacts give no joint evidence, so the largest part is the root and
    # every other part is attached by its own evidence (the turns the layout gave them still count: SAVED_TURN_*)
    if len(root) > 1:
        bounds = {o: boundary_samples(W[o], Wc[o], 1500, seed=21) for o in root}

        def sunk_in(a, b):
            q, w = bounds[a]
            return float(w[fields[b](q) < -EVID.audit_depth].sum() / w.sum()) > TREE.collide_share
        clash = [(a, b) for i, a in enumerate(root) for b in root[i + 1:]
                 if not joined(a, b) and (sunk_in(a, b) or sunk_in(b, a))]
        if clash:
            root, rr = [max(model, key=material)], {"floating": [], "sunk": {}, "layout": clash}
            stamp(f"graph: saved members interpenetrate ({clash}): the saved view is a layout; the largest part, "
                  f"{root[0]}, is the root")

    def inlaid(o):
        # it is an import of a joined frame, and every root part it is set into deeper than the audit allows is
        # another import of that frame
        if o not in imported:
            return False
        pts, wt = boundary_samples(W[o], Wc[o], 600, seed=21)
        hosts = [k for k in root if float(wt[fields[k](pts) < -EVID.audit_depth].sum() / wt.sum()) > TREE.collide_share]
        return all(joined(o, k) for k in hosts)
    inlays = sorted(o for o, share in rr["sunk"].items() if in_frame(o) and share < LAYOUT.inlay_sunk and inlaid(o))
    if inlays:
        root = root + inlays
        rr = {**rr, "sunk": {o: v for o, v in rr["sunk"].items() if o not in inlays}, "import_inlays": inlays}
        stamp(f"graph: sunk pieces kept with their import in the root as inlays: {inlays}")
    free = [o for o in model if o not in root]
    stamp(f"graph: root {len(root)} parts; free {free} (floating {rr['floating']}, sunk {list(rr['sunk'])})")
    nodes = {o: Node(o, names[o], W[o], np.eye(4), groups[group_of[o]].convention != "unanchored", group_of[o],
                     cutters=tuple(Wc[o]))
             for o in model}
    from .recess import _fingerprint
    shape_key = {o: (_fingerprint(W[o]), tuple(_fingerprint(c) for c in Wc[o])) for o in model}
    ready: set = set()

    def feats(o) -> Node:
        """The part's joint features, extracted the first time a search needs them: a part no search reaches (a
        root part no free part is offered to) costs nothing."""
        if o in ready:
            return nodes[o]
        ready.add(o)
        nodes[o].ports, nodes[o].pegs, nodes[o].rings, nodes[o].shafts = _disk_cache(
            "features", (FEATURE_VERSION, params_key("features"), shape_key[o]),
            lambda: (ports(W[o], cutters=tuple(Wc[o])), _piece_pegs(W[o], Wc[o]), rings(W[o], Wc[o]),
                     shafts(W[o], Wc[o])))
        stamp(f"graph: features of {o}: {len(nodes[o].ports)}p/{len(nodes[o].pegs)}g")
        if o in root:                                # a placed part offers only what nothing fills yet
            others = [k for k in root if k != o]

            def of(q, space=False):
                if not others:                       # a one-part root: nothing else can fill its features
                    return np.full(len(q), np.inf)
                # pockets are filled by others' material; a peg is taken by others' space, cavities included (a
                # peg seated in a neighbour's negative-volume socket is in use)
                return np.min(np.stack([(getattr(fields[k], "solid", fields[k]) if space else fields[k])(q)
                                        for k in others]), axis=0)
            nodes[o].ports = open_ports(nodes[o], of)
            nodes[o].pegs = open_pegs(nodes[o], lambda q: of(q, space=True))
            nodes[o].rings = open_ports(replace(nodes[o], ports=nodes[o].rings), of)
            nodes[o].shafts = open_pegs(replace(nodes[o], pegs=nodes[o].shafts), lambda q: of(q, space=True))
        return nodes[o]

    def featured(o) -> bool:
        return bool(feats(o).ports or nodes[o].pegs or nodes[o].rings or nodes[o].shafts)
    # each part's material boundary (shell faces its cutters leave and its cavity walls), each sample weighted by
    # the area it stands for: evidence, collision shares and the audit all measure shares of that area
    samples = {o: boundary_samples(W[o], Wc[o], 1500, seed=21) for o in model}
    cands: dict[int, list[Candidate]] = {o: [] for o in free}
    # tier 1: saved relations. Members of one saved frame are already posed in it, so the relation is identity;
    # a free member gets one candidate per saved neighbour (nearest first), scored on the same evidence
    for c in free:
        g = group_of[c]
        if groups[g].convention == "unanchored" or rr.get("layout") or files.get(c) in laid:
            continue                    # a layout's places say nothing of where its parts meet (nor do those of
            #                             the imports registered in it: a pair of hands laid out side by side)
        mates = [o for o in groups[g].members if o != c and files.get(o) not in laid]
        mates.sort(key=lambda o: float(np.linalg.norm(W[o].bounds.mean(0) - W[c].bounds.mean(0))))
        for p in mates[:3]:
            ev = evidence(feats(c), feats(p), np.eye(3), np.zeros(3), fields[c], fields[p], samples[c])
            cands[c].append(Candidate(c, p, np.eye(3), np.zeros(3), "saved", ev, ev["score"]))
    # structure: twins (left / right) and what the twins of the root touch
    # structure is read from material: a part's cavities change its shape and remove faces it could touch with
    shapes = shape_descriptors(W, {o: fields[o] for o in model}, Wc)
    twin = twins(W, descriptors=shapes)
    root_touch = touching_pairs({o: W[o] for o in root}, cutters={o: Wc[o] for o in root})
    stamp(f"graph: twins {sorted((a, b) for a, b in twin.items() if a < b)}")
    # tier 2: joint features, the structurally suggested parents first; every other part only when they give
    # no joint (methodical narrowing before any wide search)
    def joints(c, parents, seconds=None):
        found = []
        for p in parents:
            if p == c or not featured(p):
                continue
            # which of the parent's features are open depends on the rest of the root: key them by place and axis
            key = (SCORE_VERSION, FEATURE_VERSION, EVIDENCE_VERSION, params_key("mate"), shape_key[c], shape_key[p],
                   tuple(_feature_key(q) for q in nodes[p].ports), tuple(_feature_key(q) for q in nodes[p].pegs),
                   tuple(_feature_key(q) for q in nodes[p].rings + nodes[p].shafts))
            cached = _disk_cache("mate", key, lambda c=c, p=p: mate(feats(c), feats(p), fields[c], fields[p],
                                                                  seconds=seconds))
            # the cache is keyed by shape: the same pair of shapes may be other parts (another project, or twins)
            for cand in (replace(x, child=c, parent=p, evidence=dict(x.evidence)) for x in cached):
                tc, tp = twin.get(c), twin.get(p)
                if tc is not None and tp is not None and (tc, tp) in root_touch:
                    cand.score += TREE.twin_bonus
                    cand.evidence["structure"] = f"twin edge {tc}-{tp} in the root"
                if cand.score > 0.3:              # a joint that lines or touches something; weaker ones are noise
                    found.append(cand)
        return found
    # tiers 3 and 4 first, being cheap: rods reaching end to end between two parts of one saved frame (a chain
    # between handle and weapon), and parts with no saved place resting against the root where they fit closest
    rods = [o for o in free if rod_axis(samples[o]) is not None]
    frames = [] if rr.get("layout") else bridge_frames(groups, cores)     # a layout's gaps join nothing
    frames = [f for f in ([o for o in f if files.get(o) not in laid] for f in frames) if len(f) > 1]
    spanned = set()
    faces = {}

    def sites(o):
        if o not in faces:
            faces[o] = flat_faces(W[o], Wc[o], min_area=ROD.rod_face_mm2)
        return feats(o).ports, nodes[o].pegs, faces[o]
    for cand in rod_candidates(rods, frames, fields, samples, sites):
        cands.setdefault(cand.child, []).append(cand)
        spanned |= {cand.child, cand.parent} & set(rods)
    flex = frozenset(o for o in rods if flexible(W[o]))
    for c in free:
        if (groups[group_of[c]].convention == "unanchored" or files.get(c) in laid) and c not in spanned:
            cached = _disk_cache("contact", (SCORE_VERSION, params_key("contact"), "rest2", shape_key[c])
                                 + tuple(shape_key[k] for k in root),
                                 lambda c=c: contact_candidates(c, root, W, fields, samples))
            cands[c] += rebind_contacts(cached, c, root)
    # cut faces: a part's flat face pressed onto another part's of the same outline (cheap: outlines are compared
    # before any pose is scored). A root part offers only the faces no other root part covers
    floor = {o: cut_face_min(_weighted(samples[o])[1].sum()) for o in model}
    faces = {o: flat_faces(W[o], Wc[o], min_area=floor[o], bent=True) for o in model}
    extent = {o: material_extent(W[o], Wc[o], samples[o]) for o in model}     # read again for the smaller faces
    for o in model:
        for i in print_faces(W[o], faces[o], pose[o] @ np.linalg.inv(build[o]), extent[o]):
            faces[o][i]["printed"] = True

    def offered(p, j, pool=None):
        f = (pool or faces)[p][j]
        if p not in root or len(root) == 1:
            return True
        if "open" not in f:
            q = f["samples"] + CUT.cover_lift * f["normal"]
            near = np.zeros(len(q), bool)
            for k in root:
                if k != p:
                    near |= fields[k](q) < cover_touch(f)
            f["open"] = float(near.mean()) < CUT.cover_share
        return f["open"]
    for c in free:
        cands[c] += cut_candidates(c, list(model), faces, fields, samples, shapes, offered, feats,
                                   turn=lambda p, R, c=c: saved_turn(c, p, R, pose, saved, files, object_names))

    # with no saved frame relating any two parts (a plate layout, a default row), each part is as the file stores
    # it: when the surest evidence (proven cut faces) keeps every part's stored turn, the file kept the assembled
    # orientations (an exploded layout with no saved places), and its parts are read as one frame from then on
    unframed = not cores

    def same_frame(a, b):               # both posed by the saved view: their relative turn is the view's
        return ((unframed and bool(rr.get("orientation_kept")))
                or "unanchored" not in (groups[group_of[a]].convention, groups[group_of[b]].convention))
    kept = orientation_kept(cands, (lambda a, b: True) if unframed else same_frame)
    if kept:
        rr["orientation_kept"] = kept
        # a small part's cut face meets a face as small on a large part, under the large part's own floor (an ear
        # cut from the head: 17 mm2 against the head's 13 mm2 face, where the head compares faces of 40 mm2 and
        # up): each part also offers its smaller faces, down to what the smallest free part's floor is compared
        # with (``small_faces``), after its own so that their sites keep their names; a fit on one of these that
        # the first pass would have offered is offered here too (``fresh``)
        wide = small_faces(W, Wc, faces, floor, min((floor[c] for c in free), default=CUT.flat_min_mm2))
        for o in model:
            if len(wide[o]) > len(faces[o]):
                for i in print_faces(W[o], wide[o], pose[o] @ np.linalg.inv(build[o]), extent[o]):
                    wide[o][i]["printed"] = True
        for c in free:
            pool = {**wide, c: faces[c]}
            cands[c] += cut_candidates(c, [p for p in model if same_frame(c, p)], pool, fields, samples, shapes,
                                       lambda p, j, pool=pool: offered(p, j, pool), feats, kept_turn=LAYOUT.layout_turn_deg,
                                       fresh=lambda p, j: j >= len(faces[p]),
                                       turn=lambda p, R, c=c: saved_turn(c, p, R, pose, saved, files, object_names))
        stamp(f"graph: best cut faces of {kept} keep their {'stored' if unframed else 'saved'} turn: the "
              f"{'file' if unframed else 'saved view'} kept orientations; faces fitting loosely in it offered too")
    # with no saved frame the root is merely the largest part, and it may have been laid turned itself (a cape laid
    # flat to print): attachments onto it are measured from the turn it was laid with
    root_turn = {}
    laid_with = root_laid_with(cands, kept, root[0]) if unframed else None
    if laid_with is not None:
        root_turn[root[0]] = laid_with.R
        stamp(f"graph: the root {root[0]} was laid turned {_turn_deg(laid_with.R):.0f} deg (its cut with "
              f"{laid_with.child}): attachments onto it are measured from that turn")
    stamp("graph: cut faces " + ", ".join(f"{c}: {sum(x.source == 'cut' for x in cands[c])}" for c in free))
    # once every cut candidate is in, the looser layout fits included (they may be rivals); the saved-orientation
    # decision above reads no fingerprints, so it never rests on a mark a later rival takes away
    printed = fingerprint_cuts(cands)
    if printed:
        stamp(f"graph: cut outlines fitting as a fingerprint: {printed}")
    # joints: first to the structurally suggested parents and to the other free parts (a floating hand's partner
    # is usually another free part: its cuff); then, for parts no solid chain of edges anchors to the root yet,
    # every root part (methodical narrowing before any wide search)
    timing, searches = {}, []

    def searched(c, phase, seconds, stages, todo):
        searches.append({"part": c, "pass": phase, "seconds": round(seconds, 1), "candidates": len(cands[c]),
                         "stages": {k: {"seconds": round(t, 1), "tried": n} for k, (t, n) in stages.items()}})
        reached(todo)

    def reached(todo):
        if progress is not None:
            progress({"joint_searches": searches, "remaining": todo})
    for i, c in enumerate(free, 1):
        # one line per part, before and after: a run killed for memory shows which part's search grew
        stamp(f"graph: joint search {c} ({i} of {len(free)})")
        if featured(c):
            t1 = time.time()
            suggested = structure_parents(c, twin, root_touch, root) | {p for p in free if twin.get(p) and
                                                                        (twin.get(c), twin[p]) in root_touch}
            stages = {}
            cands[c] += joints(c, sorted(suggested | set(free)), stages)
            timing[c] = time.time() - t1
            stamp(f"graph: joint search {c}: {len(cands[c])} candidates in {timing[c]:.0f}s"
                  + (f" ({stage_report(stages)})" if stages else "") + f"; {cache_report()}")
            searched(c, "first", timing[c], stages, free[i:])   # not filtered by featured(): that extracts features
        else:
            reached(free[i:])                       # a part with nothing to search is reached all the same

    def solid(x):
        # the structure bonus alone does not make a weak joint solid; a rod's meeting is geometry, not a guess;
        # resting contact is the last resort, so it never spares a part the joint search
        if (x.source == "contact" or (x.child in rr["sunk"] and x.score < LAYOUT.sunk_move) or bare_cut(vars(x))
                or empty_plug(vars(x))):
            return False
        if x.source == "bridge":
            return _rod_meets(x)
        return x.score - (TREE.twin_bonus if "structure" in x.evidence else 0) >= TREE.solid

    def anchored():
        held, grew = set(root), True
        while grew:
            grew = False
            for c in free:
                if c not in held and any(x.parent in held and solid(x) for x in cands[c]):
                    held.add(c)
                    grew = True
        return held
    held = anchored()

    def widen(c, todo=()):                          # every root part the structure did not already suggest
        t1 = time.time()
        suggested = structure_parents(c, twin, root_touch, root)
        stamp(f"graph: joint search {c} widened to {len([p for p in root if p not in suggested])} root parts")
        stages = {}
        cands[c] += joints(c, [p for p in root if p not in suggested], stages)
        timing[c] = timing.get(c, 0.0) + time.time() - t1
        stamp(f"graph: joint search {c}: {len(cands[c])} candidates"
              + (f" ({stage_report(stages)})" if stages else "") + f"; {cache_report()}")
        searched(c, "widened", time.time() - t1, stages, list(todo))

    def tidy(c):
        # a resting place a root joint already explains is that joint (the more specific evidence), not a second
        # edge
        pts = _weighted(samples[c])[0]
        centre = pts.mean(0)
        at = [(x, x.R, x.t, x.R @ centre + x.t) for x in cands[c] if x.source == "joint" and x.parent in root]

        def same(x, R, t, a):                   # the same placement: same place and same orientation, or the part's
            if np.linalg.norm(x.R @ centre + x.t - a) > TREE.contact_same_mm:       # surface where the joint puts it
                return False                    # (a round peg spun about its axis fills the same socket)
            turn = np.degrees(np.arccos(np.clip((np.trace(x.R @ R.T) - 1) / 2, -1, 1)))
            if turn <= TREE.contact_same_deg:
                return True
            back = (pts[:400] @ x.R.T + x.t - t) @ R  # the rest's surface in the joint pose's part frame
            return float((np.abs(fields[c](back)) <= EVID.collide_depth).mean()) >= TREE.contact_same_surface
        # a seat is proof: a seated rest stays beside a joint at its place that proves nothing itself
        cands[c] = [x for x in cands[c] if x.source != "contact"
                    or not any(same(x, *j[1:]) and (proven(_as_edge(j[0])) or not x.evidence.get("seated"))
                               for j in at)]
        # a member the saved frame sank into others was still placed there by the designer: moving it elsewhere
        # needs more than a merely solid joint (a cover is not hung on a hand's knuckle because nothing better was
        # found); without such evidence it stays unattached, shown at its saved pose for judgment
        if c in rr["sunk"]:
            cands[c] = [x for x in cands[c] if x.score >= LAYOUT.sunk_move]
        # an attachment that keeps the turn the saved view gave the part relative to its parent (an exploded view:
        # the parts laid out apart, each still facing the way it faces when assembled) is unlikely by chance
        # (resting contact keeps the stored turn by its making: no sign that the layout kept it, so no bonus)
        for x in cands[c]:
            if x.source != "saved" and "layout_turn" not in x.evidence and same_frame(c, x.parent):
                turn = _turn_deg(root_turn[x.parent].T @ x.R if x.parent in root_turn else x.R)
                x.evidence["layout_turn"] = round(turn, 1)
                if (turn <= LAYOUT.layout_turn_deg and not x.evidence.get("saved_turn")    # once, with SAVED_TURN_*
                        and x.source != "contact"):
                    x.score += LAYOUT.layout_turn_weight

    def kept_turns():
        # when the saved view kept every part's orientation (``orientation_kept``), an attachment turning a part
        # far from it within that frame is a coincidence of shape (a peg fitting the wrong pocket): dropped. A part
        # every attachment turns was itself turned in the layout (a hand laid on its wrist to print): it keeps its
        # cut faces, since an outline met is no coincidence. A part left with nothing rests on the assembled
        # figure afterwards (``rest_on_figure``)
        if not rr.get("orientation_kept"):
            return
        dropped = {}
        for c in free:
            near = turn_kept(cands[c])
            turned = layout_turned(cands[c])
            if len(near) < len(cands[c]):
                dropped[c] = len(cands[c]) - len(near)
                cands[c] = near
            for x in cands[c]:
                # a cut keeping the orientation the layout kept for every part is borne out by the saved view, as a
                # cut keeping an edited piece's saved turn is (``saved_turn``): not two faces that merely match.
                # A part the layout itself turned (a hand laid on its wrist to print) is borne out by a cut whose
                # outline fits at one spin only (``one_spin``): the face it was cut from, met the one way it can be
                if x.source == "cut" and (x.evidence.get("layout_turn", LAYOUT.layout_kept_deg) <= LAYOUT.layout_turn_deg
                                          or (turned and x.evidence.get("one_spin")
                                              and not face_rivals(x, cands[c]))):
                    x.evidence["layout_kept"] = True
        stamp(f"graph: attachments turning a part over {LAYOUT.layout_kept_deg:.0f} deg from its saved turn dropped {dropped}")

    called = {o: part_name(object_names[o], volume_names[o]) for o in model}

    def kin(c, p):
        """What the two parts' names say of each other (a prior for near ties: see ``names``)."""
        return relation(called[c], called[p])

    def settle(st):
        """The state as it ends up once its chains hang, or None when one finds no free pose; its layouts' witnesses
        are checked again on the hung poses, as the chosen tree's are."""
        if not flex:
            return st
        trial = {**st, "poses": dict(st["poses"])}
        hang(trial, root, flex, fields, samples, log=lambda *a: None)
        if trial.get("hang_failed"):
            return None
        middle = lambda o: _weighted(samples[o])[0].mean(0)
        trial["edges"] = [e if (e.get("evidence") or {}).get("kind") != "saved layout" else
                          {**e, "evidence": {**e["evidence"], "witnessed": witnessed(e, trial["poses"], middle)}}
                          for e in trial["edges"]]
        return trial

    def choose():
        timed = begin(f"tree search: {len(free)} free parts, {sum(map(len, cands.values()))} candidates")
        states = select_tree(root, free, cands, fields, samples, log=stamp, flex=flex, kin=kin)
        timed()
        best, hung, src = states[0], [], states[0]
        if flex:
            # the parts beyond a chain were not collision-checked during selection: the first state whose chains
            # all find a free hanging pose wins (among those attaching as many parts); otherwise the best one
            # hanging moves what lies beyond a chain, a layout's witnesses too: each hung tree's layouts are checked
            # again, and one that keeps them all witnessed is taken over an earlier one that loses one
            middle = lambda o: _weighted(samples[o])[0].mean(0)
            first = None
            for k, st in enumerate(states, 1):
                if len(st["poses"]) < len(states[0]["poses"]):
                    break
                stamp(f"graph: hanging the chains of tree {k} of {len(states)}")
                trial = {**st, "poses": dict(st["poses"])}
                done = hang(trial, root, flex, fields, samples, log=stamp)
                if trial.get("hang_failed"):
                    continue
                trial["edges"] = [e if (e.get("evidence") or {}).get("kind") != "saved layout" else
                                  {**e, "evidence": {**e["evidence"], "witnessed": witnessed(e, trial["poses"], middle)}}
                                  for e in trial["edges"]]
                first = first or (trial, done, st)
                if not any(unwitnessed(e) for e in trial["edges"]):
                    first = (trial, done, st)
                    break
            if first:
                best, hung, src = first
        return states, best, hung, src

    wide = [c for c in free if c not in held and featured(c)]
    reached(wide)                                   # a widened pass is checkpointed before its first search
    for i, c in enumerate(wide, 1):
        widen(c, wide[i:])
    # a free part or saved sub-assembly that no evidence ties to anything outside itself (a featureless trio, a
    # singleton saved alone) rests where it fits closest against any other part, root or free, each in its own frame
    loose = []
    # a print layout's pieces share no frame (``laid``): each is a unit of its own
    unit_of = {c: (group_of[c], c if files.get(c) in laid else -1) for c in free}
    for g in sorted(set(unit_of.values())):
        unit = [o for o in free if unit_of[o] == g]
        if any(x.parent not in unit and x.source != "contact" for o in unit for x in cands[o]):
            continue                      # resting contacts already found against the root are compared below
        for c in unit:
            for p in model:
                if p not in unit:
                    cached = _disk_cache("contact", (SCORE_VERSION, params_key("contact"), "rest-any", shape_key[c],
                                                     shape_key[p]),
                                         lambda c=c, p=p: contact_candidates(c, [p], W, fields, samples))
                    cands[c] += rebind_contacts(cached, c, [p])
        stamp(f"graph: {unit} tied to nothing: resting contact against every part, "
              + ", ".join(f"{c}: {sum(x.source == 'contact' for x in cands[c])}" for c in unit))
        for c in unit:
            on = distinct_rest(cands[c])  # None too when no surface takes it at all: a person places it
            if on is None:
                loose.append(c)
            # only rests on the part it clearly rests on stay: a lesser one elsewhere is as arbitrary as any
            cands[c] = [x for x in cands[c] if x.source != "contact" or x.parent == on]
    if loose:
        stamp(f"graph: {loose} have no clearly best resting place: left loose")
    if unframed and rr.get("orientation_kept"):
        # a file that kept the assembled orientations but saved no places: every free part is also offered where its
        # surface fits closest against each other part, turned as stored (``fit_candidates``)
        from .fit import FIT, FIT_VERSION, fit_candidates
        done = begin("fit search")
        dense, inner = {}, {}

        def dense_of(o):
            if o not in dense:
                dense[o] = boundary_samples(W[o], Wc[o], FIT.fit_samples, seed=23)
            return dense[o]
        found = fit_candidates(free, list(model), fields, samples, dense_of,
                               lambda o: _inner_of(o, fields, samples, inner),
                               lambda a, b, R, cap, compute: _disk_cache(
                                   # the parts' ids too: their volume samples are drawn with the id as seed
                                   "fit", ("pair", FIT_VERSION, params_key("fit"), shape_key[a], shape_key[b], a, b,
                                           None if R is None else tuple(np.round(R, 6).ravel()),
                                           None if cap is None else round(cap)), compute),
                               turns=root_turn, log=stamp)
        for c in free:                  # the fit search reads every part, not only the root: it replaces resting
            cands[c] = [x for x in cands[c] if x.source != "contact"]           # contact against the root
        for x in found:
            cands[x.child].append(x)
        done()
        stamp("graph: fit search " + ", ".join(f"{c}: {sum(x.evidence.get('fit', False) for x in cands[c])}"
                                               for c in free))
    for c in cands:
        tidy(c)
    kept_turns()
    stamp(f"graph: features of {len(ready)} of {len(model)} parts: "
          + ", ".join(f"{o}: {len(nodes[o].ports)}p/{len(nodes[o].pegs)}g" for o in model
                      if o in ready and (nodes[o].ports or nodes[o].pegs)))
    stamp("graph: joint search " + ", ".join(f"{c}: {v:.0f}s" + ("" if c in held else " (widened)")
                                            for c, v in timing.items()))
    stamp("graph: candidates " + ", ".join(f"{c}: {len(v)}" for c, v in cands.items())
          + (f"; flexible rods {sorted(flex)}" if flex else ""))
    def add_layouts():
        # found afresh from all the evidence so far (a late search may bear a frame out better): the layouts found
        # before, and their tags on the witnesses' own candidates, are replaced
        for c in cands:
            cands[c] = [x for x in cands[c] if x.evidence.get("kind") != "saved layout"]
            for x in cands[c]:
                x.evidence.pop("layouts", None)
        new = borne_layouts(groups, root, cands, {o: _weighted(samples[o])[0].mean(0) for o in free},
                            apart={o for g in groups for o in g.members if files.get(o) in laid})
        for x in new:
            cands[x.child].append(x)
        return new
    done = begin("saved layouts")
    layouts = add_layouts()
    done()
    if layouts:
        frames = {}
        for y in layouts:
            frames.setdefault((y.parent, str(y.evidence["borne_out_by"])), []).append(y)
        stamp("graph: saved layouts borne out: " + "; ".join(
            f"{sorted(y.child for y in ys)} on {ys[0].parent} by "
            + " and ".join(f"{c} {s} on {p}" for c, p, s, _ in ys[0].evidence["borne_out_by"])
            for ys in frames.values()))
    states, best, hung, src = choose()
    # a part was spared the wide search because a chain of solid edges seemed to hold it; if the tree could not
    # use that chain (its edges collide once composed), the part is searched against every root part after all
    late = [c for c in free if c in held and c not in best["poses"] and featured(c)]
    if late:
        stamp(f"graph: {late} held only by edges the tree could not use; searching every root part")
        reached(late)
        for i, c in enumerate(late, 1):
            widen(c, late[i:])
            tidy(c)
        kept_turns()
        done = begin("saved layouts after the wider search")
        add_layouts()                               # the wider search may bear out a saved frame's layout too
        done()
        states, best, hung, src = choose()
    stamp(f"graph: tree attaches {len(best['poses']) - len(root)} of {len(free)} free parts, score {best['score']:.2f}")
    done = begin("spare variants")
    spares = spare_variants([o for o in free if o not in best["poses"] and groups[group_of[o]].convention == "unanchored"],
                            best, cands, shapes, fields, samples)
    shipped_alone(spares, files, best["poses"])
    done()
    if spares:
        stamp(f"graph: spare variants left out: {spares}")
    close_moves: list = []
    done = begin("close alternatives")
    close = close_alternatives([s for s in states if s is not src], best, root, samples, moves=close_moves, looks=looks,
                               exempt=set(flex) | {o for h in hung for o in h.get("hanging", [])},
                               # only a tree that holds a chain is hung, and only those count toward the cap
                               settle=settle if flex else None, hangs=lambda s: any(o in s["poses"] for o in flex))
    done()
    if rr.get("orientation_kept"):
        done = begin("rests on the assembled figure")
        rested = rest_on_figure(best, [o for o in free if o not in spares], W, fields, samples,
                                framed={o for o in model if groups[group_of[o]].convention != "unanchored"},
                                root=root, fixed={o for h in hung for o in [h["rod"], *h.get("hanging", [])]})
        done()
        if rested:
            stamp("graph: rest on the assembled figure in their saved orientation: " + ", ".join(
                f"{c} on {p}" + (f" (was on {e['parent']} by a {e['source']} turning it "
                                 f"{e['evidence'].get('layout_turn')} deg)" if e else "")
                for c, (p, e) in rested.items()))
            # alternatives were compared with the tree before its rests, which is no longer the tree chosen
            close, close_moves[:] = [], []
    if close:
        stamp("graph: close alternatives " + "; ".join(
            f"{a['parts']} placed elsewhere ({a['moved_mm']} mm) at {a['score']:.2f}" for a in close))
    report = {"root": root, "root_report": {"floating": rr["floating"], "sunk": {str(k): v for k, v in rr["sunk"].items()},
                                                 "import_kept": rr.get("import_kept", []),
                                                 "import_inlays": rr.get("import_inlays", []),
                                                 **({"layout": [list(x) for x in rr["layout"]]} if rr.get("layout") else {}),
                                                 **({"orientation_kept": rr["orientation_kept"]}
                                                    if rr.get("orientation_kept") else {})},
              "free": free, "edges": best["edges"], "agreeing": [list(p) for p in best.get("agreeing", [])],
              "unattached": [o for o in free if o not in best["poses"] and o not in spares],
              "spare_variants": [{"part": c, **v} for c, v in spares.items()],
              "loose": [o for o in loose if o not in best["poses"]], "hanging": hung, "close_alternatives": close,
              "seconds": round(time.time() - t0, 1)}
    if export:
        def feat(n):
            if n.oid not in ready:
                return {"features": "not extracted: no search needed them"}
            return {"pockets": [{"volume": round(p.volume, 1), "depth": round(p.depth, 2), "axis": np.round(p.axis, 3).tolist(),
                                 "centre": np.round(p.centre, 2).tolist()} for p in n.ports],
                    "pegs": [{"volume": round(g.volume, 1), "length": round(g.length, 2), "radius": round(g.radius, 2),
                              "axis": np.round(g.axis, 3).tolist(), "centre": np.round(g.centre, 2).tolist()} for g in n.pegs]}
        doc = {"nodes": [{"id": o, "name": names[o], "role": "root" if o in root else "free",
                          "why_free": None if o in root else ("floating" if any(o in c for c in rr["floating"]) else
                                                             "sunk" if o in rr["sunk"] else groups[group_of[o]].convention),
                          **feat(nodes[o])} for o in model],
               "candidates": [{"child": c.child, "parent": c.parent, "source": c.source, "tier": TIERS[c.source],
                               "score": round(c.score, 4), "evidence": c.evidence,
                               "matrix": np.round(c.matrix(), 5).tolist()} for v in cands.values() for c in v],
               "tree": best["edges"], "unattached": report["unattached"], "spare_variants": report["spare_variants"],
               "loose": report["loose"], "hanging": hung, "close_alternatives": close,
               "sub_assemblies": best.get("units"), "rejected_attachments": best.get("rejected"),
               "alternatives": [{"score": round(s["score"], 4), "attached": len(s["poses"]) - len(root),
                                 "edges": [(e["child"], e["parent"], e["source"]) for e in s["edges"]]} for s in states[1:6]]}
        Path(export).parent.mkdir(parents=True, exist_ok=True)
        Path(export).write_text(json.dumps(doc, indent=1))
    report["world"] = {o: (best["poses"][o] @ pose[o]) for o in best["poses"]}     # object-level poses
    report["close_moves"] = close_moves      # each close alternative's moves on top of "world" (not exported)
    report["fallback_world"] = {o: pose[o] for o in [*report["unattached"], *spares]}  # where the saved frame put them
    # two imports joined into one saved frame, both still where it put them, interpenetrate where the designer's
    # colours do. Audited here on the graph's own poses, an overlap between them is a
    # judgment item to check when assembling, not a collision (``imported``, above)
    def joined_apart(a, b):
        return a in root and b in root and joined(a, b)
    done = begin("collision audit") if audit else (lambda: None)
    report["collisions"], report["joined_collisions"] = (
        audit_collisions(best["poses"], fields, samples, names, split=joined_apart) if audit else (None, None))
    if audit:
        # coincident solids put no surface sample inside each other: their shared volume is checked as well
        seen = {(c["part"], c["other"]) for c in report["joined_collisions"]}
        ids = [o for o in best["poses"] if o in imported]
        corners = lambda lo, hi: np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                                           for z in (lo[2], hi[2])])
        box = {o: corners(*W[o].bounds) @ best["poses"][o][:3, :3].T + best["poses"][o][:3, 3] for o in ids}
        box = {o: (c.min(0), c.max(0)) for o, c in box.items()}
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                pa, pb = f"{names.get(a, a)}#{a}", f"{names.get(b, b)}#{b}"
                if (not joined_apart(a, b) or (pa, pb) in seen or (pb, pa) in seen
                        or np.any(box[a][0] > box[b][1]) or np.any(box[b][0] > box[a][1])):
                    continue
                share = max(shared_volume(W[a], fields[a], best["poses"][a], fields[b], best["poses"][b]),
                            shared_volume(W[b], fields[b], best["poses"][b], fields[a], best["poses"][a]))
                if share > LAYOUT.joined_shared:
                    report["joined_collisions"].append({"part": pa, "other": pb, "shared_volume": round(share, 4)})
    done()
    # the chosen tree joins parts by evidence; whether the placed parts really form one piece is checked here
    done = begin("connected pieces and cut faces left apart")
    placed = {o: W[o].copy().apply_transform(best["poses"][o]) for o in best["poses"]}
    placed_cuts = {o: [c.copy().apply_transform(best["poses"][o]) for c in Wc[o]] for o in best["poses"]}
    report["components"] = ([sorted(c) for c in _components(placed, cutters=placed_cuts)] if len(placed) > 1
                            else [list(placed)])
    del placed, placed_cuts                         # posed copies of every part: not held through the checks below
    # the two faces of a connector cut, both bare: the cut was never put back together, whatever the edges say
    placed_ids = list(best["poses"])

    def open_features(o) -> Node:
        """The part's pockets that no other placed part fills and pegs no other placed part takes, as placed."""
        n, M = feats(o), best["poses"][o]

        def of(q, space=False):
            w = np.asarray(q, float) @ M[:3, :3].T + M[:3, 3]
            d = np.full(len(w), np.inf)
            for k in placed_ids:
                if k != o:
                    Mk = best["poses"][k]
                    f = getattr(fields[k], "solid", fields[k]) if space else fields[k]
                    d = np.minimum(d, f((w - Mk[:3, 3]) @ Mk[:3, :3]))
            return d
        return replace(n, ports=open_ports(n, of), pegs=open_pegs(n, lambda q: of(q, space=True)))
    report["parted_faces"] = (parted_faces({o: W[o] for o in placed_ids}, best["poses"], fields, shapes,
                                           open_features, cutters=Wc, names=names,
                                           floors={o: cut_face_min(_weighted(samples[o])[1].sum()) for o in placed_ids})
                            if len(placed_ids) > 1 else [])
    done()
    if report["parted_faces"]:
        stamp("graph: cut faces left apart " + "; ".join(f"{p['part']} {p['face_mm2']} mm2 / {p['other']} "
                                                          f"{p['other_face_mm2']} mm2" for p in report["parted_faces"]))
    # an open mesh has an unsigned field: nothing can be found inside it, so its collisions are unauditable
    report["open_meshes"] = sorted(f"{names[o]}#{o}" for o in best["poses"] if not getattr(fields[o], "closed", True))
    if report["collisions"]:
        stamp("graph: collisions " + "; ".join(f"{c['part']} in {c['other']} {c['share']:.1%}"
                                                for c in report["collisions"]))
    report["node_world"] = best["poses"]
    report["nodes"], report["W"], report["fields"], report["samples"] = nodes, W, fields, samples
    return report
