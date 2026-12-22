"""Place rigid groups relative to each other by translation, using what is already known.

Each group (parts whose relative poses are known, e.g. from Studio's saved assembly) becomes one rigid body with
a signed-distance field of its solids. Cutter volumes (negative parts) are subtracted, so a pin sitting in a
designed hole is not counted as interpenetration. Groups are placed largest first; each new group is fitted
against everything already placed:

* bounds: only translations where the moving group's box meets the placed boxes (plus a margin);
* symmetry prior: when the placed assembly and the moving group are both mirror-symmetric about planes
  normal to the same axis, those planes are aligned and that axis is searched only in a narrow window;
* evidence order: the saved-frame position (translation 0 - groups decoded from one file often share its frame)
  is kept when it is valid (no interpenetration) and seats the group comparably to the best geometric fit
  (contact at least SAVED_CONTACT_RATIO of the best, scale-free): a designer's saved placement outranks "more
  contact somewhere else", but a saved position that merely grazes the assembly loses;
* seeds: the saved-frame position plus the best distinct minima of a coarse
  batched grid sized from an evaluation budget (cost estimated before running, no blind timeouts), each
  refined with Nelder-Mead;
* ambiguity: the best and the best *distinct* alternative are both reported; a small margin is flagged.

Objective: interpenetration deeper than one voxel is penalised, surface contact is rewarded, in both directions
(moving samples in the placed field, placed samples in the moving field).

Unanchored small parts whose size matches a cutter hole are seated in that hole (connectors / dowels).
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from scipy.optimize import minimize

from ..mesh.model import DisjointSets, Mesh
from ..mesh.sdf import SDF, surface_points
from .params import DEFAULT, group

BRIDGE = group("bridges")
PLACE = group("placement")
# former module constants other modules and tests read: the defaults (the active values are the
# GraphParams' in force, read through the groups above)
BRIDGE_REACH = DEFAULT.bridges.bridge_reach
BRIDGE_TOUCH = DEFAULT.bridges.bridge_touch

# Effort presets: SDF lookups for the coarse stage of one group, and the candidate cap.
EFFORT = {"fast": (8.0e6, 6000), "normal": (6.0e7, 40000), "thorough": (2.4e8, 150000)}


def area_samples(mesh: Mesh, n: int, seed: int = 0, return_faces: bool = False):
    rng = np.random.default_rng(seed)
    a = mesh.area_faces
    if not len(a) or a.sum() <= 0:
        return (mesh.vertices[: n], None) if return_faces else mesh.vertices[: n]
    idx = rng.choice(len(a), size=n, p=a / a.sum())
    tri = mesh.triangles[idx]
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    pts = tri[:, 0] + (tri[:, 1] - tri[:, 0]) * u[:, None] + (tri[:, 2] - tri[:, 0]) * v[:, None]
    return (pts, idx) if return_faces else pts


_IDENTITY = np.eye(3)
_POOL = None
WORKERS = max(1, min(8, os.cpu_count() or 1))     # threads of ``pmap``


def pmap(fn, items: list) -> list:
    """Map over threads. Field lookups (scipy.ndimage) and large numpy operations release the GIL, so batches
    of candidate evaluations run on all cores; results keep the input order (deterministic)."""
    global _POOL
    if len(items) < 2:
        return [fn(x) for x in items]
    if _POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        _POOL = ThreadPoolExecutor(max_workers=WORKERS)
    return list(_POOL.map(fn, items))


def _bridge_state() -> dict:
    """What every orientation of a rod tried in one bridge search shares: the placed pieces (read on first use),
    their sample gaps and their material fields (``RigidAssembler.place_bridging``)."""
    return {"comps": None, "fields": {}, "lock": threading.Lock(), "gaps": {}}


@dataclass
class Body:
    """One rigid group. World = rotation @ base + position, where "base" is the frame its meshes were built in.

    ``sdf_local``/``samples``/``local_bounds`` work in the *rotated* local frame (world - position), so callers
    that add or subtract ``position`` are rotation-aware without knowing it; ``to_base`` maps world points
    back to the base frame (for exact tests on the stored meshes). The rotation is applied at query time:
    trying an orientation never rebuilds a field."""
    name: str
    solids: Mesh
    cutters: Optional[Mesh] = None
    # the separate closed pieces behind ``solids``/``cutters``: overlapping pieces break a parity inside test
    # on their concatenation, so exact tests use "inside any piece"
    solid_pieces: list = field(default_factory=list)
    cutter_pieces: list = field(default_factory=list)
    piece_names: list = field(default_factory=list)   # a label per solid piece (reports only)
    # per solid piece, the indices into ``cutter_pieces`` of its own object's cutters: a negative volume cuts
    # only the object it belongs to, not an insert of another object seated in it (empty: every cutter, the
    # body being one object)
    piece_cutters: list = field(default_factory=list)
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    placed: bool = False
    _field: Optional[SDF] = None
    _cut: Optional[SDF] = None

    def fields(self, voxel: Optional[float]) -> None:
        if self._field is None:
            self._field = SDF(self.solids, voxel=voxel)
            self._cut = SDF(self.cutters, voxel=self._field.voxel) if self.cutters is not None else None
            # pieces another object's cutter reaches (an insert seated in a host's socket) keep their material:
            # each is added back minus its own cutters only
            keep = []
            for own, ks in self._shielded().items():
                solid = SDF(Mesh.concatenate([self.solid_pieces[k] for k in ks]), voxel=self._field.voxel)
                cut = SDF(Mesh.concatenate([self.cutter_pieces[i] for i in own]), voxel=self._field.voxel) \
                    if own else None
                keep.append((solid, cut))
            self.__dict__["_keep"] = keep

    def _shielded(self) -> dict:
        """{own cutter indices: piece indices} of the solid pieces that a cutter of another object reaches into
        (``_reaches``): those the body-wide "solids minus cutters" would wrongly cut. Empty without
        ``piece_cutters`` (one object) or when no cutter reaches another object's piece. A cutter that only
        touches another object's piece (a cut connector's mouth on the cut face) does not reach it: there the
        body-wide subtraction is the same material, and it keeps deciding the faces they share."""
        out: dict = {}
        if not self.piece_cutters or not self.cutter_pieces:
            return out
        key = tuple(id(m) for m in self.solid_pieces) + tuple(id(c) for c in self.cutter_pieces)
        cached = self.__dict__.get("_shielded_cache")
        if cached is not None and cached[0] == key:
            return cached[1]
        testers: dict = {}                               # one inside test per mesh, however many pairs share it
        for k, m in enumerate(self.solid_pieces):
            own = tuple(self.piece_cutters[k]) if k < len(self.piece_cutters) else tuple(range(len(self.cutter_pieces)))
            mine = [self.cutter_pieces[i] for i in own]
            if any(i not in own and _reaches(c, m, mine, testers) for i, c in enumerate(self.cutter_pieces)):
                out.setdefault(own, []).append(k)
        self.__dict__["_shielded_cache"] = (key, out, list(self.solid_pieces), list(self.cutter_pieces))
        return out

    def material(self, q: np.ndarray) -> np.ndarray:
        """Signed distance to the body's material in its base frame: its solids minus their own objects'
        cutters (the voxel fields; ``fields`` first)."""
        s = self._field(q)
        if self._cut is not None:
            s = np.maximum(s, -self._cut(q))
        for solid, cut in self.__dict__.get("_keep") or ():
            s = np.minimum(s, np.maximum(solid(q), -cut(q)) if cut is not None else solid(q))
        return s

    def sdf_local(self, p: np.ndarray) -> np.ndarray:
        # rotated-local -> base (R^T p, row vectors); skipped for the stored orientation (most queries)
        q = p if self.rotation is _IDENTITY or np.array_equal(self.rotation, _IDENTITY) else p @ self.rotation
        return self.material(q)

    def sdf_below(self, p: np.ndarray, below: float) -> np.ndarray:
        """``sdf_local(p)`` wherever it is ``below`` or less; elsewhere it may read inf instead (a caller that only
        weighs values up to ``below`` gets the same answer). A point further than ``max(below, 0)`` outside the
        box of the body's fields on some axis is at least that far from its material (each field reads at least
        its distance to its grid box out there), so only points inside that padded box are looked up."""
        if self._field is None:
            return self.sdf_local(p)
        lo, hi = self._turned_box()
        pad = max(float(below), 0.0)
        near = np.all((p >= lo - pad) & (p <= hi + pad), axis=1)
        if near.all():
            return self.sdf_local(p)
        out = np.full(len(p), np.inf)
        if near.any():
            out[near] = self.sdf_local(p[near])
        return out

    def _turned_box(self) -> tuple[np.ndarray, np.ndarray]:
        """The box (rotated-local frame) holding every field ``material`` reads at the current rotation."""
        cache = self.__dict__.setdefault("_box_cache", {})
        key = self.rotation.tobytes()
        if key not in cache:
            fs = [self._field] + [solid for solid, _ in self.__dict__.get("_keep") or ()]
            lo, hi = np.min([f.lo for f in fs], axis=0), np.max([f.hi for f in fs], axis=0)
            corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            turned = corners @ self.rotation.T                 # base -> rotated-local (sdf_local's inverse)
            cache[key] = (turned.min(axis=0), turned.max(axis=0))
        return cache[key]

    def samples(self, n: int, seed: int = 0) -> np.ndarray:
        key = (n, seed)
        cache = self.__dict__.setdefault("_sample_cache", {})
        if key not in cache:
            pts, faces = area_samples(self.solids, n * 2, seed, return_faces=True)
            if self.cutter_pieces:
                # material removed by a cutter is not surface (e.g. a cut face across a hole's mouth); decided
                # exactly - a voxel field misplaces the boundary by up to a voxel. A cutter removes only its own
                # object's surface: samples on a piece another object's cutter reaches face its own cutters only
                from ..mesh.inside import inside_tester
                cutters = {None: list(range(len(self.cutter_pieces)))}
                piece = np.full(len(pts), -1)
                shielded = self._shielded()
                counts = [len(m.faces) for m in self.solid_pieces]
                if shielded and faces is not None and sum(counts) == len(self.solids.faces):
                    piece = np.searchsorted(np.cumsum(counts), faces, side="right")
                    for own, ks in shielded.items():
                        cutters[own] = list(own)
                removed = np.zeros(len(pts), bool)
                for own, idx in cutters.items():
                    ks = shielded.get(own, []) if own is not None else []
                    mine = np.isin(piece, ks) if own is not None else ~np.isin(piece, [k for v in shielded.values()
                                                                                      for k in v])
                    for i in idx:
                        c = self.cutter_pieces[i]
                        lo, hi = c.bounds
                        box = np.all((pts >= lo - 1e-6) & (pts <= hi + 1e-6), axis=1) & ~removed & mine
                        if box.any():
                            removed[box] = inside_tester(c).contains(pts[box])
                pts = pts[~removed]
            elif self._cut is not None:
                pts = pts[self._cut(pts) > 0]
            cache[key] = pts[:n]
        return cache[key] @ self.rotation.T

    def boundary_samples(self, n: int, seed: int = 0) -> np.ndarray:
        """``samples`` plus its cutters' walls where they bound material (inside a solid piece, inside no other
        cutter), mixed so any prefix is a fair subsample; the same as ``samples`` without cutters."""
        pts = self.samples(n, seed)
        if not self.cutter_pieces:
            return pts
        key = ("walls", n, seed)
        cache = self.__dict__.setdefault("_sample_cache", {})
        if key not in cache:
            from .contact import inside_any
            walls = []
            shielded = self._shielded()
            for i, c in enumerate(self.cutter_pieces):
                w = area_samples(c, max(50, n // 10), seed=seed + 101 + i)
                if not shielded:
                    w = w[inside_any(w, self.solid_pieces or [self.solids])]
                    others = [d for j, d in enumerate(self.cutter_pieces) if j != i]
                    if others and len(w):
                        w = w[~inside_any(w, others)]
                else:
                    w = self._owned_walls(i, w)
                walls.append(w)
            cache[key] = np.vstack(walls)
        walls = cache[key] @ self.rotation.T
        out = np.vstack([pts, walls])
        return out[np.random.default_rng(seed).permutation(len(out))]

    def _owned_walls(self, i: int, w: np.ndarray) -> np.ndarray:
        """Points ``w`` of cutter ``i``'s surface that bound material when cutters cut only their own objects:
        inside a piece that ``i`` cuts and none of that piece's other cutters, and outside every other piece's
        material (another object's insert, or the host around an insert's own cavity)."""
        from .contact import inside_any
        own = [list(self.piece_cutters[k]) if k < len(self.piece_cutters) else list(range(len(self.cutter_pieces)))
               for k in range(len(self.solid_pieces))]
        keep = np.zeros(len(w), bool)
        for k, m in enumerate(self.solid_pieces):
            if i not in own[k] or not len(w):
                continue
            hit = inside_any(w, [m]) & ~keep
            rest = [self.cutter_pieces[j] for j in own[k] if j != i]
            if rest and hit.any():
                hit[hit] = ~inside_any(w[hit], rest)
            keep |= hit
        for k, m in enumerate(self.solid_pieces):
            if i in own[k] or not keep.any():
                continue
            hit = keep & inside_any(w, [m])
            cut = [self.cutter_pieces[j] for j in own[k]]
            if cut and hit.any():
                hit[hit] = ~inside_any(w[hit], cut)
            keep &= ~hit
        return w[keep]

    def to_base(self, world: np.ndarray) -> np.ndarray:
        return (world - self.position) @ self.rotation

    @property
    def local_bounds(self) -> np.ndarray:
        lo, hi = self.solids.bounds
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        c = corners @ self.rotation.T
        return np.array([c.min(0), c.max(0)])

    @property
    def bounds(self) -> np.ndarray:
        return self.local_bounds + self.position

    def pose(self) -> np.ndarray:
        """4x4 applied on top of the base frame: world = pose @ base."""
        m = np.eye(4)
        m[:3, :3] = self.rotation
        m[:3, 3] = self.position
        return m


def _symmetry_plane(sdf: Callable, pts: np.ndarray, lo: np.ndarray, hi: np.ndarray, axis: int, tol: float):
    """Best mirror plane normal to ``axis`` near the box centre; returns (coordinate, median residual)."""
    extent = hi[axis] - lo[axis]
    centre = (lo[axis] + hi[axis]) / 2
    cap = max(0.5, 0.05 * extent)          # clipped mean: robust to a few asymmetric features, but (unlike a
    best = (centre, np.inf)                # median) not blind to faces that slide when the plane is wrong
    for c in np.linspace(centre - 0.1 * extent, centre + 0.1 * extent, 81):
        q = pts.copy()
        q[:, axis] = 2 * c - q[:, axis]
        err = float(np.mean(np.minimum(np.abs(sdf(q)), cap)))
        if err < best[1]:
            best = (c, err)
    return best


class RigidAssembler:
    def __init__(self, bodies: list[Body], voxel: Optional[float] = None, log=print, samples: int = 3000,
                 effort: str = "normal", trust_saved_frame: bool = True):
        self.bodies = bodies
        self.trust_saved_frame = trust_saved_frame   # False when positions are unknown (no saved arrangement)
        self.budget, self.max_candidates = EFFORT[effort]
        self.voxel = voxel
        self.log = log
        self.samples = samples
        self._bridge_tally: Optional[dict] = None    # what the last bridge search looked at (its log line)
        self.results: dict[str, dict] = {}
        # optional exact scorer (mov, translation) -> objective on exact geometry; set by the caller. Coarse fields
        # cannot see walls or clearance gaps thinner than two voxels, so the final choice between candidate
        # seats is made on exact geometry when available.
        self.exact_objective: Optional[Callable] = None
        self.recess_of: dict[str, object] = {}          # body name -> the Recess it was seated in
        self._bridge: Optional[dict] = None            # while a rod's orientations are tried: what they share

    # -- scoring ------------------------------------------------------------------------------
    def _placed_sdf(self, p: np.ndarray, below: Optional[float] = None) -> np.ndarray:
        """Signed distance to the placed bodies' material. With ``below``: exact wherever it is ``below`` or less,
        possibly inf elsewhere (``Body.sdf_below``: each body is read only near its own box)."""
        placed = [b for b in self.bodies if b.placed]
        if below is None:
            return np.min(np.stack([b.sdf_local(p - b.position) for b in placed]), axis=0)
        out = np.full(len(p), np.inf)
        for b in placed:
            np.minimum(out, b.sdf_below(p - b.position, below), out=out)
        return out

    def _objective(self, mov: Body, pm: np.ndarray, pf: np.ndarray, slack: float = 0.0):
        """``slack``: position uncertainty of the stage calling it. A coarse grid with step h only knows positions to
        +-h/2, so overlap up to that is not yet penalised (narrow seats such as a peg in its socket would otherwise
        be rejected at the grid points around them)."""
        # both bands widen with the stage's uncertainty: a grid point up to slack away from a snug seat (a belt
        # hugging a waist, a peg in its socket) sees neither its contact nor its clearance exactly
        tol = max(0.4, mov._field.voxel, slack)   # contact band
        deep = max(tol, slack)                     # penetration allowance

        def cost(ts: np.ndarray) -> np.ndarray:
            ts = np.atleast_2d(ts)
            k = len(ts)
            # only distances within the contact band count (penetration lies below it): further ones are not read
            s1 = self._placed_sdf((pm[None] + ts[:, None]).reshape(-1, 3), below=tol).reshape(k, -1)
            s2 = mov.sdf_below((pf[None] - ts[:, None]).reshape(-1, 3), tol).reshape(k, -1)
            out = np.zeros(k)
            for s in (s1, s2):
                pen = np.clip(-s - deep, 0, None)
                out += 25 * pen.mean(1) + 2.5 * (pen > 0).mean(1) - 0.5 * (np.abs(s) <= tol).mean(1)
            return out
        return cost

    def _stats(self, mov: Body, t: np.ndarray, pm: np.ndarray) -> dict:
        s = self._placed_sdf(pm + t)
        deep = max(0.4, mov._field.voxel)
        return {"contact_fraction": round(float((np.abs(s) <= deep).mean()), 4),
                "penetrating_fraction": round(float((s < -deep).mean()), 4),
                "max_depth_mm": round(float(max(0.0, -s.min())), 3)}

    # -- placement ----------------------------------------------------------------------------
    def _search(self, mov: Body, budget: Optional[tuple] = None) -> dict:
        """Translation search for ``mov`` at its current rotation. No side effects; returns the result."""
        t0 = time.time()
        mov.fields(self.voxel)
        placed = [b for b in self.bodies if b.placed]
        pm = mov.samples(self.samples, seed=1)
        pf = np.vstack([b.samples(max(200, self.samples // len(placed)), seed=2) + b.position for b in placed])
        flo = np.min([b.bounds[0] for b in placed], axis=0)
        fhi = np.max([b.bounds[1] for b in placed], axis=0)
        mlo, mhi = mov.local_bounds
        margin = 2.0
        lo, hi = flo - mhi - margin, fhi - mlo + margin
        prior = {}
        for axis in range(3):                              # symmetry prior per axis
            # only for a group comparable in size to what it joins: a small accessory attaches locally and the
            # assembly's global mirror plane says nothing about where
            if (mhi[axis] - mlo[axis]) < PLACE.symmetry_min_span * (fhi[axis] - flo[axis]):
                continue
            cf, ef = _symmetry_plane(self._placed_sdf, pf, flo, fhi, axis, 0)
            cm, em = _symmetry_plane(mov.sdf_local, pm, mlo, mhi, axis, 0)
            size = min(fhi[axis] - flo[axis], mhi[axis] - mlo[axis])
            threshold = max(1.5 * mov._field.voxel, 0.02 * size)
            if ef <= threshold and em <= threshold:
                centre = cf - cm
                window = max(2.0, 3 * mov._field.voxel)
                lo[axis], hi[axis] = max(lo[axis], centre - window), min(hi[axis], centre + window)
                prior[["x", "y", "z"][axis]] = {"placed_plane": round(cf, 3), "moving_plane": round(cm, 3),
                                                 "residuals_mm": [round(ef, 3), round(em, 3)]}
        span = np.maximum(hi - lo, 1e-6)
        coarse_n = max(400, self.samples // 4)
        pm_c, pf_c = pm[:coarse_n], pf[:: max(1, len(pf) // coarse_n)]
        per_candidate = len(pm_c) + len(pf_c)
        lookups, cap = budget or (self.budget, self.max_candidates)
        n_cand = int(min(cap, lookups / per_candidate))
        step = max(float(np.cbrt(np.prod(span) / n_cand)), mov._field.voxel)
        axes = [np.arange(lo[i], hi[i] + 1e-9, step) if span[i] > step else np.array([(lo[i] + hi[i]) / 2])
                for i in range(3)]
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        self.log(f"placing {mov.name}: {len(grid)} candidates x {per_candidate} samples, step {step:.2f} mm, "
                 f"priors {list(prior) or 'none'}")
        timing = {"setup": round(time.time() - t0, 1)}
        tm = time.time()
        cost_c = self._objective(mov, pm_c, pf_c, slack=step / 2)
        vals = np.concatenate(pmap(cost_c, [grid[i:i + 256] for i in range(0, len(grid), 256)]))
        timing["coarse_grid"] = round(time.time() - tm, 1)
        tm = time.time()
        order = np.argsort(vals)
        seeds = [np.zeros(3)] if self.trust_saved_frame and np.all((lo <= 0) & (hi >= 0)) else []
        basins, basin_vals = [], []
        for i in order:                                   # distinct coarse basins, 1.5 steps apart
            if all(np.linalg.norm(grid[i] - b) > 1.5 * step for b in basins):
                basins.append(grid[i])
                basin_vals.append(float(vals[i]))
            if len(basins) == PLACE.basins:
                break
        # tiered breadth before depth: narrow seats (a peg in its socket) rank low on the coarse grid but win once
        # positioned within a fraction of a step; rankings use the full sample set (reduced samples were shown
        # to favour spurious wedges)
        def local_best(centres, half, n):
            offs = np.stack(np.meshgrid(*[np.linspace(-half, half, n)] * 3, indexing="ij"), -1).reshape(-1, 3)
            # each probe stands for positions up to half the probe spacing away: that much slack, no more
            cost_m = self._objective(mov, pm, pf, slack=half / (n - 1))

            def one(c):
                cand = c + offs
                v = cost_m(cand)
                k = int(np.argmin(v))
                return float(v[k]), cand[k]
            return pmap(one, list(centres))
        # tier 1 in coarse-rank order, in batches; stop once no remaining basin could reach the current top TIER2
        # even if it improved from coarse to full samples by 1.5x the largest improvement seen so far
        tier1, drop, evaluated = [], 0.0, 0
        for start in range(0, len(basins), PLACE.tier1_batch):
            batch = local_best(basins[start:start + PLACE.tier1_batch], step / 2, 3)
            evaluated += len(batch)
            drop = max([drop] + [v0 - v for (v, _), v0 in zip(batch, basin_vals[start:start + PLACE.tier1_batch])])
            tier1 = sorted(tier1 + batch, key=lambda r: r[0])[:PLACE.tier2]
            nxt = start + PLACE.tier1_batch
            if nxt >= len(basins) or (len(tier1) == PLACE.tier2 and basin_vals[nxt] - 1.5 * max(drop, 0.0) > tier1[-1][0]):
                break
        tier2 = sorted(local_best([x for _, x in tier1], step / 2, 5), key=lambda r: r[0])  # 125 finer probes each
        timing["basin_tiers"] = round(time.time() - tm, 1)
        tm = time.time()
        for _, x in tier2:
            if all(np.linalg.norm(x - sd) > step / 2 for sd in seeds):
                seeds.append(x)
            if len(seeds) == 12:
                break
        cost_f = self._objective(mov, pm, pf)
        refined = []
        for s in seeds:
            simplex = np.array([s, s + [step, 0, 0], s + [0, step, 0], s + [0, 0, step]])
            r = minimize(lambda t: float(cost_f(t)[0]), s, method="Nelder-Mead",
                         options={"initial_simplex": simplex, "xatol": 0.02, "fatol": 1e-5, "maxiter": 800})
            refined.append((float(r.fun), r.x))
        refined.sort(key=lambda r: r[0])
        timing["local_refine"] = round(time.time() - tm, 1)
        tm = time.time()
        exact_scores = None
        if self.exact_objective is not None:
            exact_scores = [(self.exact_objective(mov, x), f, x) for f, x in refined]
            exact_scores.sort(key=lambda r: r[0])
            refined = [(f, x) for _, f, x in exact_scores]      # exact order decides; field value kept for ties
        timing["exact_rescoring"] = round(time.time() - tm, 1)
        best = refined[0]
        f1 = lambda t: float(cost_f(np.asarray(t, float))[0])  # noqa: E731
        # ties are broken by evidence, never arbitrarily: the saved frame first, then symmetry alignment
        tie_break = None
        saved_stats = (self._stats(mov, np.zeros(3), pm)
                       if self.trust_saved_frame and np.all((lo <= 0) & (hi >= 0)) else None)
        best_contact = self._stats(mov, best[1], pm)["contact_fraction"]
        saved_valid = bool(saved_stats and saved_stats["penetrating_fraction"] <= 0.002
                           and saved_stats["contact_fraction"] >= PLACE.min_seat_contact
                           and saved_stats["contact_fraction"] >= PLACE.saved_contact_ratio * best_contact)
        f_saved = f1(np.zeros(3)) if saved_stats is not None else None
        if saved_valid:
            best, tie_break = (f_saved, np.zeros(3)), "saved_frame"
        elif prior:
            snapped = best[1].copy()
            for axis_name, pr in prior.items():
                a = "xyz".index(axis_name)
                snapped[a] = pr["placed_plane"] - pr["moving_plane"]
            if f1(snapped) <= best[0] + PLACE.tie:
                best, tie_break = (f1(snapped), snapped), "symmetry"

        def separate(a, b) -> bool:
            """True when a barrier separates the two solutions (not one flat, sliding basin)."""
            line = [a + (b - a) * k for k in np.linspace(0, 1, 9)[1:-1]]
            return max(f1(x) for x in line) > max(f1(a), f1(b)) + PLACE.tie
        alt = next((r for r in refined[1:] if np.linalg.norm(r[1] - best[1]) > 2 * step
                    and separate(best[1], r[1])), None)
        sliding = any(np.linalg.norm(r[1] - best[1]) > 2 * step and r[0] <= best[0] + PLACE.tie
                      and not separate(best[1], r[1]) for r in refined[1:])
        stats = self._stats(mov, best[1], pm)                 # mov is not placed yet: never compared with itself
        result = {"consistent_with_saved_frame": bool(np.linalg.norm(best[1]) <= max(1.0, 2 * mov._field.voxel)),
                  "saved_frame": None if saved_stats is None else {**saved_stats, "valid": saved_valid,
                                                                   "objective": round(f_saved, 5)},"position": np.round(best[1], 4).tolist(), "objective": round(best[0], 5),
                  "alternative": None if alt is None else {"position": np.round(alt[1], 3).tolist(),
                                                           "objective": round(alt[0], 5)},
                  "margin": None if alt is None else round(alt[0] - best[0], 5),
                  # a decision made by the saved-frame evidence rule is not ambiguous; the geometric
                  # alternative is still reported so a person can see what else would fit
                  "ambiguous": tie_break != "saved_frame" and ((alt is not None and alt[0] - best[0] < PLACE.ambiguity_margin)
                                                              or (sliding and tie_break is None)),
                  "sliding_contact": sliding, "tie_break": tie_break,
                  "exact_rescored": None if exact_scores is None else
                  [{"position": np.round(x, 3).tolist(), "exact_objective": round(float(e), 5)} for e, _, x in exact_scores[:3]],
                  "priors": prior, "search": {"candidates": int(len(grid)), "step_mm": round(step, 3),
                                              "voxel_mm": round(mov._field.voxel, 3), "basins": len(basins),
                                              "basins_rescored": evaluated,
                                              "seconds_by_stage": timing},
                  **stats, "seconds": round(time.time() - t0, 1)}
        self.log(f"  -> {result['position']} contact {result['contact_fraction']} "
                 f"penetrating {result['penetrating_fraction']} margin {result['margin']} ({result['seconds']} s)")
        return result

    # -- bounded global search (branch and bound) ---------------------------------------------
    def _bnb(self, mov: Body, lo: np.ndarray, hi: np.ndarray, pm: np.ndarray, pf: np.ndarray,
             eps: float = 0.03, max_evals: int = 250000) -> tuple:
        """Best translation in the box [lo, hi] for the field objective, to within ``eps``.

        The fields are 1-Lipschitz, so within a cell of half-diagonal h every sample's signed distance lies in
        [s - h, s + h]; taking each term at its best gives a valid lower bound for the whole cell. Cells whose bound
        cannot beat the best value found by more than ``eps`` are pruned; the rest are split, best bound first.
        """
        import heapq
        tol = max(0.4, mov._field.voxel)
        deep = tol

        def both(ts, h):
            ts = np.atleast_2d(ts)
            k = len(ts)
            s1 = self._placed_sdf((pm[None] + ts[:, None]).reshape(-1, 3)).reshape(k, -1)
            s2 = mov.sdf_local((pf[None] - ts[:, None]).reshape(-1, 3)).reshape(k, -1)
            f, b = np.zeros(k), np.zeros(k)
            for sv in (s1, s2):
                pen = np.clip(-sv - deep, 0, None)
                f += 25 * pen.mean(1) + 2.5 * (pen > 0).mean(1) - 0.5 * (np.abs(sv) <= tol).mean(1)
                pl = np.clip(-(sv + h) - deep, 0, None)
                b += 25 * pl.mean(1) + 2.5 * (pl > 0).mean(1) - 0.5 * (np.abs(sv) - h <= tol).mean(1)
            return f, b
        span = np.maximum(hi - lo, 1e-6)
        size = max(float(np.cbrt(np.prod(span) / 4000)), mov._field.voxel)
        axes = [np.arange(lo[i] + size / 2, hi[i] + size / 2, size) for i in range(3)]
        cells = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        def evaluate(pts, h):
            """``both`` over many points, split across threads."""
            chunks = [(pts[i:i + 64], h[i:i + 64]) for i in range(0, len(pts), 64)]
            res = pmap(lambda ch: both(ch[0], ch[1][:, None]), chunks)
            return np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res])

        best, heap, evals = (np.inf, None), [], 0
        f, b = evaluate(cells, np.full(len(cells), size * np.sqrt(3) / 2))
        evals += len(cells)
        for ci, fi, bi in zip(cells, f, b):
            if fi < best[0]:
                best = (float(fi), ci)
            heapq.heappush(heap, (float(bi), size, tuple(ci)))
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
        while heap and evals < max_evals:
            # expand the most promising cells in a batch (all still able to beat the incumbent): same proof,
            # evaluated on all cores
            batch = []
            while heap and len(batch) < 32:
                bnd, sz, c = heapq.heappop(heap)
                if bnd >= best[0] - eps:
                    heap.clear()
                    break
                if sz > mov._field.voxel:
                    batch.append((sz, c))
            if not batch:
                break
            kids = np.vstack([np.array(c) + corners * sz / 4 for sz, c in batch])
            halves = np.repeat([sz / 2 for sz, _ in batch], 8)
            f, b = evaluate(kids, halves * np.sqrt(3) / 2)
            evals += len(kids)
            for ki, fi, bi, hf in zip(kids, f, b, halves):
                if fi < best[0]:
                    best = (float(fi), ki)
                if bi < best[0] - eps:
                    heapq.heappush(heap, (float(bi), float(hf), tuple(ki)))
        return best[1], best[0], {"evaluations": evals, "proved": not heap or heap[0][0] >= best[0] - eps}

    def place_in_recesses(self, mov: Body, recesses: list) -> Optional[dict]:
        """Try to seat ``mov`` in clear recesses of what is already placed (evidence order: a part that fills a
        clear recess without collisions outranks a contact-only placement). Returns the result or None."""
        if not recesses:
            return None
        t0 = time.time()
        mov.fields(self.voxel)
        pm = mov.samples(1500, seed=1)
        placed = [b for b in self.bodies if b.placed]
        pf = np.vstack([b.samples(max(200, 1500 // len(placed)), seed=2) + b.position for b in placed])
        mlo, mhi = mov.local_bounds
        cost = self._objective(mov, mov.samples(self.samples, seed=1),
                               np.vstack([b.samples(max(200, self.samples // len(placed)), seed=2) + b.position
                                          for b in placed]))
        trials = []
        for rec in recesses[:PLACE.recess_trials]:
            rlo, rhi = rec.bounds
            lo, hi = rlo - mhi - 1.0, rhi - mlo + 1.0
            t, val, info = self._bnb(mov, lo, hi, pm, pf)
            r = minimize(lambda x: float(cost(x)[0]), t, method="Nelder-Mead",
                         options={"xatol": 0.02, "fatol": 1e-5, "maxiter": 400})
            t = r.x
            filled_by_rec = []
            for other in recesses:
                inside = mov.sdf_local(other.points - t) < 0
                if inside.any():
                    filled_by_rec.append((int(inside.sum()), len(other.points), other))
            fill = (sum(a for a, _, _ in filled_by_rec) / sum(b for _, b, _ in filled_by_rec)) if filled_by_rec else 0.0
            # the recess it actually fills: the best-filled one (in a stepped socket, the narrow hole a peg fills
            # rather than the wide pocket around it), smaller first on ties
            main = (max(filled_by_rec, key=lambda x: (round(x[0] / x[1], 2), -x[1]))[2] if filled_by_rec else rec)
            exact = self.exact_objective(mov, t) if self.exact_objective is not None else float(r.fun)
            trials.append({"recess_index": next(k for k, rr in enumerate(recesses) if rr is main),
                           "recess_centroid": np.round(main.centroid, 3).tolist(), "recess_volume_mm3": round(main.volume, 2),
                           "insertion_axis": None if main.axis is None else np.round(main.axis, 4).tolist(),
                           "position": np.round(t, 4).tolist(), "objective": round(float(r.fun), 5),
                           "exact_objective": round(float(exact), 5), "recesses_touched": len(filled_by_rec),
                           "fill_fraction": round(float(fill), 3), "search": info})
        good = [tr for tr in trials if tr["fill_fraction"] >= PLACE.min_recess_fill]
        if not good:
            self.log(f"placing {mov.name}: {len(trials)} clear recesses tried, none filled (best fill "
                     f"{max((tr['fill_fraction'] for tr in trials), default=0)}); falling back to contact search")
            return None
        good.sort(key=lambda tr: tr["exact_objective"])
        best = good[0]
        t = np.array(best["position"], float)
        stats = self._stats(mov, t, mov.samples(self.samples, seed=1))
        result = {"position": best["position"], "objective": best["objective"], "decision":
                  "seated in a clear recess (fills it without collisions; outranks contact-only placements)",
                  "recess": best, "recess_trials": trials, "ambiguous": bool(len(good) > 1 and good[1]["exact_objective"]
                                                                            - best["exact_objective"] < PLACE.ambiguity_margin
                                                                            and np.linalg.norm(np.array(good[1]["position"]) - t) > 2.0),
                  "alternative": good[1] if len(good) > 1 else None, "margin": None, "tie_break": "recess",
                  **stats, "seconds": round(time.time() - t0, 1)}
        mov.position, mov.placed = t, True
        self.results[mov.name] = result
        self.recess_of[mov.name] = recesses[best["recess_index"]]     # the very recess the trial filled
        self.log(f"placing {mov.name}: seated in clear recess at {np.round(best['recess_centroid'], 1).tolist()} "
                 f"(fill {best['fill_fraction']}, {result['seconds']} s)")
        return result

    # -- bridging: a part that joins disconnected pieces of the placed assembly ----------------
    def _components(self) -> list[dict]:
        """Connected pieces of everything placed (pieces within BRIDGE_TOUCH of each other are joined), each
        with its world-space meshes and bounds."""
        from scipy.spatial import cKDTree
        pieces = []
        for b in self.bodies:
            if not b.placed:
                continue
            cache = b.__dict__.setdefault("_piece_samples", {})
            for label, m, cuts in bridge_pieces(b):
                key = (label, id(m), tuple(id(c) for c in cuts))
                if key not in cache:
                    pts0 = area_samples(m, PLACE.piece_samples, seed=3)
                    if cuts:
                        # faces its own cutters remove are not material: they cannot join it to anything; the
                        # cutters' walls inside it are
                        from .contact import inside_any, wall_samples
                        pts0 = pts0[~inside_any(pts0, cuts)]
                        pts0 = np.vstack([pts0, wall_samples(m, cuts, max(200, PLACE.piece_samples // 10), seed=4)])
                    cache[key] = (m, pts0, cuts)                 # m kept: its id stays unique while cached
                _, pts0, cuts = cache[key]
                if not len(pts0):
                    continue                                     # all of it cut away: no material to join
                pts = pts0 @ b.rotation.T + b.position
                pieces.append({"body": label, "owner": b, "mesh": m, "cavities": cuts, "pose": b.pose(), "pts": pts,
                               "lo": pts.min(0), "hi": pts.max(0), "tree": cKDTree(pts)})
        sets = DisjointSets(range(len(pieces)))
        find = sets.find
        for i, a in enumerate(pieces):
            for j in range(i + 1, len(pieces)):
                b = pieces[j]
                if find(i) == find(j) or np.any(a["lo"] > b["hi"] + BRIDGE.bridge_touch) or np.any(b["lo"] > a["hi"] + BRIDGE.bridge_touch):
                    continue
                if (np.isfinite(b["tree"].query(a["pts"], distance_upper_bound=BRIDGE.bridge_touch)[0]).any()
                        or _piece_touch(a, b)):
                    sets.union(i, j)
        comps: dict[int, list] = {}
        for i, p in enumerate(pieces):
            comps.setdefault(find(i), []).append(p)
        out = []
        for members in comps.values():
            pts = np.vstack([p["pts"] for p in members])
            out.append({"pieces": members, "lo": pts.min(0), "hi": pts.max(0), "tree": cKDTree(pts),
                        "bodies": sorted({p["body"] for p in members})})
        return out

    def place_bridging(self, mov: Body, candidates: Optional[int] = None,
                       seeds: Optional[int] = None) -> Optional[dict]:
        """Place a rod-like ``mov`` where it joins two pieces of the placed assembly that nothing else joins (a chain
        between a handle and its weapon, both left floating in the saved frame): meeting each end-on, within
        BRIDGE_REACH, without interpenetration. More pieces met first, then the smaller gap, then the contact
        objective. Returns None when ``mov`` is not rod-like, the placed assembly is one piece, or no two of its
        pieces can be joined that way. ``candidates`` and ``seeds`` (default BRIDGE's) size the search per pair:
        a rod's turns are screened with fewer."""
        # a bridge is a rod-like part (a chain, a pole, a rope) reaching end to end from one piece to the other:
        # each piece lies beyond one of its ends along its axis and nothing touches its middle. Anything else
        # that touches two pieces (an arm against a shoulder and a hand, a part lying along one piece and grazing
        # another) is a contact, decided by the contact search, not a bridge.
        n_seeds = seeds or BRIDGE.bridge_seeds
        pm = mov.samples(self.samples, seed=1)
        centred = pm - pm.mean(0)
        vt = np.linalg.svd(centred, full_matrices=False)[2]
        axis = vt[0]
        along = pm @ axis
        across = np.ptp(centred @ vt[1])
        length = float(np.ptp(along))
        if length < BRIDGE.bridge_elongation * across:
            return None
        zone = BRIDGE.bridge_end_zone * length
        lo_end, hi_end = float(along.min()), float(along.max())
        # one connected piece of it reaches from one end zone to the other: two shells parked at opposite ends
        # (nothing between them) are not a rod (its material: a piece its own cutters bisect is as many pieces;
        # pieces that touch, such as the two volumes of a two-colour shaft, are one)
        pieces, d = [(m, cut) for _, m, cut in bridge_pieces(mov)], mov.rotation.T @ axis

        def end_to_end(reach) -> bool:
            return any(a <= lo_end + zone and b >= hi_end - zone for a, b in reach)
        if not end_to_end([r for p in pieces for r in _material_reach([p], d)]) \
                and not (len(pieces) > 1 and end_to_end(_material_reach(pieces, d))):
            return None

        # the placed pieces, their pairwise gaps and their fields are the same for every orientation of ``mov``
        # tried in one ``place`` (each probe leaves the assembly as it found it): built once there (``_bridge``)
        shared = self._bridge or _bridge_state()
        if shared["comps"] is None:
            shared["comps"] = self._components()
        comps = shared["comps"]
        if len(comps) < 2:
            return None
        # its ends meet the pieces with their whole material boundary: a hollow end's socket walls included
        pm = mov.boundary_samples(self.samples, seed=1)
        along = pm @ axis
        t0 = time.time()
        mov.fields(self.voxel)
        mlo, mhi = mov.local_bounds
        reach = BRIDGE.bridge_reach
        diag = float(np.linalg.norm(mhi - mlo))
        pairs = []
        for i, a in enumerate(comps):
            for j in range(i + 1, len(comps)):
                b = comps[j]
                small, big = (a, b) if len(a["tree"].data) <= len(b["tree"].data) else (b, a)
                if (i, j) not in shared["gaps"]:
                    shared["gaps"][i, j] = float(big["tree"].query(small["tree"].data)[0].min())
                gap = shared["gaps"][i, j]
                # samples overstate the gap (a small patch may hold none of them): a pair the samples put out
                # of reach is only dropped once a proven lower bound on the true gap confirms it
                if gap <= diag + 2 * reach:
                    pairs.append((i, j))
                    continue
                limit = (i, j, diag + 2 * reach)
                if limit not in shared["gaps"]:
                    shared["gaps"][limit] = _gap_exceeds(small["pieces"], big["pieces"], diag + 2 * reach)
                if not shared["gaps"][limit]:
                    pairs.append((i, j))
        if not pairs:
            return None
        fields, building = shared["fields"], shared["lock"]

        def field(k):
            """A piece's material as a signed distance: its solids minus their own objects' cutters (a face a
            hole removes is not something a rod end can meet)."""
            if k in fields:
                return fields[k]
            # built once: the candidate batches below run in parallel and would otherwise each build the same
            # field at the same time (a large piece's build is the search's peak memory, times the thread count)
            with building:
                if k not in fields:
                    fields[k] = material_field(k)
            return fields[k]

        def material_field(k):
            # per owning body and cutter set: those pieces minus their own cutters (a cutter never removes
            # another object's material, not even an insert seated in it); the field is the union of those
            by_owner: dict = {}
            for p in comps[k]["pieces"]:
                key = (id(p["owner"]), tuple(id(c) for c in p["cavities"]))
                by_owner.setdefault(key, (p["owner"], p["cavities"], []))[2].append(p)
            parts, boxes = [], []
            for owner, own, ps in by_owner.values():
                solid = SDF(Mesh.concatenate([p["mesh"].copy().apply_transform(p["pose"]) for p in ps]),
                            voxel=self.voxel)
                boxes.append((solid.lo, solid.hi))
                cuts = [c.copy().apply_transform(owner.pose()) for c in own]
                if cuts:
                    cut = SDF(Mesh.concatenate(cuts), voxel=self.voxel)
                    parts.append(lambda q, s=solid, c=cut: np.maximum(s(q), -c(q)))
                else:
                    parts.append(solid)
            # the box of its solids' grids: further out on some axis than a distance, it reads more than that
            boxed[k] = (np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0))
            return parts[0] if len(parts) == 1 else \
                (lambda q, fs=tuple(parts): np.min(np.stack([f(q) for f in fs]), axis=0))
        boxed = shared.setdefault("boxes", {})
        pm_c = pm[: max(400, self.samples // 4)]
        placed = [b for b in self.bodies if b.placed]
        pf = np.vstack([b.samples(max(200, self.samples // len(placed)), seed=2) + b.position for b in placed])
        cost = self._objective(mov, pm, pf)
        deep = max(0.4, mov._field.voxel)

        def gaps(ts, pts, ks):
            """Per piece: the gap across which ``mov`` meets it - met by a patch of its surface, not one sample."""
            ts = np.atleast_2d(ts)
            k_near = min(max(3, len(pts) // 200), len(pts) - 1)
            out = []
            for k in ks:
                s = field(k)((pts[None] + ts[:, None]).reshape(-1, 3)).reshape(len(ts), -1)
                out.append(np.partition(s, k_near, axis=1)[:, k_near])
            return np.maximum(np.stack(out, 1), 0.0)

        def near_both(ts, pts, ks, limit):
            """Whether ``gaps(ts, pts, ks)`` are all ``limit`` or less (``limit`` > 0), reading less: a piece is
            read only where the one before it is met, and only at samples within ``limit`` of its field's box
            (the others read more than ``limit``, so the gap, an order statistic, is the same wherever it counts)."""
            ts = np.atleast_2d(ts)
            k_near = min(max(3, len(pts) // 200), len(pts) - 1)
            ok = np.ones(len(ts), bool)
            for k in ks:
                at = np.flatnonzero(ok)
                if not len(at):
                    break
                f = field(k)
                lo, hi = boxed[k]
                q = pts[None] + ts[at][:, None]
                near = np.all((q >= lo - limit) & (q <= hi + limit), axis=2)
                # a position with no more than k_near samples near the box reads more than limit at its k_near-th
                enough = near.sum(1) > k_near
                ok[at[~enough]] = False
                at, q, near = at[enough], q[enough], near[enough]
                if not len(at):
                    break
                s = np.full(near.shape, np.inf)
                s[near] = f(q[near])
                ok[at] = np.partition(s, k_near, axis=1)[:, k_near] <= limit
            return ok

        # each placed piece's material boundary (its own samples, cutter walls included, however small the piece)
        boundary = [(p["pts"][:: max(1, len(p["pts"]) // 500)], p["lo"], p["hi"]) for c in comps for p in c["pieces"]]

        def penetration(ts, pts, depth=deep):
            ts = np.atleast_2d(ts)
            s = self._placed_sdf((pts[None] + ts[:, None]).reshape(-1, 3), below=-depth).reshape(len(ts), -1)
            return (s < -depth).mean(1)

        def swallowed(t, depth=deep) -> float:
            """The other way: the largest share of any placed piece's boundary inside ``mov`` at ``t`` (a rod
            enclosing a small piece, or swallowing a third one along its middle, leaves its own samples clear).
            Only samples inside ``mov``'s box are looked up; a filter, applied after ``penetration``."""
            lo, hi = t + mlo - depth, t + mhi + depth
            out = 0.0
            for q, plo, phi in boundary:
                if np.any(lo > phi) or np.any(hi < plo):
                    continue
                inb = np.all((q >= lo) & (q <= hi), axis=1)
                if inb.any():
                    out = max(out, float((mov.sdf_local(q[inb] - t) < -depth).sum()) / len(q))
            return out

        def spans(t, i, j, gp) -> bool:
            ends = []
            for k in (i, j):
                near = field(k)(pm + t) <= gp[k] + BRIDGE.bridge_patch
                if not near.any():
                    return False
                a = along[near]
                beyond = comps[k]["tree"].data[comps[k]["tree"].query(pm[near] + t)[1]] @ axis - t @ axis
                if a.max() <= lo_end + zone and np.median(beyond) <= lo_end + BRIDGE.bridge_patch:
                    ends.append("lo")
                elif a.min() >= hi_end - zone and np.median(beyond) >= hi_end - BRIDGE.bridge_patch:
                    ends.append("hi")
                else:
                    return False
            if ends[0] == ends[1]:
                return False
            middle = (along > lo_end + zone) & (along < hi_end - zone)
            return bool(not middle.any() or self._placed_sdf(pm[middle] + t, below=BRIDGE.bridge_reach).min()
                         > BRIDGE.bridge_reach)

        def score(t, pts, ks):
            """Contact objective, with both meetings kept within reach and as large as they can be (a rod centred
            on the faces it meets, not hanging off their edges)."""
            g = gaps(t, pts, ks)[0]
            met = min(float((field(k)(pts + t) <= g[n] + BRIDGE.bridge_patch).mean()) for n, k in enumerate(ks))
            return float(cost(t)[0]) + 50 * float(np.clip(g.max() - reach, 0, None)) + 0.05 * float(g.max()) \
                - 2.0 * met + 25 * float(penetration(t, pts)[0])
        trials = []
        tally = self._bridge_tally = {"pairs": len(pairs), "grid": 0, "near": 0, "seeds": 0}
        for i, j in pairs:
            a, b = comps[i], comps[j]
            lo = np.maximum(a["lo"], b["lo"]) - mhi - reach
            hi = np.minimum(a["hi"], b["hi"]) - mlo + reach
            if np.any(lo > hi):
                continue
            span = np.maximum(hi - lo, 1e-6)
            step = max(float(np.cbrt(np.prod(span) / (candidates or BRIDGE.bridge_candidates))), mov._field.voxel)
            axes = [np.arange(lo[d], hi[d] + 1e-9, step) if span[d] > step else np.array([(lo[d] + hi[d]) / 2])
                    for d in range(3)]
            grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
            tally["grid"] += len(grid)
            chunks = [grid[s:s + 256] for s in range(0, len(grid), 256)]
            ok = np.concatenate(pmap(lambda c: near_both(c, pm_c, (i, j), reach + step), chunks))
            if not ok.any():
                continue
            cand = grid[ok]
            # grid positions are known to +-step/2: overlap within that is not yet a collision
            pen = np.concatenate(pmap(lambda c: penetration(c, pm_c, max(deep, step / 2)),
                                      [cand[s:s + 256] for s in range(0, len(cand), 256)]))
            cand = cand[pen <= 0.002]
            if len(cand):
                d2 = max(deep, step / 2)
                sw = np.concatenate(pmap(lambda c: np.array([swallowed(t, d2) for t in c]),
                                         [cand[s:s + 256] for s in range(0, len(cand), 256)]))
                cand = cand[sw <= 0.002]
            if not len(cand):
                continue
            tally["near"] += len(cand)
            vals = np.concatenate(pmap(lambda c: cost(c), [cand[s:s + 256] for s in range(0, len(cand), 256)]))
            seeds = []
            for k in np.argsort(vals):
                if all(np.linalg.norm(cand[k] - s) > 1.5 * step for s in seeds):
                    seeds.append(cand[k])
                if len(seeds) == n_seeds:
                    break
            tally["seeds"] += len(seeds)
            def refine(s, i=i, j=j, step=step):
                simplex = np.array([s, s + [step, 0, 0], s + [0, step, 0], s + [0, 0, step]])
                return minimize(lambda t: score(t, pm, (i, j)), s, method="Nelder-Mead",
                                options={"initial_simplex": simplex, "xatol": 0.02, "fatol": 1e-5, "maxiter": 800})
            # each seed refines on its own (on all cores); the trials keep the seeds' order
            for s, r in zip(seeds, pmap(refine, seeds)):
                # the refined position, else the seed it started from: a refinement that slides over a small
                # placed piece (which repels none of its samples) does not discard a seed that was valid
                for x in (r.x, s):
                    gp = gaps(x, pm, range(len(comps)))[0]
                    pen_f = float(penetration(x, pm)[0])
                    if max(gp[i], gp[j]) > reach or pen_f > 0.002 or swallowed(x) > 0.002 or not spans(x, i, j, gp):
                        continue
                    trials.append({"position": x, "pair": (i, j), "joined": int((gp <= reach).sum()),
                                   "gaps_mm": [round(float(gp[i]), 3), round(float(gp[j]), 3)],
                                   "objective": float(r.fun) if x is r.x else score(s, pm, (i, j))})
                    break
        if not trials:
            return None
        if self.exact_objective is not None:
            for tr in trials:
                tr["exact_objective"] = float(self.exact_objective(mov, tr["position"]))
        key = lambda tr: (-tr["joined"], max(tr["gaps_mm"]) + tr.get("exact_objective", tr["objective"]))  # noqa: E731
        trials.sort(key=key)
        best = trials[0]
        alt = next((tr for tr in trials[1:] if np.linalg.norm(tr["position"] - best["position"]) > 2.0), None)
        t = best["position"]
        stats = self._stats(mov, t, pm)
        joined = [comps[k]["bodies"] for k in best["pair"]]
        result = {"position": np.round(t, 4).tolist(), "objective": round(best["objective"], 5), "tie_break": "bridge",
                  "decision": "reaches end to end between two pieces of the assembly that nothing else joins "
                              "(meets both, touches nothing along its length; outranks contact-only placements)",
                  "bridge": {"joins": joined, "gaps_mm": best["gaps_mm"], "pieces_met": best["joined"],
                             "trials": [{"position": np.round(tr["position"], 3).tolist(), "gaps_mm": tr["gaps_mm"],
                                         "joins": [comps[k]["bodies"][:3] for k in tr["pair"]],
                                         "pieces_met": tr["joined"], "objective": round(tr["objective"], 5),
                                         "exact_objective": round(tr.get("exact_objective", np.nan), 5)}
                                        for tr in trials[:8]]},
                  "alternative": None if alt is None else {"position": np.round(alt["position"], 3).tolist(),
                                                           "gaps_mm": alt["gaps_mm"], "pieces_met": alt["joined"]},
                  "margin": None if alt is None else round(key(alt)[1] - key(best)[1], 5),
                  "ambiguous": bool(alt is not None and alt["joined"] == best["joined"]
                                    and key(alt)[1] - key(best)[1] < PLACE.ambiguity_margin),
                  **stats, "seconds": round(time.time() - t0, 1)}
        mov.position, mov.placed = np.asarray(t, float), True
        self.results[mov.name] = result
        brief = [c if len(c) <= 3 else c[:2] + [f"... {len(c)} pieces"] for c in joined]
        self.log(f"placing {mov.name}: bridges {brief} at {result['position']} (gaps {best['gaps_mm']} mm, "
                 f"{result['seconds']} s)")
        return result

    def _rod_like(self, mov: Body) -> bool:
        """The bridge rule's shape test (orientation-free), checked before any costlier bridge work."""
        pm = mov.samples(self.samples, seed=1)
        centred = pm - pm.mean(0)
        vt = np.linalg.svd(centred, full_matrices=False)[2]
        return float(np.ptp(centred @ vt[0])) >= BRIDGE.bridge_elongation * float(np.ptp(centred @ vt[1]))

    def _gap_orientations(self, mov: Body, pairs: int = 6) -> list:
        """Orientations that point the rod's long axis along the gap between two placed pieces (closest points,
        nearest pairs first), both ends first and four rolls each: a gap need not run along a coordinate axis."""
        if self._bridge is not None and self._bridge["comps"] is None:
            self._bridge["comps"] = self._components()
        comps = self._bridge["comps"] if self._bridge is not None else self._components()
        if len(comps) < 2:
            return []
        pts = area_samples(mov.solids, 2000, seed=4)
        a0 = np.linalg.svd(pts - pts.mean(0), full_matrices=False)[2][0]
        gaps = []
        for i in range(len(comps)):
            for j in range(i + 1, len(comps)):
                d, idx = comps[j]["tree"].query(comps[i]["tree"].data)
                k = int(np.argmin(d))
                v = comps[j]["tree"].data[idx[k]] - comps[i]["tree"].data[k]
                if np.linalg.norm(v) > 1e-6:
                    gaps.append((float(d[k]), v / np.linalg.norm(v)))
        out = []
        for _, v in sorted(gaps, key=lambda g: g[0])[:pairs]:
            for sgn in (1.0, -1.0):
                R0 = _turn(a0, sgn * v)
                out += [_spin(sgn * v, np.radians(r)) @ R0 for r in (0, 90, 180, 270)]
        return out

    @staticmethod
    def seated(r: dict) -> bool:
        return r["contact_fraction"] >= PLACE.min_seat_contact and r["penetrating_fraction"] <= 0.002

    def place(self, mov: Body, orientations: Optional[list] = None, bridge: bool = False) -> dict:
        """Place ``mov``. Evidence order for orientation: its stored orientation is searched first and kept when it
        seats the group; only otherwise are ``orientations`` screened (fast budget), the best re-searched at full
        budget, and a stored orientation that still seats comparably is preferred (SAVED_CONTACT_RATIO).
        ``bridge``: ``mov`` has no saved position, so a rod spanning two placed pieces is tried first (a group
        with a saved position keeps the saved-frame search)."""
        if bridge and self._rod_like(mov):
            # the placed pieces and their fields serve every orientation tried below (nothing else is placed
            # meanwhile): built once, not once per orientation
            self._bridge = _bridge_state()
            try:
                found = self._place_rod(mov, orientations)
            finally:
                self._bridge = None
            if found is not None:
                return found
        base_R = mov.rotation.copy()
        result = self._search(mov)
        if orientations and not self.seated(result):
            fast = EFFORT["fast"]
            trials = [(result, base_R)]
            for R in orientations:
                if np.allclose(R, base_R):
                    continue
                mov.rotation = R
                trials.append((self._search(mov, budget=fast), R))
            trials.sort(key=lambda x: x[0]["objective"])
            best_r, best_R = trials[0]
            if not np.allclose(best_R, base_R):
                mov.rotation = best_R
                best_r = self._search(mov)                    # full budget for the chosen orientation
            stored = trials[[np.allclose(R, base_R) for _, R in trials].index(True)][0]
            keep_stored = (self.seated(stored) and stored["contact_fraction"]
                           >= PLACE.saved_contact_ratio * best_r["contact_fraction"])
            if keep_stored:
                mov.rotation, best_r, best_R = base_R, stored, base_R
            else:
                mov.rotation = best_R
            others = [(r, R) for r, R in trials if not np.allclose(R, best_R)]
            runner = min(others, key=lambda x: x[0]["objective"]) if others else None
            result = {**best_r, "orientation": {
                "stored_orientation_kept": bool(np.allclose(best_R, base_R)),
                "rotation": np.round(best_R, 4).tolist(), "screened": len(trials),
                "runner_up": None if runner is None else {"rotation": np.round(runner[1], 4).tolist(),
                                                          "objective": runner[0]["objective"],
                                                          "contact_fraction": runner[0]["contact_fraction"]},
                "ambiguous": bool(runner is not None and runner[0]["objective"] - best_r["objective"] < PLACE.ambiguity_margin)}}
            result["ambiguous"] = result["ambiguous"] or result["orientation"]["ambiguous"]
        mov.position, mov.placed = np.array(result["position"], float), True
        self.results[mov.name] = result
        return result

    def _place_rod(self, mov: Body, orientations: Optional[list]) -> Optional[dict]:
        """A rod's bridge (``place`` with ``bridge``); None, its stored rotation kept, when no orientation bridges.
        Evidence order, as for every placement: the stored orientation is kept when it bridges. Only when it does
        not is a rod (often stored lying on the plate) tried in every geometrically distinct orientation - its long
        axis along each direction, both ends first, every roll - each screened on a coarser grid, the
        BRIDGE.bridge_screen_keep that bridge best there searched again in full, and the best bridge is taken."""
        result = self.place_bridging(mov)
        if result is not None:
            return result
        base = mov.rotation.copy()
        mov.fields(self.voxel)
        # its material: solid minus its own cutters (a notch at one end makes the ends differ)
        cloud = area_samples(mov.solids, 400, seed=9)
        if mov._cut is not None:
            walls = area_samples(mov.cutters, 200, seed=10)
            cloud = np.vstack([cloud[mov._cut(cloud) > 0], walls[mov._field(walls) < 0]])
            material = mov.material
        else:
            material = mov._field
        centre = mov.solids.bounds.mean(0)
        tol = max(0.5, 1.5 * mov._field.voxel)
        seen = [base]
        screened = []
        turns = self._gap_orientations(mov) + list(orientations or axis_rotations())
        for n, R in enumerate(turns, 1):
            # the same shape in space as an orientation already tried (the rod's own symmetry): its material
            # surface, turned by R about the centre, lies on the surface turned by that earlier orientation
            rotated = (cloud - centre) @ R.T
            if any(float(np.abs(material(rotated @ S + centre)).max()) < tol for S in seen):
                continue
            seen.append(R)
            # every distinct turn is screened on a coarser grid; only the best that bridge are searched in full
            found = self._rod_turn(mov, R, f"rod turn {n} of {len(turns)} (screen)",
                                   BRIDGE.bridge_screen_candidates, BRIDGE.bridge_screen_seeds)
            if found is not None:
                screened.append((found[0], n, R))
        found = []
        for _, n, R in sorted(screened, key=lambda f: f[0])[:BRIDGE.bridge_screen_keep]:
            r = self._rod_turn(mov, R, f"rod turn {n} of {len(turns)}")
            if r is not None:
                found.append(r)
        if found:
            _, R, pos, result = min(found, key=lambda f: f[0])
            mov.rotation, mov.position, mov.placed = R, pos, True
            result["orientation"] = {"rotation": np.round(R, 4).tolist(),
                                     "reason": f"turned so the rod spans the gap end to end (best of {len(found)} "
                                               "orientations that bridge; the stored one does not)"}
            self.results[mov.name] = result
            return result
        mov.rotation = base
        return None

    def _rod_turn(self, mov: Body, R: np.ndarray, label: str, candidates: Optional[int] = None,
                  seeds: Optional[int] = None) -> Optional[tuple]:
        """``place_bridging`` with ``mov`` turned by ``R``: (score, R, position, result) when it bridges, the
        assembly left as it was found (the rod is not placed until one turn is chosen)."""
        mov.rotation = R
        began, self._bridge_tally = time.time(), None
        r = self.place_bridging(mov, candidates, seeds)
        tally = self._bridge_tally             # a long search: each turn says what it searched (none: not a rod)
        if tally is not None:
            self.log(f"placing {mov.name}: {label}: {tally['pairs']} piece pairs, {tally['grid']} grid positions, "
                     f"{tally['near']} near both, {tally['seeds']} seeds{', bridges' if r is not None else ''} "
                     f"({time.time() - began:.1f} s)")
        if r is None:
            return None
        pos = np.array(mov.position, float)
        mov.placed = False
        self.results.pop(mov.name, None)
        best = r["bridge"]["trials"][0]
        exact = best.get("exact_objective")
        score = (-r["bridge"]["pieces_met"], max(r["bridge"]["gaps_mm"])
                 + (exact if exact is not None and np.isfinite(exact) else r["objective"]))
        return score, R, pos, r

    def run(self, anchor: Body, order: list[Body]) -> dict:
        anchor.fields(self.voxel)
        if self.voxel is None:
            self.voxel = anchor._field.voxel               # one resolution for the whole assembly
        anchor.placed = True
        self.results[anchor.name] = {"anchor": True, "position": [0.0, 0.0, 0.0]}
        for body in order:
            self.place(body)
        return self.results


SHIELD_CELLS = 512            # cells of the first grid over a cutter's and a piece's common box
SHIELD_BATCH = 4096           # cells evaluated together while subdividing
SHIELD_BUDGET = 100_000       # cells evaluated before an undecided overlap is taken as not reaching
REACH_CACHE = 4096            # verdicts kept: the same cutter and piece recur in every body that holds them
_REACH: dict = {}


def _content(m: Mesh) -> tuple:
    """``m``'s geometry fingerprint, kept on the mesh."""
    from ..mesh.model import content_key
    return content_key(m)


def _reaches(cutter: Mesh, piece: Mesh, own: list, testers: dict, finest: float = None) -> bool:
    """Whether ``cutter`` overlaps ``piece``'s material (minus its ``own`` cutters) by more than SHIELD_DEPTH: a
    point lies inside both and outside ``own`` (that far from ``own``'s surfaces), and either that far from both
    surfaces or twice that far inside the cutter (it engulfs a piece too thin to hold a point deep inside it).
    Volumes that only share a face (or overlap by a registration sliver) do not, nor does a cutter whose overlap
    the piece's own cutters already remove (the coaxial twin of a cut connector). ``testers``: inside tests by
    mesh id, built as needed.

    Decided over their common box by subdivision, not sampling: a distance changes by at most a cell's
    half-diagonal ``r`` across the cell, so a cell is dropped only when its centre's exact distances prove no
    point of it qualifies, and the rest are split (the most promising first) until ``r`` is below ``finest``.
    Every point that qualifies by more than ``finest`` is found, however small the overlap is next to the box
    (two long diagonal volumes crossing locally). Only an overlap within a cell of the threshold across a wide
    area (a registration sliver as deep as SHIELD_DEPTH) can outlast SHIELD_BUDGET cells; it does not reach.
    Verdicts are kept by geometry (REACH_CACHE): every body holding the same cutter and piece asks again."""
    finest = BRIDGE.shield_depth / 4 if finest is None else finest
    lo = np.maximum(cutter.bounds[0], piece.bounds[0])
    hi = np.minimum(cutter.bounds[1], piece.bounds[1])
    if np.any(lo >= hi):
        return False
    key = (_content(cutter), _content(piece), tuple(_content(m) for m in own), finest, BRIDGE.shield_depth)
    if key not in _REACH:
        if len(_REACH) >= REACH_CACHE:
            _REACH.pop(next(iter(_REACH)))
        _REACH[key] = _subdivided_reach(cutter, piece, own, testers, lo, hi, finest)
    return _REACH[key]


def _subdivided_reach(cutter: Mesh, piece: Mesh, own: list, testers: dict, lo, hi, finest: float) -> bool:
    """``_reaches`` over the common box ``lo``..``hi``, uncached."""
    import heapq
    ext = hi - lo
    shape = np.maximum(np.ceil(ext / max(float(np.cbrt(np.prod(ext) / SHIELD_CELLS)), float(ext.max()) / 64)), 1)
    near = [m for m in own if np.all(m.bounds[0] - BRIDGE.shield_depth <= hi) and np.all(m.bounds[1] + BRIDGE.shield_depth >= lo)]
    D = BRIDGE.shield_depth
    size = ext / shape
    heap = [(0.0, 0, lo + (np.indices(shape.astype(int)).reshape(3, -1).T + 0.5) * size, size)]
    spent, seq = 0, 1
    while heap and spent < SHIELD_BUDGET:
        _, _, q, size = heapq.heappop(heap)
        spent += len(q)
        r = float(np.linalg.norm(size)) / 2
        # exact up to where a distance still matters to the tests below; farther points are only bounded
        # (the piece's own cutters, small, before the piece, often large: a coaxial twin of the cutter clears
        # every cell before the piece is ever measured)
        sc = _signed_depth(cutter, q, 2 * D + r, r - D, testers)
        q, sc = q[sc + r > D], sc[sc + r > D]
        clear = np.full(len(q), np.inf)          # depth outside the piece's own cutters
        for m in near:
            if len(q):
                clear = np.minimum(clear, -_signed_depth(m, q, r - D, 2 * D + r, testers))
                keep = clear + r > D
                q, sc, clear = q[keep], sc[keep], clear[keep]
        sp = _signed_depth(piece, q, 2 * D + r, r, testers)
        keep = (sp + r > 0) & ((sp + r > D) | (sc + r > 2 * D))
        q, sc, sp, clear = q[keep], sc[keep], sp[keep], clear[keep]
        if np.any((clear > D) & (sp > 0) & (((sc > D) & (sp > D)) | (sc > 2 * D))):
            return True
        if not len(q) or r <= finest:
            continue
        order = np.argsort(-np.minimum(sc, sp))
        q, score = q[order], np.minimum(sc, sp)[order]
        split = size > size.max() / 2            # the longer sides halve; a side already short stays whole
        offs = np.stack(np.meshgrid(*[[-0.25, 0.25] if k else [0.0] for k in split], indexing="ij"), -1).reshape(-1, 3)
        child, half = (q[:, None] + offs[None] * size).reshape(-1, 3), np.where(split, size / 2, size)
        for s in range(0, len(child), SHIELD_BATCH):            # keyed by the best parent in the batch
            heapq.heappush(heap, (-float(score[s // len(offs)]), seq, child[s:s + SHIELD_BATCH], half))
            seq += 1
    return False


def _signed_depth(m: Mesh, q: np.ndarray, cap_in: float, cap_out: float, testers: dict) -> np.ndarray:
    """Exact distance of ``q`` to closed ``m``'s surface, positive inside it; past ``cap_in`` inside (``cap_out``
    outside) it is +-inf, unsearched: the surface index proves those points farther."""
    from ..mesh.distance import surface_index
    from ..mesh.inside import inside_tester
    if not len(q):
        return np.zeros(0)
    if id(m) not in testers:
        testers[id(m)] = inside_tester(m)
    inside = testers[id(m)].contains(q)
    cap = np.where(inside, cap_in, cap_out)
    d = np.full(len(q), np.inf)
    live = cap > 0
    d[live] = surface_index(m).nearest(q[live], cap=cap[live])[1]
    return np.where(inside, d, -d)


def _piece_touch(a: dict, b: dict) -> bool:
    """Contact the sample test can miss: a small piece's patch may hold none of a large piece's fixed number of
    samples. The smaller piece's samples are measured against the larger piece's true material boundary: its
    faces its owner's cutters leave, and those cutters' walls inside it; then, where those miss, points covering
    the smaller piece's material surface (``_covering_touch``: a thin feature of it is not left to chance)."""
    from .contact import touches_material
    small, large = (a, b) if float(a["mesh"].area) <= float(b["mesh"].area) else (b, a)
    P = large["pose"]
    local = (small["pts"] - P[:3, 3]) @ P[:3, :3]
    return (touches_material(local, large["mesh"], large.get("cavities") or [], BRIDGE.bridge_touch)
            or _covering_touch(small, large, BRIDGE.bridge_touch))


def _covering_touch(small: dict, large: dict, tol: float) -> bool:
    """Whether ``small``'s material surface (its faces its cavities leave, their walls inside it) comes within
    ``tol`` of ``large``'s material, on points covering it: every point of those surfaces within 1.2 x tol / 4
    of one (so a contact closer than that much less than ``tol`` is never missed). Only faces whose coarse
    cover (``surface_index``) is not proven farther than ``tol`` from ``large``'s surfaces are covered that
    finely."""
    from ..mesh.distance import surface_index
    from ..mesh.inside import inside_tester
    from .contact import inside_any, touches_material
    M = np.linalg.inv(large["pose"]) @ small["pose"]               # small's frame -> large's
    cavities = list(small.get("cavities") or [])
    targets = [surface_index(m) for m in [large["mesh"]] + list(large.get("cavities") or [])]
    for i, surf in enumerate([small["mesh"]] + cavities):
        idx = surface_index(surf)
        if idx.tree is None:
            continue
        q = idx.tree.data @ M[:3, :3].T + M[:3, 3]
        lb = np.min([t.lower_bound(q, reach=tol + idx.c + t.c + 1.0) for t in targets if t.tree is not None]
                    + [np.full(len(q), np.inf)], axis=0)
        faces = np.unique(idx.faces[lb <= tol + idx.c])            # a face's points lie within c of its own samples
        if not len(faces):
            continue
        pts = surface_points(Mesh(surf.triangles[faces].reshape(-1, 3), np.arange(3 * len(faces)).reshape(-1, 3)),
                             tol / 4)
        if i == 0:
            pts = pts[~inside_any(pts, cavities)] if cavities else pts
        else:                                                      # a wall bounds material inside the solid only
            pts = pts[inside_tester(small["mesh"]).contains(pts)]
            others = [c for k, c in enumerate(cavities) if k != i - 1]
            pts = pts[~inside_any(pts, others)] if others and len(pts) else pts
        if len(pts) and touches_material(pts @ M[:3, :3].T + M[:3, 3], large["mesh"], large.get("cavities") or [], tol):
            return True
    return False


def bridge_pieces(b) -> list:
    """(label, mesh, cutters) for each connected solid piece of a body: a volume holding two disconnected shells
    gives two pieces (a rod may join them). Labels are the body's piece names, ``.k`` appended when one splits;
    cutters are the piece's own object's cutters that reach it (``Body.piece_cutters``)."""
    from .contact import connected_pieces
    src = b.solid_pieces or [b.solids]
    key = tuple(id(m) for m in src) + tuple(id(c) for c in b.cutter_pieces or [])
    cached = b.__dict__.get("_bridge_pieces")
    if cached is None or cached[0] != key:
        out = []
        for k, m in enumerate(src):
            label = b.piece_names[k] if k < len(b.piece_names) else f"{b.name}#{k}"
            own = ([b.cutter_pieces[i] for i in b.piece_cutters[k]] if k < len(b.piece_cutters)
                   else list(b.cutter_pieces or []))
            split = connected_pieces(m)
            out += [(label, m, _overlapping(m, own))] if len(split) == 1 else \
                [(f"{label}.{i}", p, _overlapping(p, own)) for i, p in enumerate(split)]
        cached = (key, out, src, list(b.cutter_pieces or []))   # sources kept: the ids in the key stay unique
        b.__dict__["_bridge_pieces"] = cached
    return cached[1]


MATERIAL_CELLS = 150_000      # grid cells for the connectivity of a piece's material after its own cutters
MATERIAL_MAX_CELLS = 2_000_000    # the most a grid refined for thin cutters may take (memory)


def _material_reach(pieces: list, direction: np.ndarray) -> list:
    """(min, max) along ``direction`` of each connected part of the material of ``pieces`` ((mesh, cutters)
    each: a piece minus its own cutters only): one piece's whole extent when its cutters remove nothing, else per
    component (26-connected) of a grid of about MATERIAL_CELLS cells, each widened by one cell (the grid's
    resolution). The grid resolves the cutters (``_cell_sides``: a slit thinner than those cells still cuts),
    up to MATERIAL_MAX_CELLS. Several pieces share one grid, so pieces whose material touches are one part (the
    two volumes of a two-colour shaft); its cells' diagonals, which the labelling steps across, are then no longer
    than BRIDGE_TOUCH, the distance that joins placed pieces, or no reach is claimed."""
    if len(pieces) == 1 and not pieces[0][1]:
        v = pieces[0][0].vertices[np.unique(pieces[0][0].faces)] @ direction
        return [(float(v.min()), float(v.max()))]
    from scipy import ndimage
    from ..mesh.inside import inside_tester
    lo = np.min([m.bounds[0] for m, _ in pieces], axis=0)
    hi = np.max([m.bounds[1] for m, _ in pieces], axis=0)
    ext = np.maximum(hi - lo, 1e-6)
    coarse = float((np.prod(ext) / MATERIAL_CELLS) ** (1 / 3))
    if len(pieces) > 1:
        coarse = min(coarse, BRIDGE.bridge_touch / np.sqrt(3))   # labelling steps across a cell's diagonal
    side = _cell_sides(coarse, [c for _, cuts in pieces for c in cuts])
    while np.prod(np.ceil(ext / side)) > MATERIAL_MAX_CELLS:
        side = side * 1.1
    if len(pieces) > 1 and np.linalg.norm(side) > BRIDGE.bridge_touch * (1 + 1e-9):
        return []                   # too coarse to tell touching volumes from ones apart: no joint reach is claimed
    shape = np.maximum(np.ceil(ext / side).astype(int), 1)
    axes = [lo[i] + (np.arange(shape[i]) + 0.5) * ext[i] / shape[i] for i in range(3)]
    q = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    solid = np.zeros(len(q), bool)
    removed = False
    for m, cuts in pieces:
        mine = inside_tester(m).contains(q)
        before = int(mine.sum())
        for c in cuts:
            if mine.any():
                mine[mine] = ~inside_tester(c).contains(q[mine])
        removed |= int(mine.sum()) != before
        solid |= mine
    if len(pieces) == 1 and not removed:           # the cutters remove none of it at this resolution
        v = pieces[0][0].vertices[np.unique(pieces[0][0].faces)] @ direction
        return [(float(v.min()), float(v.max()))]
    labels, k = ndimage.label(solid.reshape(tuple(shape)), structure=np.ones((3, 3, 3)))
    if not k:
        return []
    t = (q @ direction).reshape(tuple(shape))
    pad = float(np.linalg.norm(ext / shape))
    index = np.arange(1, k + 1)
    return [(float(a) - pad, float(b) + pad)
            for a, b in zip(ndimage.minimum(t, labels, index), ndimage.maximum(t, labels, index))]


def _cell_sides(coarse: float, cutters: list) -> np.ndarray:
    """Grid cell sides (x, y, z), each at most ``coarse``, fine enough that every cutter, as thick as its
    thinnest extent (its principal frame's), holds a wall of cells no 26-connected labelling steps across: a
    slab of thickness w and normal n does once sum |n_i| side_i <= w; half that is asked, for margin. The side
    across which the slab is thin is shortened most; one an axis-aligned slab lies along keeps its coarse
    length."""
    side = np.full(3, coarse)
    for c in cutters:
        _, frame, spread = _shape_frame(c)
        n = frame[int(np.argmin(spread))]
        budget = float(np.ptp(c.vertices[np.unique(c.faces)] @ n)) / 2
        need = np.full(3, coarse)
        for rest, i in zip((3, 2, 1), np.argsort(np.abs(n))):      # the axes the slab barely tilts to first
            if abs(n[i]) > 1e-9:
                need[i] = min(coarse, budget / (abs(n[i]) * rest))
                budget -= abs(n[i]) * need[i]
        side = np.minimum(side, need)
    return side


def _gap_exceeds(small: list, big: list, limit: float) -> bool:
    """Provably more than ``limit`` between two sets of placed pieces: from points covering every small-piece
    surface and its cutters' surfaces (each surface point within ``c`` of one) to every big piece's solid surface
    and cutter walls (each side's material boundary lies on those), by the distance index's proven lower bound."""
    from ..mesh.distance import surface_index

    def world_box(p):
        P = p["pose"]
        v = p["mesh"].vertices[np.unique(p["mesh"].faces)] @ P[:3, :3].T + P[:3, 3]
        return v.min(0), v.max(0)
    for sp in small:
        slo, shi = world_box(sp)
        for bp in big:
            blo, bhi = world_box(bp)
            if np.linalg.norm(np.maximum(0.0, np.maximum(blo - shi, slo - bhi))) > limit:
                continue                                 # the bounding boxes alone are farther apart
            P, Q = sp["pose"], bp["pose"]
            # the small piece's material boundary lies on its solid surface and its cavities' surfaces: cover both
            for own in [sp["mesh"]] + list(sp.get("cavities") or []):
                idx = surface_index(own)
                if idx.tree is None:
                    continue
                world = idx.tree.data @ P[:3, :3].T + P[:3, 3]
                local = (world - Q[:3, 3]) @ Q[:3, :3]
                for surf in [bp["mesh"]] + list(bp.get("cavities") or []):
                    other = surface_index(surf)
                    lb = other.lower_bound(local, reach=limit + idx.c + other.c + 1.0)
                    if float(lb.min()) - idx.c <= limit:
                        return False
    return True


def _overlapping(mesh: Mesh, cutters: list) -> list:
    """The cutters whose bounds overlap ``mesh``'s (only those can cut into it)."""
    lo, hi = mesh.bounds
    return [c for c in cutters or [] if np.all(c.bounds[1] >= lo) and np.all(c.bounds[0] <= hi)]


def _turn(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation taking unit vector ``a`` onto unit vector ``b``."""
    v, c = np.cross(a, b), float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        if c > 0:
            return np.eye(3)
        p = np.eye(3)[int(np.argmin(np.abs(a)))]          # half turn about any axis perpendicular to a
        u = np.cross(a, p)
        u /= np.linalg.norm(u)
        return 2 * np.outer(u, u) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotation by ``angle`` about ``axis`` (normalised here; ``_spin`` takes an axis already of unit length)."""
    a = axis / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def _spin(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotation by ``angle`` about the unit vector ``axis``."""
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def axis_rotations() -> list[np.ndarray]:
    return _proper_axis_rotations()


def _proper_axis_rotations() -> list[np.ndarray]:
    """The 24 rotations that map coordinate axes onto coordinate axes (det +1)."""
    import itertools
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            m = np.zeros((3, 3))
            for r, (c, sg) in enumerate(zip(perm, signs)):
                m[r, c] = sg
            if np.linalg.det(m) > 0:
                out.append(m)
    return out


def _shape_frame(mesh: Mesh, n: int = 3000) -> tuple:
    """Surface centroid, principal axes (rows) and spreads; rotation-invariant description of a small part."""
    pts = area_samples(mesh, n, seed=7)
    c = pts.mean(0)
    _, s, vt = np.linalg.svd(pts - c, full_matrices=False)
    return c, vt, s / np.sqrt(len(pts))


def _unique_axis(spread: np.ndarray) -> int:
    """Index of the principal axis most distinct from the other two (the axis of a prism or a disc)."""
    gaps = [min(abs(spread[i] - spread[j]) for j in range(3) if j != i) for i in range(3)]
    return int(np.argmax(gaps))


def _spin_candidates(part_axes, part_spread, hole_axes, hole_spread, step_deg: float = 1.0) -> list:
    """Rotations putting the part's distinct axis along the hole's (both ways), spun about it in fine steps:
    a square or diamond cross-section only fits at the right spin."""
    from .grouped import _rotation_between
    up, uh = part_axes[_unique_axis(part_spread)], hole_axes[_unique_axis(hole_spread)]
    out = []
    for sgn in (1, -1):
        R0 = _rotation_between(up, sgn * uh)
        out += [axis_angle(uh, np.deg2rad(a)) @ R0 for a in np.arange(0, 360, step_deg)]
    return out


def _fit(protrusion: float) -> float:
    """Protrusion compared at 0.05 mm: equally good holes tie (the earlier wins), so hundredths of a millimetre
    of numeric noise never swap identical connectors between equivalent holes."""
    return round(protrusion / 0.05) * 0.05


def seat_connectors(holes: list[dict], parts: dict[str, Mesh], tol: float = 0.35) -> dict:
    """Seat loose parts in cutter holes of matching size and shape.

    ``holes``: dicts with ``centre``, ``extents``, ``mesh`` (the cutter in the assembly frame) and ``rotation``
    (the cutter's rotation). A hole may be compound (the two coaxial cutters of a dowel, one in each piece).
    Candidate orientations: the 24 axis-aligned rotations and the cutter's own rotation, then the part's
    distinct axis laid along the hole's and spun in 1 degree steps (tilted holes, baked cutter coordinates);
    the one with the least protrusion of the part outside the cutter wins (the later candidates must beat the
    earlier by 0.02 mm), and it must stay within ``tol``. Size is compared by axis-aligned extents or, for
    tilted holes, by rotation-invariant spreads. Returns name -> {"rotation", "centre", ...}: new vertex =
    R (v - centre) + hole centre.
    """
    free = list(holes)
    out = {}
    for name, mesh in sorted(parts.items(), key=lambda kv: -np.prod(kv[1].extents)):
        centre = (mesh.bounds[0] + mesh.bounds[1]) / 2
        e = np.sort(mesh.extents)
        pc, pax, psp = _shape_frame(mesh)
        best = None
        for i, h in enumerate(free):
            he = np.sort(h["extents"])
            aligned_fit = bool(np.all(e <= he + tol) and np.all(e >= 0.8 * he))
            if "_frame" not in h:
                h["_frame"] = _shape_frame(h["mesh"])
            hc, hax, hsp = h["_frame"]
            ratio = np.sort(psp) / np.maximum(np.sort(hsp), 1e-9)
            spread_fit = bool(np.all(ratio <= 1.05) and np.all(ratio >= 0.7))
            if not (aligned_fit or spread_fit):
                continue
            field = h.get("_sdf")
            if field is None:
                field = h["_sdf"] = SDF(h["mesh"], voxel=max(0.05, float(min(h["extents"])) / 60), pad=2.0)
            if aligned_fit:
                local = mesh.vertices - centre
                for R in _proper_axis_rotations() + ([h["rotation"]] if h.get("rotation") is not None else []):
                    protrusion = float(field(local @ R.T + h["centre"]).max())
                    if best is None or _fit(protrusion) < _fit(best[0]):
                        best = (protrusion, i, R, centre, h["centre"])
            if spread_fit:
                local = mesh.vertices - pc
                for R in _spin_candidates(pax, psp, hax, hsp):
                    protrusion = float(field(local @ R.T + hc).max())
                    if best is None or _fit(protrusion) < _fit(best[0]) - 0.02:
                        best = (protrusion, i, R, pc, hc)
        if best is not None and best[0] <= tol:
            protrusion, i, R, c_part, c_hole = best
            h = free.pop(i)
            used = h.get("ids") or set()
            free = [o for o in free if not (o.get("ids") or set()) & used]   # a compound hole takes its halves
            out[name] = {"rotation": R, "centre": c_part, "hole_centre": np.round(c_hole, 3).tolist(),
                         "max_protrusion_mm": round(max(0.0, protrusion), 3), "compound": bool(h.get("compound")),
                         "clearance_mm": np.round(np.sort(h["extents"]) - e, 3).tolist()}
    return out


def dedupe_holes(holes: list[dict], tol: float = 0.5) -> list[dict]:
    out = []
    for h in holes:
        if not any(np.linalg.norm(h["centre"] - o["centre"]) < tol for o in out):
            out.append(h)
    return out
