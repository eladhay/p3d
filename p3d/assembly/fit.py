"""Fit search: where one part's surface fits closest against another's, each kept turned as it is stored.

Every translation of one part against the other is scored at once on coarse voxel grids by a correlation through
the FFT: the moving part's surface on the other's shell (within a voxel of its surface) counts, either part's
surface or volume deep inside the other's counts against (``fit_overlap`` times). The best local peaks are checked
on the parts' own surfaces (their material fields and area-weighted boundary samples) and refined to
``fit_steps[-1]`` mm. The part with less surface is the one moved, so its contact is read densely; a pair's places
are offered as candidates both ways (``fit_candidates``), scored by their contact area (a small part touches as
large a share of itself anywhere; the true place of a part is where it meets its neighbours over the most surface)."""

from __future__ import annotations

import itertools
from typing import Optional

import numpy as np
from scipy import fft as sfft
from scipy import ndimage

from .params import group

FIT_VERSION = 3            # bump when the places a pair's search finds change (they are cached with it)
COARSER = 2 ** (1 / 3)     # each coarser voxel a pair over the cell budget tries: half the cells
FIT = group("fit")
CONTACT = group("contact")
EVID = group("evidence")


class Grids:
    """A part's coarse grids at ``voxel``, read from its material field (cutters are holes) a slab at a time:
    surface (within half a voxel of it), shell (within a voxel) and deep inside (deeper than two voxels), each a
    boolean array (a large part's grids are kept for every pair it is docked in)."""

    @staticmethod
    def frame(pts: np.ndarray, voxel: float) -> tuple:
        """(corner, shape) of the grid at ``voxel`` round points ``pts``, two voxels clear of them."""
        pad = 2 * voxel
        lo = pts.min(0) - pad
        return lo, tuple(int(n) for n in np.ceil((pts.max(0) + pad - lo) / voxel).astype(int) + 1)

    def __init__(self, field, pts: np.ndarray, voxel: float):
        self.lo, self.shape = self.frame(pts, voxel)
        nx, ny, nz = self.shape
        ys, zs = np.meshgrid(np.arange(ny), np.arange(nz), indexing="ij")
        plane = np.stack([np.zeros(ys.size), ys.ravel(), zs.ravel()], 1) * voxel + self.lo
        d = np.empty(self.shape, np.float32)
        for i in range(nx):                         # a slab at a time: a large part's grid is millions of points
            q = plane.copy()
            q[:, 0] += i * voxel
            d[i] = np.asarray(field(q), np.float32).reshape(ny, nz)
        self.surf = np.abs(d) <= voxel / 2
        self.shell = np.abs(d) <= voxel
        self.inside = d < -2 * voxel


class Side:
    """A part as the fit search reads it, turned by ``R`` (None: as stored): material field, boundary samples
    (points, area each stands for; any prefix is a fair subsample), volume samples (``inner_samples``, None for a
    part too thin), area, and its coarse grids at each voxel a pair has asked for (``grids``): those voxels are
    FIT_VOXEL times powers of COARSER, each with about half the cells of the last, so all of them together hold
    about twice the cells of the finest whichever partners the part meets."""

    def __init__(self, field, sample, inner, R: Optional[np.ndarray] = None):
        pts, self.w = sample
        if R is None:
            self.field, self.pts, self.inner = field, pts, inner
        else:
            self.field = lambda q, f=field, R=R: f(np.asarray(q) @ R)
            self.pts = pts @ R.T
            self.inner = None if inner is None else inner @ R.T
        self.area = float(self.w.sum())
        self._grids = {}

    def grids(self, voxel: float) -> Grids:
        if voxel not in self._grids:
            self._grids[voxel] = Grids(self.field, self.pts, voxel)
        return self._grids[voxel]


def _cells(pa: np.ndarray, pb: np.ndarray, v: float) -> float:
    """Cells of the correlation grid of two parts' points ``pa``, ``pb`` at voxel ``v``."""
    return float(np.prod([float(a + b - 1) for a, b in zip(Grids.frame(pa, v)[1], Grids.frame(pb, v)[1])]))


def _voxel(pa: np.ndarray, pb: np.ndarray, cap: float) -> float:
    v = FIT.fit_voxel
    span = max(float(np.ptp(pa, 0).max()), float(np.ptp(pb, 0).max()))
    while v < span and _cells(pa, pb, v) > cap:
        v *= COARSER
    return v


def pair_voxel(A: Side, B: Side, cap: Optional[float] = None) -> float:
    """FIT_VOXEL, or coarser by steps of COARSER for a pair whose correlation grid would exceed ``cap`` cells
    (None: FIT_MAX_CELLS; two parts spanning a 250 mm bed make 300 million at 0.75 mm, gigabytes for each FFT
    buffer). It stops once the voxel passes the larger part's span: the grids shrink no further (a budget under
    their padded minimum)."""
    return _voxel(A.pts, B.pts, FIT.fit_max_cells if cap is None else cap)


def search_cap(plan: list) -> Optional[float]:
    """The cell budget of each pair in a search over ``plan`` [(points of a, points of b)]: None (FIT_MAX_CELLS)
    while the pairs' correlation grids together hold at most FIT_TOTAL_CELLS cells, else a lower one under which
    they do (each pair grids coarser), so a project of many large parts cannot run the search for hours."""
    cap = float(FIT.fit_max_cells)
    for _ in range(64):
        total = sum(_cells(pa, pb, _voxel(pa, pb, cap)) for pa, pb in plan)
        if total <= FIT.fit_total_cells:
            break
        cap *= FIT.fit_total_cells / total
    return None if cap >= FIT.fit_max_cells else cap


def _correlate(pairs: list) -> np.ndarray:
    """The sum of each (a, b) pair's full cross-correlation, through one shared FFT size."""
    a0, b0 = pairs[0]
    full = [x + y - 1 for x, y in zip(a0.shape, b0.shape)]
    shape = [sfft.next_fast_len(n, real=True) for n in full]
    acc = None
    for a, b in pairs:
        prod = sfft.rfftn(a, shape, workers=FIT.fit_workers)
        prod *= sfft.rfftn(np.ascontiguousarray(b[::-1, ::-1, ::-1]), shape, workers=FIT.fit_workers)
        acc = prod if acc is None else acc + prod
    out = sfft.irfftn(acc, shape, workers=FIT.fit_workers)
    return np.ascontiguousarray(out[:full[0], :full[1], :full[2]])


def fine(A: Side, B: Side, t: np.ndarray, n: Optional[int] = None) -> float:
    """B moved by ``t`` against A on the parts' own surfaces, in mm2: B's surface within FIT_CONTACT_MM of A's,
    less FIT_OVERLAP times B's surface deeper than FIT_DEEP_MM inside A and FIT_OVERLAP times the share of B's
    volume inside A (an identical part laid on another shares its surface, not its depth) times B's area. The first
    ``n`` samples only (None: all), scaled to the whole, for a quick check."""
    pts, w = B.pts[:n], B.w[:n]
    if not w.sum():
        return 0.0
    d = A.field(pts + t)
    sc = (B.area / w.sum()) * float((w * ((np.abs(d) <= FIT.fit_contact_mm)
                                          - FIT.fit_overlap * (d < -FIT.fit_deep_mm))).sum())
    if B.inner is not None:
        shared = float((A.field(B.inner + t) < -FIT.fit_core_mm).mean())
        sc -= FIT.fit_overlap * shared * B.area
    return sc


def _around(A: Side, B: Side, t: np.ndarray, step: float, n: Optional[int] = None) -> tuple:
    """The best of the 27 places within one step of ``t``."""
    best = (t, fine(A, B, t, n))
    for o in itertools.product((-step, 0.0, step), repeat=3):
        if any(o):
            q = t + np.array(o)
            sc = fine(A, B, q, n)
            if sc > best[1]:
                best = (q, sc)
    return best


def _peaks(score: np.ndarray, half: int, n: int) -> np.ndarray:
    """Flat indices of up to ``n`` local maxima of ``score`` above 0, best first, each more than ``half`` cells from
    every better one kept. A flat maximum (a small flat face free to slide over a larger one) makes every cell of its
    plateau a maximum of its neighbourhood; neighbouring maxima lie in each other's neighbourhoods, so they score
    the same, and each connected plateau gives one peak, its cell nearest the plateau's centre."""
    half = max(1, half)
    peak = (score == ndimage.maximum_filter(score, size=2 * half + 1, mode="constant", cval=-np.inf)) & (score > 0)
    if not peak.any():
        return np.zeros(0, int)
    lab, count = ndimage.label(peak, structure=np.ones((3, 3, 3), bool))
    idx = np.flatnonzero(peak)
    cells = np.stack(np.unravel_index(idx, score.shape), 1)
    plateau = lab.ravel()[idx] - 1
    centre = np.array(ndimage.center_of_mass(peak, lab, np.arange(1, count + 1))).reshape(count, -1)
    order = np.lexsort((((cells - centre[plateau]) ** 2).sum(1), plateau))
    first = order[np.r_[True, plateau[order][1:] != plateau[order][:-1]]]
    idx, cells = idx[first], cells[first]
    best = np.argsort(-score.ravel()[idx], kind="stable")
    idx, cells = idx[best], cells[best]
    alive, kept = np.ones(len(idx), bool), []
    while len(kept) < n and alive.any():
        k = int(np.argmax(alive))
        kept.append(k)
        alive &= np.abs(cells - cells[k]).max(1) > half
    return idx[np.array(kept, int)]


def dock(A: Side, B: Side, cap: Optional[float] = None) -> list:
    """Places ``t`` of B (B's points + t) against A, best first, at least FIT_APART mm apart: the FFT screen's
    FIT_PEAKS best local peaks (FIT_APART apart) checked on FIT_QUICK samples, the FIT_KEEP best refined; ``cap``:
    the pair's cell budget (``pair_voxel``)."""
    v = pair_voxel(A, B, cap)
    ga, gb = A.grids(v), B.grids(v)
    as32 = lambda g: g.astype(np.float32)
    score = _correlate([(as32(ga.shell) - FIT.fit_overlap * as32(ga.inside), as32(gb.surf)),
                        (as32(ga.surf) + as32(ga.inside), -FIT.fit_overlap * as32(gb.inside))])
    idx = _peaks(score, int(np.ceil(FIT.fit_apart / v)), FIT.fit_peaks)
    if not len(idx):
        return []
    shift = ga.lo - (np.array(gb.shape) - 1) * v - gb.lo
    ts = [shift + np.array(np.unravel_index(f, score.shape)) * v for f in idx]
    quick = sorted((_around(A, B, t, v / 2, FIT.fit_quick) for t in ts), key=lambda x: -x[1])[:FIT.fit_keep]
    # a coarse voxel leaves the quick check's place up to v / 4 out: halved steps reach FIT_STEPS from there
    steps = [v / 2 ** k for k in range(2, 64) if v / 2 ** k > FIT.fit_steps[0]] + list(FIT.fit_steps)
    out = []
    for t, _ in quick:
        for step in steps:
            t, sc = _around(A, B, t, step)
        out.append((t, sc))
    keep = []
    for t, sc in sorted(out, key=lambda x: -x[1]):
        if sc > 0 and all(np.linalg.norm(t - k[0]) > FIT.fit_same_mm for k in keep):
            keep.append((t, sc))
    return keep


def pair_places(A: Side, B: Side, cap: Optional[float] = None) -> list:
    """Places of B against A (B's points + t), best first, the side with less surface docked."""
    if B.area <= A.area:
        return dock(A, B, cap)
    return [(-t, sc) for t, sc in dock(B, A, cap)]


def fit_candidates(free: list, model: list, fields: dict, samples: dict, dense, inner, cache, turns=None,
                   log=print) -> list:
    """Candidates placing each free part against each other part (``pair_places``), turned as stored, both ways
    round, kept when the smaller part lies with CONTACT_MIN_SHARE of its surface on the other and no more than
    MATE_MAX_PEN deeper than COLLIDE_DEPTH inside it, and scored by the contact area the search found (``fine``,
    a mm2): CONTACT_WEIGHT * a / (a + FIT_HALF_MM2), less 20 times that deep share, plus SEATED_WEIGHT for a part
    held in a seat (``in_seat``).
    ``dense(o)``: part o's boundary samples for the search (FIT_SAMPLES); ``inner(o)``: its volume samples;
    ``cache(a, b, R, cap, compute)`` keeps each pair's places (they depend on the two shapes, their turn, the params
    and the pairs' cell budget, ``search_cap``, None unless the search is over FIT_TOTAL_CELLS); ``turns``: {part: the turn every attachment onto it gives its child} for a part laid turned (a root laid
    flat): the other parts are read through that turn against it."""
    from .graph import Candidate, _Union, _weighted, in_seat
    turns = turns or {}
    eye = np.eye(3)
    sides = {}

    def side(o, R):
        key = (o, None if R is None else np.round(R, 6).tobytes())
        if key not in sides:
            sides[key] = Side(fields[o], dense(o), inner(o), R)
        return sides[key]

    def measure(child, parent, R, t):
        """(share, deep share, seat) of the child's surface posed by (R, t) against the parent."""
        pts, w = _weighted(samples[child])
        q = pts @ R.T + t
        d = fields[parent](q)
        share = float(w[np.abs(d) <= FIT.fit_contact_mm].sum() / w.sum())
        pen = float(w[d < -EVID.collide_depth].sum() / w.sum())
        seat = in_seat(q, w, _Union([fields[parent]]), d, own=lambda x: fields[child]((x - t) @ R))
        return share, pen, seat
    out = []
    pairs = [(a, b) for i, a in enumerate(model) for b in model[i + 1:] if a in free or b in free]
    last = {o: k for k, pair in enumerate(pairs, 1) for o in pair}
    # b read in a's frame: turned as every attachment onto a turns its child, and back by b's own such turn
    turn_of = {(a, b): turns.get(a, eye) @ turns.get(b, eye).T for a, b in pairs}
    cap = search_cap([(_weighted(samples[a])[0], _weighted(samples[b])[0] @ turn_of[a, b].T) for a, b in pairs])
    if cap is not None:
        log(f"graph: fit search over FIT_TOTAL_CELLS: each pair grids under {cap / 1e6:.1f}M cells, coarser")
    for k, (a, b) in enumerate(pairs, 1):
        Rb = turn_of[a, b]
        turned = None if np.allclose(Rb, eye) else Rb
        places = cache(a, b, turned, cap, lambda a=a, b=b, R=turned: [(np.asarray(t), float(s)) for t, s in
                                                                      pair_places(side(a, None), side(b, R), cap)])
        for t, sc in places:
            # b's points turned by Rb + t lie in a's frame: b on a by (Rb, t), a on b by the inverse; the smaller
            # part's share is the measure
            small_b = _weighted(samples[b])[1].sum() <= _weighted(samples[a])[1].sum()
            share, pen, seat = (measure(b, a, Rb, t) if small_b else measure(a, b, Rb.T, -Rb.T @ t))
            if share < CONTACT.contact_min_share or pen > EVID.mate_max_pen:
                continue
            score = (CONTACT.contact_weight * sc / (sc + FIT.fit_half_mm2) - 20 * pen
                     + CONTACT.seated_weight * bool(seat))
            if score <= 0:
                continue
            area = float(_weighted(samples[b if small_b else a])[1].sum())
            ev = {"kind": "contact", "fit": True, "contact_share": round(share, 3),
                  "contact_mm2": round(share * area, 1), "fit_mm2": round(sc, 1),
                  "penetrating": round(pen, 4), **({"seated": seat} if seat else {})}
            for child, parent, R, tt in ((b, a, Rb, t), (a, b, Rb.T, -Rb.T @ t)):
                if child in free:
                    out.append(Candidate(child, parent, R.copy(), np.asarray(tt, float).copy(), "contact",
                                         {**ev, "touches": [parent], "sites": ["rest", f"rest{child}"]}, score))
        for key in [key for key in sides if last[key[0]] == k]:    # a part's grids go with its last pair
            del sides[key]
        if k % 50 == 0:
            log(f"graph: fit search {k} of {len(pairs)} pairs, {len(out)} candidates")
    return out
