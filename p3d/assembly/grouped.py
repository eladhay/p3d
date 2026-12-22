"""Assembly from Studio's saved assembly view: decode rigid groups, place them, seat connectors, validate."""

from __future__ import annotations

import threading
import time
from typing import Optional

import numpy as np

from ..mesh.model import DisjointSets, Mesh
from .rigid import Body, RigidAssembler, dedupe_holes, seat_connectors
from .rigid import axis_angle as _about, axis_rotations
from .saved import decode_saved_groups, loose_groups
from .params import group

BRIDGE = group("bridges")
PLACE = group("placement")


def print_tolerances(settings: dict) -> dict:
    """Distances that matter for printed parts, from the project's own process settings.

    A gap up to one layer height (Z) / one line width (XY) closes when printed; overlap beyond one line width
    is a collision. Defaults are used, and labelled, only when the project does not say.
    """
    def num(key, default):
        v = settings.get(key)
        v = v[0] if isinstance(v, list) and v else v
        try:
            return float(str(v).rstrip("%")) if v not in (None, "") and not str(v).endswith("%") else default
        except ValueError:
            return default
    def width(key, nozzle):
        """A line width in mm, or as a percentage of the nozzle diameter; 0 means "auto" (nozzle based)."""
        v = settings.get(key)
        v = v[0] if isinstance(v, list) and v else v
        try:
            if v in (None, ""):
                return None
            if str(v).endswith("%"):
                return float(str(v).rstrip("%")) / 100 * nozzle if nozzle else None
            return float(v) or None
        except ValueError:
            return None
    layer = num("layer_height", None)
    nozzle = num("nozzle_diameter", None)
    line = width("outer_wall_line_width", nozzle) or width("line_width", nozzle) or (1.05 * nozzle if nozzle else None)
    return {"layer_height_mm": layer or 0.2, "line_width_mm": line or 0.42,
            "source": "project settings" if layer and line else "defaults (project settings incomplete)"}


class ExactField:
    """Voxel-free overlap and gap measurements against placed groups: the distance to the true surface (see
    ``SurfaceDistance``: search loops use its fast mode, whose error is bounded by the sample coverage radius;
    final verdicts use the proven-exact mode), inside-any-piece tests for the sign, cutters subtracted."""

    def __init__(self):
        self.cache = {}
        self._lock = threading.Lock()                 # its caches are built on first use, from worker threads too

    def _any_inside(self, pieces):
        from ..mesh.inside import inside_tester
        testers = [(p.bounds, inside_tester(p)) for p in pieces]

        def contains(q):
            hit = np.zeros(len(q), dtype=bool)
            for (lo, hi), t in testers:
                box = np.all((q >= lo) & (q <= hi), axis=1) & ~hit
                if box.any():
                    hit[box] = t.contains(q[box])
            return hit
        return contains

    def of(self, b: Body):
        from ..mesh.distance import UnionDistance
        if b.name not in self.cache:
            with self._lock:
                if b.name not in self.cache:
                    self.cache[b.name] = (UnionDistance(b.solid_pieces or [b.solids]),
                                          self._any_inside(b.solid_pieces or [b.solids]),
                                          self._any_inside(b.cutter_pieces) if b.cutter_pieces else None,
                                          UnionDistance(b.cutter_pieces or [b.cutters]) if b.cutters is not None
                                          else None)
        return self.cache[b.name]

    def signed(self, pts_world: np.ndarray, y: Body, band: float, exact: bool = False,
               exact_within: Optional[float] = None, inside_only: bool = False) -> np.ndarray:
        """Signed distance of points near ``y`` (others are returned as +band). With ``exact_within``, a point
        whose fast-field distance is more than one voxel beyond it keeps the fast value (within a voxel): its
        exact distance is past every threshold the caller judges by, and the exact search there spans all the
        surface within that distance (on a finely tessellated part, a large share of it). ``inside_only``: only
        points inside some of ``y``'s material can be negative, and only they get their distance; the others
        (never negative) are returned as +band too - for callers that measure overlap alone. Every value is
        computed point by point, so the points kept get exactly the values of a full call."""
        out = np.full(len(pts_world), band)
        near = y.sdf_local(pts_world - y.position) <= band
        if near.any():
            solid_dist, inside, cut, cut_dist = self.of(y)
            q = y.to_base(pts_world[near])
            # the sign: the solid's fast field is unambiguous more than two voxels from its surface; the exact
            # (ray parity) test is spent only on points closer than that
            fast = y._field(q)
            sure = np.abs(fast) > 2 * y._field.voxel
            ins = fast < 0
            if (~sure).any():
                ins[~sure] = inside(q[~sure])
            shield = self.shielded(y)
            shield_in = None
            if inside_only:
                # a point outside the solid is outside its material (cavities only remove material), and outside
                # every shielded piece too: none of its values can be negative
                shield_in = [p_in(q) for _, p_in, _, _ in shield]
                keep = ins.copy()
                for hit in shield_in:
                    keep |= hit
                idx = np.flatnonzero(near)
                near = np.zeros(len(pts_world), bool)
                near[idx[keep]] = True
                if not keep.any():
                    return out
                q, fast, sure, ins = q[keep], fast[keep], sure[keep], ins[keep]
                shield_in = [hit[keep] for hit in shield_in]
            s = np.full(len(q), np.nan)
            need_solid = np.ones(len(q), bool)
            if cut is not None:
                # material = solid minus cutters: the cavity walls are surface too (a dowel touching its hole's
                # wall is in contact, not deep inside the piece)
                near_cut = y._cut(q) <= band
                if near_cut.any():
                    qc = q[near_cut]
                    dc = cut_dist(qc, exact)
                    in_cav = cut(qc)
                    sc = np.where(in_cav, -dc, dc)
                    idx = np.flatnonzero(near_cut)
                    # inside the cavity and surely inside the solid: the cavity wall is the nearest material
                    # surface, the solid's own distance is not needed
                    skip = in_cav & sure[idx] & ins[idx]
                    s[idx[skip]] = dc[skip]
                    need_solid[idx[skip]] = False
                    rest = idx[~skip]
                    d_rest = solid_dist(q[rest], exact)
                    s[rest] = np.maximum(np.where(ins[rest], -d_rest, d_rest), -sc[~skip])
                    need_solid[rest] = False
            far = np.zeros(len(q), bool)
            if exact_within is not None:
                far = need_solid & sure & (np.abs(fast) > exact_within + y._field.voxel)
                s[far] = fast[far]
            todo = np.flatnonzero(need_solid & ~far)
            if len(todo):
                d = solid_dist(q[todo], exact)
                s[todo] = np.where(ins[todo], -d, d)
            # pieces another object's cutter reaches keep their material, minus their own cutters only
            for k, (p_dist, p_in, c_in, c_dist) in enumerate(shield):
                sp = p_dist(q, exact)
                sp = np.where(p_in(q) if shield_in is None else shield_in[k], -sp, sp)
                if c_dist is not None:
                    sc = c_dist(q, exact)
                    sp = np.maximum(sp, -np.where(c_in(q), -sc, sc))
                s = np.minimum(s, sp)
            out[near] = s
        return out

    def shielded(self, b: Body) -> list:
        from ..mesh.distance import UnionDistance
        key = ("shielded", b.name)
        if key in self.cache:
            return self.cache[key]
        with self._lock:
            if key in self.cache:
                return self.cache[key]
            out = []
            for own, ks in b._shielded().items():
                pieces = [b.solid_pieces[k] for k in ks]
                cuts = [b.cutter_pieces[i] for i in own]
                out.append((UnionDistance(pieces), self._any_inside(pieces),
                            self._any_inside(cuts) if cuts else None, UnionDistance(cuts) if cuts else None))
            self.cache[key] = out
        return self.cache[key]


def refine_fine(body: Body, others: list[Body], tol: dict, exact: ExactField, n: int = 2500,
                directions: list | None = None) -> dict:
    """Smallest move that clears interpenetration left by the coarse grid while keeping contact (closest gap
    within one layer height), on exact geometry. Shells of growing radius are probed in 26 directions (or +- the
    given ``directions``); the first radius at which some direction is clear wins (closest contact among those),
    then a local polish shortens the move while it stays clear. If nothing within reach clears, the move with the
    least overlap that still keeps contact is taken (or none). Minimal displacement keeps the coarse search's
    decision and makes the result independent of the voxel size and of probe order."""
    from .rigid import WORKERS, pmap
    layer = tol["layer_height_mm"]
    hair = 0.02                                   # penetration this small is below any print resolution
    band = max(2.0, 3 * body._field.voxel)
    pts = body.samples(n, seed=17)
    touching = [o for o in others if o.placed and o is not body]
    for o in touching:
        exact.of(o)                               # build caches before parallel use

    def measure(t):
        # overlap needs the points inside some material only; the closest gap needs every point only when none
        # is inside (one point at or below zero already makes it 0)
        overlap, nearest = 0.0, np.inf
        for o in touching:
            s = exact.signed(pts + body.position + t, o, band, inside_only=True)
            overlap += float(np.clip(-s - hair, 0, None).sum())
            nearest = min(nearest, float(s.min()))
        if nearest > 0:
            for o in touching:
                nearest = min(nearest, float(exact.signed(pts + body.position + t, o, band).min()))
        return overlap, max(0.0, nearest)

    start = measure(np.zeros(3))
    if start[0] == 0:
        return {"shift_mm": [0.0, 0.0, 0.0], "overlap_before": 0.0, "overlap_after": 0.0,
                "closest_gap_mm": round(start[1], 3)}
    if directions is None:
        g = np.stack(np.meshgrid(*[[-1, 0, 1]] * 3, indexing="ij"), -1).reshape(-1, 3).astype(float)
        dirs = g[np.abs(g).sum(1) > 0]
    else:
        dirs = np.array([np.asarray(u, float) * sgn for u in directions for sgn in (1, -1)])
    dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    r_max = max(1.0, 2 * float(body._field.voxel))
    best, fallback = None, (start, np.zeros(3))
    for r in np.arange(0.05, r_max + 1e-9, 0.05):
        clear = []
        for d, m in zip(dirs, pmap(lambda d: measure(d * r), list(dirs))):
            if m[1] <= layer and m[0] < fallback[0][0] * 0.98:        # less overlap, still in contact
                fallback = (m, d * r)
            if m[0] == 0 and m[1] <= layer:
                clear.append((m[1], d * r))
        if clear:
            best = min(clear, key=lambda x: x[0])[1]
            break
    if best is None:            # nothing clears within reach: least overlap that keeps contact (else stay)
        t, cur = fallback[1], fallback[0]
    else:
        t = best
        step = 0.02
        improved = True
        while improved:                           # polish: shorten the move while it stays clear and in contact
            improved = False
            shorter = [c for c in (t + d * step for d in dirs) if np.linalg.norm(c) < np.linalg.norm(t) - 1e-6]
            # the first shorter move (in direction order) that stays clear and in contact: measured a batch at a
            # time, one move per worker thread, so at most one batch is measured past it
            for i in range(0, len(shorter), WORKERS):
                batch = shorter[i:i + WORKERS]
                ok = [c for c, m in zip(batch, pmap(measure, batch)) if m[0] == 0 and m[1] <= layer]
                if ok:
                    t, improved = ok[0], True
                    break
        cur = measure(t)
    body.position = body.position + t
    return {"shift_mm": np.round(t, 3).tolist(), "overlap_before": round(start[0], 2), "overlap_after": round(cur[0], 2),
            "closest_gap_mm": round(cur[1], 3)}


def fine_contacts(bodies: list[Body], tol: dict, coarse_pairs: list[dict], exact: "ExactField" = None,
                  n: int = 8000) -> list[dict]:
    """Exact-distance check between touching groups at the final poses (no voxels).

    Per pair: closest gap, contact within one layer height, deepest overlap. Overlap beyond one line width is a
    collision if a small move of either group reduces it (placement error), or ``designed_interference`` if it
    is spread over all sides and no move helps (up to three line widths; beyond that it is a collision).
    """
    exact = exact or ExactField()
    by = {b.name: b for b in bodies}
    layer, line = tol["layer_height_mm"], tol["line_width_mm"]
    exact_within = 3 * line + layer            # exact up to the deepest threshold (collision beyond 3 line widths)

    def depths(x, y, shift):
        band = max(2.0, 3 * y._field.voxel)
        return exact.signed(x.samples(n, seed=13) + x.position + shift, y, band, exact=True,     # the verdict
                            exact_within=exact_within)

    def total(a, b, d, sa=None, sb=None):
        """Overlap depth summed both ways with ``a`` moved by ``d`` (``sa``, ``sb``: the two ways, when measured)."""
        sa = depths(a, b, d) if sa is None else sa
        sb = depths(b, a, -d) if sb is None else sb
        return float(np.clip(-sa, 0, None).sum() + np.clip(-sb, 0, None).sum())

    rows = []
    for pr in coarse_pairs:
        if not pr["touching"] and pr["max_depth_mm"] == 0:
            continue
        a, b = by[pr["a"]], by[pr["b"]]
        sa, sb = depths(a, b, np.zeros(3)), depths(b, a, np.zeros(3))
        both = np.concatenate([sa, sb])
        worst = float(max(0.0, -both.min()))
        closest = float(np.abs(both).min())
        contact = max(float((np.abs(sa) <= layer).mean()), float((np.abs(sb) <= layer).mean()))
        row = {"a": a.name, "b": b.name}
        reducible = None
        if worst > line:
            base = total(a, b, np.zeros(3), sa, sb)       # no move: the two ways already measured
            probes = [(total(a, b, d), d)
                      for d in (np.eye(3)[i] * sgn * worst for i in range(3) for sgn in (1, -1))]
            after, shift = min(probes, key=lambda x: x[0])
            reducible = bool(base > 0 and after < 0.5 * base)
            row["overlap_probe"] = {"total_depth": round(base, 2), "best_shift_mm": np.round(shift, 3).tolist(),
                                    "total_depth_after_shift": round(after, 2)}
        row["overlap_beyond_line_width_fraction"] = round(float((both < -line).mean()), 5)
        row.update({"closest_gap_mm": round(closest, 3), "contact_within_layer_fraction": round(contact, 4),
                    "max_overlap_mm": round(worst, 3),
                    "collision": bool(worst > line and (reducible or worst > 3 * line)),
                    "designed_interference": bool(worst > line and not reducible and worst <= 3 * line),
                    "touching": contact > 0})
        rows.append(row)
    return rows


def find_recesses(bodies: list[Body], mov: Body, asm) -> list:
    """Clear recesses on everything placed so far, sized for ``mov`` (its pieces' size sets the closing radius
    and the smallest recess worth trying)."""
    from .recess import clear_recesses, split_components
    pieces = []
    for b in bodies:
        if b.placed:
            cut_world = []
            for c in b.cutter_pieces or []:
                w = c.copy()
                w.vertices = w.vertices @ b.rotation.T + b.position
                cut_world.append(w)
            for piece in (b.solid_pieces or [b.solids]):
                world = piece.copy()
                world.vertices = world.vertices @ b.rotation.T + b.position
                for comp in split_components(world):
                    lo, hi = comp.bounds
                    mine = [c for c in cut_world if np.all(c.bounds[0] <= hi) and np.all(c.bounds[1] >= lo)]
                    pieces.append((comp, mine) if mine else comp)
    mov_pieces = mov.solid_pieces or [mov.solids]
    size = float(np.clip(0.5 * np.median([m.extents.max() for m in mov_pieces]), 1.5, 8.0))
    min_volume = 0.02 * min(abs(float(m.volume)) for m in mov_pieces)
    occupied = lambda q: asm._placed_sdf(q) < 0  # noqa: E731
    path = float(max(m.extents.max() for m in mov_pieces))
    # two scales: the part's size, and half of it. A closing as large as the part bridges a stepped socket
    # (a counterbore over a narrow hole) and the curve around it into one lopsided pocket; at half the size the
    # narrow hole a peg goes into is found on its own, with its true axis
    found = []
    for radius in dict.fromkeys(r for r in (size, size / 2) if r >= 1.5):
        voxel = float(np.clip(radius / 10, 0.2, 0.5))
        for rec in clear_recesses(pieces, occupied, radius, voxel, min_volume,
                                  margin=max(voxel, asm.voxel or voxel), path_length=path):
            if not any(np.linalg.norm(rec.centroid - o.centroid) < 2 * max(rec.voxel, o.voxel)
                       and abs(rec.volume - o.volume) <= 0.2 * max(rec.volume, o.volume) for o in found):
                found.append(rec)
    found.sort(key=lambda r: -r.volume)
    return found


def axis_tolerance(project, members: list[int], pose_linear: np.ndarray, axis: np.ndarray, tol: dict) -> tuple:
    """Print resolution along ``axis`` (assembly frame) for a part: the axis is mapped into the part's own print
    frame (its build transform on the plate); along print Z the resolution is one layer height, across it one
    line width."""
    v = next((v for v in project.volumes if v.is_model and v.object_id in members), None)
    if v is None:
        return tol["line_width_mm"], "line width (orientation unknown)"
    print_lin = (v.build_matrix @ v.component_matrix)[:3, :3]
    asm_lin = pose_linear @ v.component_matrix[:3, :3]
    d = print_lin @ np.linalg.solve(asm_lin, np.asarray(axis, float))
    d = d / max(np.linalg.norm(d), 1e-12)
    if abs(d[2]) >= np.cos(np.deg2rad(45)):
        return tol["layer_height_mm"], f"layer height (axis within 45 deg of the part's print Z; |cos| {abs(d[2]):.2f})"
    return tol["line_width_mm"], f"line width (axis across the part's print layers; |cos| {abs(d[2]):.2f})"


def seat_along_axis(body: Body, bodies: list[Body], recess, allowance: float, exact: ExactField,
                    n: int = 3000) -> dict:
    """Push a recess-seated part along the insertion axis to the deepest position whose exact overlap stays
    within ``allowance`` (the print resolution in that direction), then say what stopped it.

    Parts are not expected to sit flush: an eye's dome or a hat's brim is meant to stand out of its pocket, so
    protrusion beyond the opening is reported as a fact, never as a fault. What matters is whether the part is
    *seated*: it reaches the pocket floor, or a shoulder wider than the opening rests on the rim. Only a part
    stopped by the pocket's own walls before either happens (walls tighter than the part, or wrong orientation)
    stands proud and needs judgment."""
    from scipy.spatial import cKDTree
    axis = np.asarray(recess.axis, float)
    u = np.cross(axis, np.eye(3)[int(np.argmin(np.abs(axis)))])
    u /= np.linalg.norm(u)
    w = np.cross(axis, u)
    others = [o for o in bodies if o.placed and o is not body
              and np.all(o.bounds[0] - 2 <= recess.bounds[1]) and np.all(recess.bounds[0] <= o.bounds[1] + 2)]
    others = others or [o for o in bodies if o.placed and o is not body]
    from .rigid import pmap
    for o in others:
        exact.of(o)                                   # build caches before any parallel use
    base = body.samples(n, seed=19) @ body.rotation                   # body's base frame
    pivot_base = base.mean(0)
    band = max(2.0, 3 * body._field.voxel)

    def world(R, t):
        return base @ R.T + t

    def overlaps(R, t):
        p = world(R, t)
        return np.max([np.clip(-exact.signed(p, o, band, inside_only=True), 0, None) for o in others], axis=0)

    def excess(R, t):
        return float(np.clip(overlaps(R, t) - allowance, 0, None).sum())

    def wiggle(R, t, lateral_left, tilt_left):
        """Small lateral shifts and tilts (about the part's centroid) that bring the overlap back within the
        allowance, as when easing a snug part in by hand. Returns (R, t) or None."""
        cur = excess(R, t)
        moves = [("t", d) for d in (u, -u, w, -w)] + [("r", d) for d in (u, -u, w, -w)]
        step_t, step_r = 0.1, np.deg2rad(1.0)
        used_t, used_r = 0.0, 0.0
        while cur > 0 and step_t >= 0.02:
            cands = []
            for kind, d in moves:
                if kind == "t":
                    if used_t + step_t <= lateral_left:
                        cands.append((kind, R, t + d * step_t))
                elif used_r + step_r <= tilt_left:
                    Q = _about(d, step_r)
                    c = R @ pivot_base + t
                    cands.append((kind, Q @ R, Q @ (t - c) + c))
            # all probes evaluated at once (on all cores); the first improving one in the fixed order wins
            es = pmap(lambda cd: excess(cd[1], cd[2]), cands)
            hit = next((i for i, e in enumerate(es) if e < cur * 0.9), None)
            if hit is None:
                step_t, step_r = step_t / 2, step_r / 2
                continue
            kind, R, t = cands[hit]
            cur = es[hit]
            used_t += step_t if kind == "t" else 0.0
            used_r += step_r if kind == "r" else 0.0
        return (R, t, used_t, used_r) if cur == 0 else None

    R0, start = body.rotation.copy(), body.position.copy()

    def push(t0):
        """Begin with the part entirely outside the pocket, then push in: 0.25 mm steps, then 0.05 mm,
        wiggling free when blocked. Returns (R, t, deepest reached relative to the start, or None)."""
        lateral_budget = 2 * max(allowance, recess.voxel)               # easing in, not relocating
        tilt_budget = np.deg2rad(8.0)
        out = recess.top - float((world(R0, t0) @ axis).min()) + 0.5    # just clear of the opening
        R, t = R0, t0 + axis * out
        deepest = None
        for step in (0.25, 0.05):
            while True:
                t_next = t - axis * step
                if float((world(R, t_next) @ axis).max()) < recess.floor - band:
                    break                                                  # wholly past the floor: nothing stops it
                if excess(R, t_next) > 0:
                    freed = wiggle(R, t_next, lateral_budget, tilt_budget)
                    if freed is None:
                        break
                    R, t_next, dt, dr = freed
                    lateral_budget -= dt
                    tilt_budget -= dr
                t = t_next
                deepest = float((t - start) @ axis)
            if excess(R, t) > 0:
                return R, t, None
        return R, t, deepest

    def reached_floor_gap(R, t):
        body.rotation, body.position = R, t
        inside = body.sdf_local(recess.points - t) < 0
        body.rotation, body.position = R0, start
        return (float((recess.points[inside] @ axis).min()) - recess.voxel / 2 if inside.any() else recess.top) - recess.floor

    # two starts: as placed, and with the part's leading end centred over the pocket's deepest region (a peg
    # over its hole in a counterbored socket); the one that goes deeper wins
    p0 = world(R0, start)
    h = p0 @ axis
    lead = p0[h <= h.min() + max(2 * recess.voxel, 0.2 * recess.depth)].mean(0)
    shift = recess.floor_centre() - lead
    shift -= axis * (shift @ axis)
    starts = [start] + ([start + shift] if np.linalg.norm(shift) > recess.voxel else [])
    tries = [push(s0) for s0 in starts]
    ok = [tr for tr in tries if tr[2] is not None]
    R, t, deepest = min(ok, key=lambda tr: reached_floor_gap(tr[0], tr[1])) if ok else (R0, start, None)
    if deepest is not None:
        # settle: the push admits overlap up to the allowance, which at the floor means pressed into it; back
        # out along the axis to the shallowest depth whose overlap is as low as it gets (a snug side fit keeps
        # its constant interference, the floor contact becomes a touch)
        backs = np.arange(0.0, max(allowance, recess.voxel) + 0.051, 0.025)
        worst = [float(overlaps(R, t + axis * bk).max()) for bk in backs]
        floor_w = min(worst)
        bk = next(bk for bk, w in zip(backs, worst) if w <= floor_w + 0.02)
        t = t + axis * bk
        deepest = float((t - start) @ axis)
        body.rotation, body.position = R, t
    pts = world(body.rotation, np.zeros(3))
    wiggled = {"lateral_mm": round(float(np.linalg.norm(((body.position - start) - axis * ((body.position - start) @ axis)))), 3),
               "tilt_deg": round(float(np.rad2deg(np.arccos(np.clip((np.trace(body.rotation @ R0.T) - 1) / 2, -1, 1)))), 2)}

    def worst_overlap_at(dt):
        return overlaps(body.rotation, body.position + dt)

    moved = 0.0 if deepest is None else float(deepest)
    inside = body.sdf_local(recess.points - body.position) < 0
    walled = (recess.points @ axis) <= recess.top
    pocket_fill = float(inside[walled].mean()) if walled.any() else float(inside.mean())
    reached = float((recess.points[inside] @ axis).min()) - recess.voxel / 2 if inside.any() else recess.top
    insertion = recess.top - reached
    floor_gap = max(0.0, reached - recess.floor)
    world_pts = pts + body.position
    protrusion = float((world_pts @ axis).max() - recess.top)
    resolution = max(allowance, recess.voxel)
    stop = None
    if deepest is not None:
        # where would the next step in collide? on the floor, on the rim/outer surface (a shoulder), or on the walls
        blocked = worst_overlap_at(-axis * 0.05) > allowance
        if blocked.any():
            q = world_pts[blocked]
            # the part's outward surface normal at each blocking point (gradient of its own distance field)
            h = 0.5 * body._field.voxel
            grad = np.stack([body.sdf_local(q - body.position + h * e) - body.sdf_local(q - body.position - h * e)
                             for e in np.eye(3)], axis=1)
            grad /= np.maximum(np.linalg.norm(grad, axis=1, keepdims=True), 1e-12)
            # a shoulder is an underside facing down the pocket (normal against the insertion direction) that
            # meets the owner at or outside the opening; anything else (side walls, a tilted edge) is the walls
            facing_down = (grad @ axis) < -0.7
            at_opening = ((q @ axis) >= recess.top - resolution) | (cKDTree(recess.points).query(q)[0] > 1.5 * recess.voxel)
            shoulder = facing_down & at_opening
            stop = {"blocking_points": int(blocked.sum()), "shoulder_fraction": round(float(shoulder.mean()), 3)}
    if deepest is None:
        verdict, seated = "interference fit: cannot enter the pocket within print tolerance (press fit or sanding)", False
    elif floor_gap <= resolution:
        verdict, seated = "seated: bottoms out on the pocket floor", True
    elif stop is not None and stop["shoulder_fraction"] >= 0.5:
        verdict, seated = (f"seated on its shoulder at the opening ({floor_gap:.2f} mm short of the floor; the part is "
                           "wider than the opening there)"), True
    else:
        verdict, seated = (f"stands proud by {floor_gap:.2f} mm: the pocket walls stop it before the floor "
                           "(tighter than the part, or misaligned)"), False
    return {"moved_along_axis_mm": round(moved, 3), "pocket_depth_mm": round(recess.depth, 3),
            "insertion_depth_mm": round(insertion, 3), "floor_gap_mm": round(floor_gap, 3),
            "pocket_fill": round(pocket_fill, 3),
            "protrusion_mm": round(protrusion, 3), "allowance_mm": round(allowance, 3), "seated": seated,
            "eased_in": wiggled, "stop": stop, "verdict": verdict}


def part_axes(mesh: Mesh, max_planes: int = 3) -> list[np.ndarray]:
    """Candidate insertion axes of a part (its own frame): the normals of its large flat faces (an eye's flat
    back, the end face of a peg) and the principal axes of its surface, both signs. Near-duplicates (within ~4
    degrees) keep the flat-face normal: a principal axis of a domed or asymmetric part can be several degrees off
    its true axis, enough to jam a close-fitting cylinder."""
    from .rigid import area_samples
    pts = area_samples(mesh, 4000, seed=3)
    _, _, vt = np.linalg.svd(pts - pts.mean(0), full_matrices=False)
    axes = []
    n, a = mesh.face_normals, mesh.area_faces
    key = np.round(n * 20).astype(int)                        # ~3 degree bins
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    area = np.bincount(np.asarray(inv).ravel(), weights=a)
    for k in np.argsort(-area)[:max_planes]:
        if area[k] >= 0.08 * a.sum():
            d = (n * a[:, None])[np.asarray(inv).ravel() == k].sum(0)
            axes.append(d / np.linalg.norm(d))
    axes += [vt[i] for i in range(3)]            # flat faces first: they are exact, a principal axis is a fit
    out = []
    for ax in axes:
        for sgn in (1, -1):
            v = sgn * ax
            if all(np.dot(v, u) < 0.998 for u in out):
                out.append(v)
    return out


def _rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    if c < -0.999999:                                          # opposite: any perpendicular axis, 180 degrees
        p = np.eye(3)[int(np.argmin(np.abs(a)))]
        v = np.cross(a, p); v /= np.linalg.norm(v)
        return 2 * np.outer(v, v) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def orient_into_recess(asm, body: Body, recess, allowance: float, spins: int = 24, keep: int = 3) -> list[dict]:
    """Screen orientations that point one of the part's own axes down the recess's insertion axis, spun about it.
    For each: put the part's leading end over the pocket's deepest region, push it in from outside on the fast
    fields and record how deep it goes before overlapping more than ``allowance`` (+ one voxel). Trials run on all
    cores. Returns the best ``keep`` (deepest first, one per part axis)."""
    axis = np.asarray(recess.axis, float)
    base_pts = body.samples(1500, seed=23) @ body.rotation           # back to the body's base frame
    # the part's leading end is centred over the pocket's deepest region: a peg over its hole, an eye's back over
    # its socket floor (centroids, not bounding boxes: those drift off-axis once a part is tilted)
    lead_band = max(2 * recess.voxel, 0.2 * recess.depth)
    floor = recess.floor_centre(lead_band)
    floor = floor + axis * (recess.floor - float(floor @ axis))
    near = [b for b in asm.bodies if b.placed and b is not body]      # never the part's own current copy

    def others_sdf(q):
        return np.min(np.stack([b.sdf_local(q - b.position) for b in near]), axis=0)
    fixed = np.vstack([b.samples(3000, seed=29) + b.position for b in near])
    fixed = fixed[np.linalg.norm(fixed - recess.centroid, axis=1) <= 2 * body.solids.extents.max()]
    limit = allowance + asm.voxel
    reach = recess.depth + body.solids.extents.max()
    def base_sdf(q):
        return body.material(q)

    def trial(job):
        ai, a, k = job
        R = _about(axis, 2 * np.pi * k / spins) @ _rotation_between(a, -axis)   # the part's axis points in
        pts_r = base_pts @ R.T
        h = pts_r @ axis
        lead = pts_r[h <= h.min() + lead_band].mean(0)              # the part's leading end (a peg's tip)
        def over(d):
            t = floor + axis * d - lead
            return -min(float(others_sdf(pts_r + t).min()),
                        float(body._field((fixed - t) @ R).min()) if len(fixed) else 0.0)
        deepest = None
        for d in np.arange(reach, -1.0, -1.0):                       # d: leading end's height above the floor
            if over(d) > limit:
                break
            deepest = d
        if deepest is None:
            return None
        for d in np.arange(deepest - 0.25, deepest - 1.0 + 1e-9, -0.25):   # then 0.25 mm into the last interval
            if d < -1.0 or over(d) > limit:
                break
            deepest = d
        t = floor + axis * deepest - lead
        inside = base_sdf((recess.points - t) @ R) < 0
        ins = recess.top - float((recess.points[inside] @ axis).min()) if inside.any() else 0.0
        return {"rotation": R, "position": t, "insertion_mm": ins, "fill": float(inside.mean()), "part_axis": ai}

    from .rigid import pmap
    jobs = [(ai, a, k) for ai, a in enumerate(part_axes(body.solids)) for k in range(spins)]
    trials = [tr for tr in pmap(trial, jobs) if tr is not None]
    # depth compared at the pocket's resolution (a hundredth of a mm is not evidence), then fill; the shortlist
    # keeps the best spin of each distinct part axis so the exact check sees e.g. both "flat back first" and
    # "dome first", not three spins of one
    trials.sort(key=lambda r: (-int(r["insertion_mm"] / recess.voxel), -r["fill"]))
    best_per_axis = {}
    for tr in trials:
        best_per_axis.setdefault(tr["part_axis"], tr)
    return list(best_per_axis.values())[:keep]


def _register_cut_pieces(g, model: dict, cutters: dict, names: dict, cut_info: dict) -> Optional[dict]:
    """Apply cut-connector registration inside a saved group (see ``cut_connectors``)."""
    from .cut_connectors import pair_frames, register
    owners, cut, vols = {}, [], {}
    for o in g.members:
        owners[o] = Mesh.concatenate([m.copy().apply_transform(g.poses[o] @ c) for m, c in model[o]])
        vols[o] = abs(float(owners[o].volume))
        for (m, c), (nm, pid) in zip(cutters.get(o, []), names.get(o, [])):
            cut.append((nm, o, pid, m.copy().apply_transform(g.poses[o] @ c)))
    pairs = pair_frames(cut, owners, cut_info)
    if not pairs:
        return None
    T, rep = register(pairs, vols)
    for o, M in T.items():
        g.poses[o] = M @ g.poses[o]
    rep["pieces"] = {int(k): v for k, v in rep["pieces"].items()}
    return rep


def _compound_holes(holes: list[dict], touch: float = 0.3) -> list[dict]:
    """Cutters of different objects that touch form one cavity (a dowel's two holes across a cut)."""
    from ..mesh.distance import nearest_on_surface
    out = []
    for i in range(len(holes)):
        for j in range(i + 1, len(holes)):
            a, b = holes[i], holes[j]
            if a.get("object") == b.get("object"):
                continue
            lo = np.maximum(a["mesh"].bounds[0], b["mesh"].bounds[0])
            hi = np.minimum(a["mesh"].bounds[1], b["mesh"].bounds[1])
            if np.any(hi < lo - touch):
                continue
            if float(nearest_on_surface(a["mesh"].vertices, b["mesh"])[1].min()) > touch:
                continue
            m = Mesh.concatenate([a["mesh"], b["mesh"]])
            out.append({"centre": (m.bounds[0] + m.bounds[1]) / 2, "extents": m.extents, "mesh": m,
                        "rotation": None, "compound": True, "ids": a["ids"] | b["ids"]})
    return out


def _fine_stage(asm, bodies: list[Body], body_group: dict, project, tol: dict, exact: ExactField, log=print) -> None:
    """The fine stage of ``assemble_grouped``: records its outcome into ``asm.results`` (and moves the bodies)."""
    # fine stage in placement order; each group settles only against the groups placed before it (the ones its
    # placement was based on): a later group was placed against it and adapts in its own turn
    placement = [n for n in asm.results if any(b.name == n for b in bodies)]
    placement += [b.name for b in bodies if b.name not in placement]
    rank = {n: i for i, n in enumerate(placement)}
    for b in sorted(bodies, key=lambda x: rank[x.name]):   # only groups the coarse search positioned
        r = asm.results.get(b.name, {})
        if (r.get("anchor") or r.get("connector") or r.get("tie_break") == "saved_frame"
                or "objective" not in r):          # evidence-backed seats are not nudged by the overlap minimiser
            continue
        if r.get("tie_break") == "recess":
            rec = asm.recess_of.get(b.name)
            if rec is None or rec.axis is None:
                continue
            g = body_group[b.name]
            allowance, basis = axis_tolerance(project, g.members, (b.pose() @ g.poses[g.members[0]])[:3, :3],
                                              rec.axis, tol)
            r["seat"] = {**seat_along_axis(b, bodies, rec, allowance, exact), "allowance_basis": basis}
            # compare with orientations that point the part's own axes down the pocket: a part can seat in its
            # stored orientation yet sideways; the one that is seated and fills the pocket best wins (a peg fills
            # its hole), the stored one unless another fills clearly more
            stored = (b.rotation.copy(), b.position.copy(), r["seat"])
            best = stored

            def seat_rank(seat, margin=0.0):
                return (seat["seated"], seat["pocket_fill"] + margin)
            for cand in orient_into_recess(asm, b, rec, allowance):
                b.rotation, b.position = cand["rotation"], cand["position"]
                seat = seat_along_axis(b, bodies, rec, allowance, exact)
                if seat_rank(seat) > seat_rank(best[2], 0.05 if best is stored else 0.0):
                    best = (b.rotation.copy(), b.position.copy(), seat)
            b.rotation, b.position, seat = best
            r["seat"] = {**seat, "allowance_basis": basis, "orientation_changed": best is not stored}
            if best is not stored:
                r["orientation"] = {"rotation": np.round(b.rotation, 4).tolist(),
                                    "reason": "aligned with the recess insertion axis (stored orientation: "
                                              f"{stored[2]['verdict']}, pocket fill {stored[2]['pocket_fill']}; "
                                              f"aligned: pocket fill {seat['pocket_fill']})"}
            r["position"] = np.round(b.position, 4).tolist()
            log(f"seating {b.name} along its insertion axis: {r['seat']['verdict']} "
                f"(pocket {r['seat']['pocket_depth_mm']} mm, inserted {r['seat']['insertion_depth_mm']} mm)")
            continue
        before = b.position.copy()
        r["fine_refinement"] = refine_fine(b, [o for o in bodies if rank[o.name] < rank[b.name]], tol, exact)
        if r.get("tie_break") == "bridge":
            # the refinement keeps contact with any one placed group; a bridge must still meet both of its pieces
            gaps = _bridge_gaps(b, r["bridge"]["joins"], bodies)
            r["fine_refinement"]["bridge_gaps_mm"] = [round(g, 3) for g in gaps]
            if max(gaps) > BRIDGE.bridge_reach:
                b.position = before
                r["fine_refinement"]["reverted"] = (f"the move left a bridge end {max(gaps):.2f} mm from its piece "
                                                    f"(reach {BRIDGE.bridge_reach} mm): kept the bridge position")
        r["position"] = np.round(b.position, 4).tolist()
        log(f"fine refinement {b.name}: {r['fine_refinement']}")


def _joined(pieces: list) -> tuple:
    """(``Mesh.concatenate(pieces)``, the same pieces with their vertices read from it): one copy of a body's
    vertices, not one for the whole and another for its pieces."""
    whole = Mesh.concatenate(pieces)
    if len(pieces) < 2 or any(not len(p.faces) for p in pieces):
        return whole, pieces
    out, start = [], 0
    for p in pieces:
        out.append(Mesh(whole.vertices[start:start + len(p.vertices)], p.faces))
        start += len(p.vertices)
    return whole, out


def assemble_grouped(project, log=print, effort: str = "normal", loose: bool = False,
                     checkpoint=None) -> Optional[dict]:
    """Returns None when the project has no usable saved assembly (caller falls back to contact solving).

    ``loose``: when there is no usable saved arrangement, treat every object as its own rigid group with unknown
    position (and, only if its stored orientation cannot seat it, unknown orientation). ``checkpoint(stage,
    **known)``: called with the group decisions before validation, so a run killed there keeps them."""
    t0 = time.time()
    model: dict[int, list] = {}
    part_ids: dict[int, list] = {}
    cutters: dict[int, list] = {}
    cutter_names: dict[int, list] = {}
    for v in project.volumes:
        if v.is_model:
            model.setdefault(v.object_id, []).append((v.mesh, v.component_matrix))
            part_ids.setdefault(v.object_id, []).append(v.part_id)
        elif v.subtype == "negative_part":
            cutters.setdefault(v.object_id, []).append((v.mesh, v.component_matrix))
            cutter_names.setdefault(v.object_id, []).append((v.name, v.part_id))
    unresolved_cuts: list[str] = []
    groups, decode = decode_saved_groups(project, model, cutters)
    mode = "saved"
    if not decode.get("usable"):
        if not loose:
            return None
        groups, decode = loose_groups(project, model)
        if not decode["usable"]:
            return None
        mode = "loose"
        log(f"loose parts: {len(groups)} objects, positions unknown; scales {decode['scales']}")
    else:
        log(f"saved assembly: {len(groups)} rigid groups ({decode['keying']}); sizes {[g.size for g in groups]}")
        if decode.get("buried_members"):
            log(f"parked inside other parts (placed on their own evidence): {decode['buried_members']}")
        for g in groups:                                  # cut connector pairs fix the pieces' relative pose
            if g.size < 2:
                continue
            reg = _register_cut_pieces(g, model, cutters, cutter_names, getattr(project, "cut_info", {}) or {})
            if reg:
                decode.setdefault("cut_registration", []).append(reg)
                for o, p in reg["pieces"].items():
                    if p.get("unresolved"):
                        unresolved_cuts.append(f"object {o}: its cut connector pairs cannot all be met by one rigid "
                                               f"move (after fit {p['residual_after_fit_mm_deg']} mm/deg); saved "
                                               "pose kept - check this joint when assembling")
                moved = {o: p for o, p in reg["pieces"].items() if p.get("moved")}
                log(f"cut connectors: {reg['pairs']} pairs; moved {len(moved)} piece(s) "
                    + ", ".join(f"{o}: {p['rotation_deg']} deg / {p['translation_mm']} mm ({p['method']})"
                                for o, p in moved.items()))

    def posed(entries, pose):
        return Mesh.concatenate([m.copy().apply_transform(pose @ c) for m, c in entries])

    bodies: list[Body] = []
    body_group = {}

    def make_body(name, g, members):
        own = g.evidence.get("parts")               # a split object: only these of its parts form this group
        pieces = [m.copy().apply_transform(g.poses[o] @ c) for o in members
                  for k, (m, c) in enumerate(model[o]) if own is None or k in own]
        # one label per piece: an object made of several volumes names each (bridges record what they join)
        names = [f"object {o}" if len(model[o]) == 1 else f"object {o} part {k}"
                 for o in members for k, _ in enumerate(model[o]) if own is None or k in own]
        cut_pieces = [m.copy().apply_transform(g.poses[o] @ c) for o in members for m, c in cutters.get(o, [])]
        # each piece's own object's cutters (a negative volume cuts only its object, not an insert seated in it)
        first, own_cuts = 0, {}
        for o in members:
            own_cuts[o] = list(range(first, first + len(cutters.get(o, []))))
            first += len(cutters.get(o, []))
        piece_cuts = [own_cuts[o] for o in members for k, _ in enumerate(model[o]) if own is None or k in own]
        solids, pieces = _joined(pieces)
        cuts, cut_pieces = _joined(cut_pieces) if cut_pieces else (None, cut_pieces)
        return Body(name, solids, cuts, solid_pieces=pieces, cutter_pieces=cut_pieces, piece_names=names,
                    piece_cutters=piece_cuts)
    for i, g in enumerate(groups):
        b = make_body(f"group{i}", g, g.members)
        bodies.append(b)
        body_group[b.name] = g
    if mode == "loose":           # the largest object anchors; everything else is placed (or seated) against it
        anchor = max(bodies, key=lambda b: float(abs(b.solids.volume)))
        loose = [b for b in bodies if b is not anchor]
        rigid = [anchor]
    else:
        loose = [b for b in bodies if body_group[b.name].convention == "unanchored"]
        rigid = [b for b in bodies if b not in loose]
        anchor = max(rigid, key=lambda b: (body_group[b.name].size, float(abs(b.solids.volume))))
    order = sorted((b for b in rigid if b is not anchor),
                   key=lambda b: (-body_group[b.name].size, -float(abs(b.solids.volume))))
    asm = RigidAssembler(bodies, log=log, effort=effort, trust_saved_frame=(mode == "saved"))
    tol = print_tolerances(getattr(project, "settings", {}) or {})
    exact = ExactField()

    def exact_objective(mov: Body, t: np.ndarray, n: int = 1500) -> float:
        """Same shape as the field objective, on exact geometry: overlap beyond one line width (or voxel) is penalised,
        contact within one layer height rewarded, in both directions."""
        keep = mov.position.copy()
        mov.position = np.asarray(t, float)
        placed = [b for b in bodies if b.placed and b is not mov]
        pm = mov.samples(n, seed=5) + mov.position
        s1 = np.min(np.stack([exact.signed(pm, b, max(2.0, 3 * b._field.voxel)) for b in placed]), axis=0)
        pf = np.vstack([b.samples(max(200, n // len(placed)), seed=6) + b.position for b in placed])
        s2 = exact.signed(pf, mov, max(2.0, 3 * mov._field.voxel))
        mov.position = keep
        out = 0.0
        # candidates come from a voxel field: overlap within one voxel is theirs to lose in the fine stage (which
        # clears it by the smallest move), not a reason to prefer a worse seat
        allowance = max(tol["line_width_mm"], float(mov._field.voxel))
        for sv in (s1, s2):
            pen = np.clip(-sv - allowance, 0, None)
            out += 25 * pen.mean() + 2.5 * (pen > 0).mean() - 0.5 * (np.abs(sv) <= max(tol["layer_height_mm"], 0.2)).mean()
        return float(out)
    asm.exact_objective = exact_objective
    asm.run(anchor, order)

    holes = []
    for b in bodies:
        g = body_group[b.name]
        if not b.placed:
            continue
        for o in g.members:
            for m, c in cutters.get(o, []):
                full = b.pose() @ g.poses[o] @ c
                w = m.copy().apply_transform(full)
                A = full[:3, :3]
                U, _, Vt = np.linalg.svd(A)                    # the rotation part only (stretch stays in the mesh)
                R = U @ Vt
                if np.linalg.det(R) < 0:
                    R = U @ np.diag([1, 1, -1]) @ Vt
                holes.append({"centre": (w.bounds[0] + w.bounds[1]) / 2, "extents": w.extents, "mesh": w,
                              "rotation": R, "object": o})
    holes = dedupe_holes(holes)
    for k, h in enumerate(holes):
        h["ids"] = {k}                                   # physical cutters behind each entry
    holes += _compound_holes(holes)
    seated = seat_connectors(holes, {b.name: b.solids for b in loose})
    for b in loose:
        g = body_group[b.name]
        if b.name in seated:
            sc = seated[b.name]
            move = np.eye(4)
            move[:3, :3] = sc["rotation"]
            move[:3, 3] = -sc["rotation"] @ sc["centre"]
            for o in g.members:                               # rotation about its own centre, then into the hole
                g.poses[o] = move @ g.poses[o]
            b.solids = b.solids.copy().apply_transform(move)
            b.solid_pieces = [m.copy().apply_transform(move) for m in b.solid_pieces]
            if b.cutters is not None:                          # its own cavities move with it
                b.cutters = b.cutters.copy().apply_transform(move)
                b.cutter_pieces = [m.copy().apply_transform(move) for m in b.cutter_pieces]
                b._cut = None
            b._field = None
            b.__dict__.pop("_sample_cache", None)
            b.position, b.placed = np.array(sc["hole_centre"], float), True
            b.fields(asm.voxel)
            asm.results[b.name] = {"connector": True, "hole_centre": sc["hole_centre"],
                                   "max_protrusion_mm": sc["max_protrusion_mm"], "clearance_mm": sc["clearance_mm"],
                                   "rotated": not np.allclose(sc["rotation"], np.eye(3))}
        else:                                            # no matching hole: fit like any other group
            if mode == "loose" and asm.place_in_recesses(b, find_recesses(bodies, b, asm)) is not None:
                continue
            # only a group with no saved position may be a bridge (a saved group keeps its saved-frame search);
            # in a loose project no group has one
            asm.place(b, orientations=axis_rotations() if mode == "loose" else None,
                      bridge=mode == "loose" or body_group[b.name].convention == "unanchored")

    _fine_stage(asm, bodies, body_group, project, tol, exact, log)
    from .recess import clear_caches
    clear_caches()                                  # the recess search is over: its pieces and pockets are not kept
    method = "saved assembly groups + rigid placement" if mode == "saved" else "loose parts + rigid placement"

    def decisions():
        return [{"body": b.name, "members": body_group[b.name].members, "convention": body_group[b.name].convention,
                 **asm.results.get(b.name, {})} for b in bodies]
    if checkpoint:
        checkpoint("validation", placement={"method": method, "groups": decisions(),
                                            "seconds": round(time.time() - t0, 1)})
    log(f"validation: {len(bodies)} groups")
    validation = validate(bodies, asm.voxel)
    validation["print_tolerances"] = tol
    log(f"fine contacts: {len(validation['pairs'])} pairs")
    validation["fine"] = fine_contacts(bodies, tol, validation["pairs"], exact)
    # a saved frame joined from several imports (decode.shared_frame) is one body above, and so is a source-offset
    # scene (every part its own import), so the overlaps between its imports are audited here, import against
    # import at the body's final pose: the offsets put them there, so an overlap beyond a line width is reported for
    # a person to check, never accepted silently. Solids that coincide meet at every surface sample, so a pair that
    # passes on surfaces is also measured on volume (``_shared_volume``); and imports a later move (a cut-connector
    # registration) took off their partners no longer touch, which the rigid body would hide
    joined_frames = []
    for b in bodies:
        g = body_group[b.name]
        if g.evidence.get("shared_frame"):
            rest = set(g.members)
            for j in g.evidence["shared_frame"]:
                rest -= set(j["members"])
            partition = [sorted(rest)] + [j["members"] for j in g.evidence["shared_frame"]]
        elif g.convention == "source":
            partition = [[o] for o in g.members]
        else:
            continue
        imports = []
        for k, members in enumerate(partition):
            sub = make_body(f"{b.name} import {k}", g, members)
            sub.rotation, sub.position, sub.placed = b.rotation, b.position, True
            sub.fields(asm.voxel)
            imports.append(sub)
        audit = validate(imports, asm.voxel)
        fine = fine_contacts(imports, tol, audit["pairs"], exact)
        by = {x.name: x for x in imports}
        for e in fine:
            if e["max_overlap_mm"] <= tol["line_width_mm"]:
                x, y = by[e["a"]], by[e["b"]]
                e["shared_volume_fraction"] = round(max(_shared_volume(x, y, tol["line_width_mm"]),
                                                        _shared_volume(y, x, tol["line_width_mm"])), 4)
        joined_frames.append({"body": b.name, "imports": [sorted(set(x.piece_names)) for x in imports],
                              "import_parts": {x.name: sorted(set(x.piece_names)) for x in imports},
                              "pairs": audit["pairs"], "fine": fine, "components": audit["components"]})
    validation["joined_frames"] = joined_frames
    log("validation done")
    poses, volume_poses = {}, {}
    for b in bodies:
        g = body_group[b.name]
        for o in g.members:
            if g.evidence.get("parts") is None:
                poses[o] = b.pose() @ g.poses[o]
            else:                                       # per-part pose for objects split into separate pieces
                for k in g.evidence["parts"]:
                    volume_poses[(o, part_ids[o][k])] = b.pose() @ g.poses[o]
    ambiguous = [n for n, r in asm.results.items() if r.get("ambiguous")]
    seats = [f"{n}: {r['seat']['verdict']} (pocket {r['seat']['pocket_depth_mm']} mm, inserted "
             f"{r['seat']['insertion_depth_mm']} mm, allowance {r['seat']['allowance_mm']} mm)"
             for n, r in asm.results.items() if r.get("seat") and not r["seat"]["seated"]]
    interference = unresolved_cuts + seats + [f"{e['a']} / {e['b']}: overlap up to {e['max_overlap_mm']} mm on "
                    f"{100 * e['overlap_beyond_line_width_fraction']:.2f}% of the sampled surface; no small move of "
                    f"either group reduces it (modelled interference) - check this fit when assembling"
                    for e in validation["fine"] if e.get("designed_interference")]
    def parts(f, name):                                 # an import named by the parts it holds (a reader knows those)
        held = f.get("import_parts", {}).get(name) or []
        return f"{name} [{', '.join(map(str, held[:3]))}{', ...' if len(held) > 3 else ''}]" if held else name
    joined_overlaps = [f"{parts(f, e['a'])} / {parts(f, e['b'])} (imports joined into one frame): overlap up to "
                       f"{e['max_overlap_mm']} mm on {100 * e['overlap_beyond_line_width_fraction']:.2f}% of the sampled surface where their "
                       f"saved offsets put them - check this fit when assembling"
                       for f in joined_frames for e in f["fine"] if e["max_overlap_mm"] > tol["line_width_mm"]
                       and not _joined_spot(e, tol["line_width_mm"])]
    joined_overlaps += [f"{parts(f, e['a'])} / {parts(f, e['b'])} (imports joined into one frame): "
                        f"{100 * e['shared_volume_fraction']:.1f}% "
                        "of one's volume lies inside the other though their surfaces only meet "
                        "(coincident solids?) - check this fit when assembling"
                        for f in joined_frames for e in f["fine"] if e.get("shared_volume_fraction", 0) > PLACE.joined_shared]
    joined_overlaps += [f"{f['body']}: its {len(f['imports'])} imports joined into one frame do not touch at the "
                        f"final pose ({f['components']} separate pieces; a later move took one off its partners) - "
                        "check this frame when assembling" for f in joined_frames if f["components"] > 1]
    interference += joined_overlaps
    failures = [f"{e['a']} inside {e['b']}: {e['penetrating_fraction']:.3f} of samples, {e['max_depth_mm']} mm"
                for e in validation["pairs"] if e["failed"]]
    failures += [f"{e['a']} collides with {e['b']}: {e['max_overlap_mm']} mm overlap > line width "
                 f"{tol['line_width_mm']} mm" for e in validation["fine"] if e["collision"]]
    status = "failed" if failures else ("needs_judgment" if ambiguous or interference or not validation["connected"]
                                        else "solved")
    return {
        "method": method,
        "decode": decode,
        "groups": decisions(),
        "holes": [{"centre": np.round(h["centre"], 3).tolist(), "extents": np.round(h["extents"], 3).tolist()}
                  for h in holes],
        "validation": validation,
        "ambiguous_groups": ambiguous,
        "judgment_items": interference,
        "failures": failures,
        "unresolved_cuts": unresolved_cuts,          # also in judgment_items; evidence only placement checks
        "joined_overlaps": joined_overlaps,          # also in judgment_items; evidence only placement checks
        "status": status,
        "poses": poses,
        "volume_poses": volume_poses,
        "seconds": round(time.time() - t0, 1),
    }


def _joined_spot(e: dict, line: float) -> bool:
    """An overlap between imports joined into one frame that only a spot reaches: no deeper than three line widths
    (the designed-interference limit) and beyond a line width on under JOINED_SPOT of the sampled surface - a logo
    pressed a little into the chest it sits on, as the designer placed it. Such a pair is marked ``spot`` in the
    report and is no judgment item; a part misplaced into another overlaps over far more of its surface."""
    spot = e["max_overlap_mm"] <= 3 * line and e["overlap_beyond_line_width_fraction"] < PLACE.joined_spot
    if spot:
        e["spot"] = True
    return spot


def _shared_volume(a: Body, b: Body, depth: float, n: int = 20000) -> float:
    """Share of ``a``'s material deeper than ``depth`` that is deeper than ``depth`` inside ``b``'s material too
    (voxel fields, ``fields`` first): solids that coincide put no surface sample inside each other, but their
    volumes are one."""
    lo, hi = a.bounds
    pts = np.random.default_rng(31).uniform(lo, hi, (n, 3))
    pts = pts[a.sdf_local(pts - a.position) < -depth]
    return float((b.sdf_local(pts - b.position) < -depth).mean()) if len(pts) else 0.0


def _bridge_gaps(b: Body, joins: list, bodies: list[Body], n: int = 1500) -> list[float]:
    """Exact gap from a bridge to each piece of the assembly it joins (``joins``: the piece labels of each, as
    the bridge search recorded them), over a small patch of its surface (a few samples), not one point."""
    from .contact import material_distance
    from .rigid import bridge_pieces
    pieces = {}
    for x in bodies:
        for label, m, cuts in bridge_pieces(x):
            pieces[label] = (x, m, cuts)
    pts = b.boundary_samples(n, seed=17) + b.position
    k = min(max(3, len(pts) // 200), len(pts) - 1)
    out = []
    for names in joins:
        ds = []
        for nm in names:
            if nm in pieces:
                x, m, cuts = pieces[nm]
                P = x.pose()
                local = (pts - P[:3, 3]) @ P[:3, :3]
                # to its material boundary: faces its own object's cutters leave, and their walls inside it
                ds.append(material_distance(local, m, cuts))
        out.append(float(np.partition(np.min(np.stack(ds), axis=0), k)[k]) if ds else float("inf"))
    return out


def validate(bodies: list[Body], voxel: float, n: int = 6000) -> dict:
    """Pairwise contact and interpenetration between placed groups (cutters subtracted), plus connectivity."""
    deep = max(0.4, voxel)
    pairs, edges = [], []
    samples = {b.name: b.samples(n, seed=7) + b.position for b in bodies}
    for i, a in enumerate(bodies):
        for b in bodies[i + 1:]:
            lo = np.maximum(a.bounds[0], b.bounds[0]) - deep
            hi = np.minimum(a.bounds[1], b.bounds[1]) + deep
            if np.any(hi < lo):
                continue
            row = {"a": a.name, "b": b.name}
            for x, y, key in ((a, b, "ab"), (b, a, "ba")):
                s = y.sdf_local(samples[x.name] - y.position)
                row[key] = {"contact": float((np.abs(s) <= deep).mean()), "inside": float((s < -deep).mean()),
                            "depth": float(max(0.0, -s.min()))}
            frac = max(row["ab"]["inside"], row["ba"]["inside"])
            depth = max(row["ab"]["depth"], row["ba"]["depth"])
            touching = max(row["ab"]["contact"], row["ba"]["contact"]) > 0
            pairs.append({"a": a.name, "b": b.name, "touching": touching, "penetrating_fraction": round(frac, 4),
                          "max_depth_mm": round(depth, 3),
                          "failed": depth > PLACE.max_intergroup_depth_mm and frac > PLACE.max_intergroup_fraction})
            if touching:
                edges.append((a.name, b.name))
    names = [b.name for b in bodies]
    sets = DisjointSets(names)
    for a, b in edges:
        sets.union(a, b)
    components = len({sets.find(n) for n in names})
    return {"pairs": pairs, "components": components, "connected": components == 1,
            "contact_tolerance_mm": round(deep, 3)}
