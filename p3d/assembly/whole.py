"""Checks of an assembled result as a whole. Every acceptance test of the placement and the graph is local (each
joint's evidence, each pair's overlap, connectivity); a tree can pass them all and still be nonsense. Two cheap
checks of the whole separate the accepted models from a jumbled tree:

- does it stand: the result rests stably close to upright (a face of its convex hull within STAND_TILT_DEG of
  straight down with the centre of mass over it); a model meant to hang or sit on a pin fails it too, so it is a
  judgment item, never a failure;
- are its flat faces covered: a correct assembly covers its cut faces and seats; a wrong one leaves them bare. The
  share of flat-face area (faces of at least BARE_MIN_MM2, the face it stands on excluded) with no other part
  within BARE_REACH_MM above BARE_SHARE is a judgment item, on a model with at least BARE_MIN_FACES flat faces."""

from __future__ import annotations

from typing import Optional

import numpy as np
from .params import group

WHOLE = group("whole")


def _mass(m) -> tuple[float, np.ndarray]:
    """Volume and centroid of a closed mesh (signed tetrahedra from the origin)."""
    t = m.triangles
    v = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6.0
    V = float(v.sum())
    if abs(V) < 1e-9:
        return 0.0, m.vertices.mean(0)
    return abs(V), ((t.sum(1) / 4.0) * v[:, None]).sum(0) / V


CUT_FACE_MAX = 50000     # ... at most this many per negative volume inside the solid's box ...
CUT_FACE_DRAW = 2000000  # ... drawn from at most this many over its surface near the solid


def _cut_mass(solid, cutters: list, seed: int, inside_solid=None, inside_cuts=None) -> tuple[float, np.ndarray]:
    """Volume and centroid of the material ``cutters`` remove from ``solid`` (the solid inside their union).
    Each cutter is sampled over its own intersection with the solid's box, and a point counts only for the first
    cutter holding it, so overlapping cutters remove their shared part once and far-apart ones each get their own
    samples. ``inside_solid`` / ``inside_cuts``: their inside tests, when already built."""
    from ..mesh.inside import inside_tester
    tests = inside_cuts or [inside_tester(c) for c in cutters]
    solid_test = inside_solid
    vol, mom = 0.0, np.zeros(3)
    rng = np.random.default_rng(seed)
    for i, cut in enumerate(cutters):
        lo = np.maximum(solid.bounds[0], cut.bounds[0])
        hi = np.minimum(solid.bounds[1], cut.bounds[1])
        if np.any(hi <= lo):
            continue
        p = lo + rng.random((WHOLE.cut_samples, 3)) * (hi - lo)
        inside = tests[i].contains(p)
        for t in tests[:i]:                              # held by an earlier cutter: counted there
            inside[inside] = ~t.contains(p[inside])
        if inside.any():
            solid_test = solid_test or inside_tester(solid)
            inside[inside] = solid_test.contains(p[inside])
        if inside.any():
            v = float(np.prod(hi - lo) * inside.mean())
            vol += v
            mom += v * p[inside].mean(0)
    return (vol, mom / vol) if vol > 0 else (0.0, np.zeros(3))


def _cut_faces(solid, cutters: list, seed: int, inside_solid, inside_cuts) -> np.ndarray:
    """Points on the faces ``cutters`` cut into ``solid``: their surface inside the solid and outside the other
    cutters, sampled at CUT_FACE_DENSITY over the cutter's triangles that reach the solid's box (a cutter much
    larger than the solid still puts its points where the cut face is)."""
    from ..mesh.model import Mesh
    from .rigid import area_samples
    out = []
    lo, hi = solid.bounds
    for i, cut in enumerate(cutters):
        tri = cut.triangles
        near = np.all(tri.max(1) >= lo, axis=1) & np.all(tri.min(1) <= hi, axis=1)
        if not near.any():
            continue
        sub = Mesh(cut.vertices, cut.faces[near])
        A = float(sub.area_faces.sum())
        # the share of that surface inside the solid's box, from a first draw, sets how many to draw so the part
        # inside gets CUT_FACE_DENSITY (a huge through-cut's face may be a sliver of its triangles)
        probe = area_samples(sub, 20000, seed=seed + i)
        share = max(float(np.all((probe >= lo) & (probe <= hi), axis=1).mean()), 1e-4)
        want = int(np.clip(WHOLE.cut_face_density * A * share, 50, CUT_FACE_MAX))
        q = area_samples(sub, int(min(want / share, CUT_FACE_DRAW)), seed=seed + 1000 + i)
        q = q[np.all((q >= lo) & (q <= hi), axis=1)]
        q = q[inside_solid.contains(q)]
        for j, t in enumerate(inside_cuts):
            if j != i and len(q):
                q = q[~t.contains(q)]
        out.append(q)
    return np.vstack(out) if out else np.zeros((0, 3))


def _material(m, cuts: list, seed: int) -> tuple[float, np.ndarray, np.ndarray]:
    """One part's material (the solid minus its own negative volumes): its volume, centroid, and the vertices of
    its boundary's convex hull - the solid's vertices outside every cutter plus points of the faces the cutters
    cut into it."""
    from scipy.spatial import ConvexHull
    from ..mesh.inside import inside_tester
    V, c = _mass(m)
    X = m.vertices
    if cuts:
        solid_test = inside_tester(m)
        cut_tests = [inside_tester(cut) for cut in cuts]
        cv, cc = _cut_mass(m, cuts, seed, solid_test, cut_tests)
        if V - cv > 1e-9:
            c = (V * c - cv * cc) / (V - cv)
        V = max(V - cv, 0.0)
        keep = np.ones(len(X), bool)
        for t in cut_tests:
            keep[keep] = ~t.contains(X[keep])
        X = np.vstack([X[keep], _cut_faces(m, cuts, seed, solid_test, cut_tests)])
    try:
        X = X[ConvexHull(X).vertices]                    # only its hull can bear on the whole's hull
    except Exception:
        pass
    return V, c, X


def stands(meshes: dict, cutters: Optional[dict] = None) -> dict:
    """The resting face of the whole closest to upright on which its centre of mass is supported: tilt from
    straight down, how far inside the face's outline the centre of mass projects (mm), and the face's plane
    (outward ``normal``, ``offset``: normal . x + offset = 0). Material is each solid minus its own negative
    volumes (``cutters``: the same keys): they move the centre of mass, take their vertices off the hull and add
    the faces they cut."""
    from scipy.spatial import ConvexHull
    cutters = cutters or {}
    vol, com, pts = 0.0, np.zeros(3), []
    for i, (k, m) in enumerate(meshes.items()):
        V, c, X = _material(m, list(cutters.get(k) or []), 100 * i)
        vol += V
        com += V * c
        pts.append(X)
    X = np.vstack(pts)
    com = com / vol if vol > 0 else X.mean(0)
    try:
        H = ConvexHull(X)
    except Exception:                                    # flat or degenerate: nothing to rest on
        return {"stands": False, "reason": "no convex hull"}
    planes: dict = {}
    for eq, simp in zip(H.equations, H.simplices):
        planes.setdefault(tuple(np.round(eq[:3], 3)) + (round(float(eq[3]), 1),), []).append(simp)
    best = None
    for key, simps in planes.items():
        n = np.array(key[:3])
        n /= np.linalg.norm(n)
        tilt = float(np.degrees(np.arccos(np.clip(-n[2], -1, 1))))
        if tilt > WHOLE.stand_tilt_deg or (best is not None and tilt >= best["tilt_deg"]):
            continue
        face = X[np.unique(np.concatenate(simps))]
        if len(face) < 3:
            continue
        u = np.cross(n, [1.0, 0, 0])
        u = u if np.linalg.norm(u) > 1e-3 else np.cross(n, [0, 1.0, 0])
        u /= np.linalg.norm(u)
        w = np.cross(n, u)
        try:
            h2 = ConvexHull(np.c_[face @ u, face @ w])
        except Exception:
            continue
        margin = float(-(h2.equations[:, :2] @ np.array([com @ u, com @ w]) + h2.equations[:, 2]).max())
        if margin > 0:
            best = {"tilt_deg": round(tilt, 1), "com_margin_mm": round(margin, 1),
                    "normal": [round(float(x), 4) for x in n], "offset": round(-float(n @ face.mean(0)), 3)}
    return {"stands": best is not None, **(best or {})}


def bare_share(meshes: dict, cutters: Optional[dict] = None, rest: Optional[dict] = None) -> dict:
    """The share of the parts' flat-face area with no other part within BARE_REACH_MM. The face the model stands
    on is excluded: ``rest`` (``stands``' result) gives its plane; without one, the lowest downward face."""
    from scipy.spatial import cKDTree
    from .graph import flat_faces
    from ..mesh.inside import inside_tester
    from .rigid import area_samples
    cutters = cutters or {}
    if len(meshes) < 2:
        return {"faces": 0, "bare_share": 0.0}
    if rest and rest.get("normal") is not None:
        n_rest, d_rest = np.array(rest["normal"]), float(rest["offset"])
    else:
        n_rest = np.array([0.0, 0, -1])
        d_rest = min(float(m.vertices[:, 2].min()) for m in meshes.values())    # -z + zmin = 0 on the lowest plane
    trees = {}
    for k, m in meshes.items():
        q = area_samples(m, WHOLE.bare_samples, seed=3)
        cuts = list(cutters.get(k) or [])
        if cuts:                                        # the material's surface: what the cutters left, and cut
            tests = [inside_tester(cut) for cut in cuts]
            for t in tests:
                q = q[~t.contains(q)]
            q = np.vstack([q, _cut_faces(m, cuts, 3, inside_tester(m), tests)])
        trees[k] = cKDTree(q if len(q) else m.vertices[:1])
    total = bare = 0.0
    count = 0
    for k, m in meshes.items():
        for f in flat_faces(m, cutters.get(k, ()), min_area=WHOLE.bare_min_mm2):
            if (float(np.dot(f["normal"], n_rest)) > WHOLE.rest_same
                    and abs(float(n_rest @ np.asarray(f["centre"])) + d_rest) < WHOLE.rest_near_mm):
                continue                                 # the face the model stands on
            q = f["samples"]
            lo, hi = q.min(0) - WHOLE.bare_reach_mm, q.max(0) + WHOLE.bare_reach_mm
            d = np.full(len(q), np.inf)
            for x, t in trees.items():
                if x != k and np.all(meshes[x].bounds[0] <= hi) and np.all(meshes[x].bounds[1] >= lo):
                    d = np.minimum(d, t.query(q, distance_upper_bound=WHOLE.bare_reach_mm + 0.5)[0])
            total += f["area"]
            bare += f["area"] * float((d > WHOLE.bare_reach_mm).mean())
            count += 1
    return {"faces": count, "bare_share": round(bare / total, 3) if total > 0 else 0.0}


def whole_model_items(meshes: dict, cutters: Optional[dict] = None,
                      st: Optional[dict] = None) -> tuple[list[str], dict]:
    """Judgment items from the whole-model checks and what they measured. ``st``: ``stands``' result for these
    meshes, when already computed."""
    st = st if st is not None else stands(meshes, cutters)
    bs = bare_share(meshes, cutters, st)
    items = []
    if not st["stands"]:
        items.append(f"the assembled model does not stand upright: no resting face within {WHOLE.stand_tilt_deg:.0f} deg "
                     "of straight down holds its centre of mass (right for a model meant to hang or sit on a pin; "
                     "otherwise parts are likely misplaced)")
    if bs["faces"] >= WHOLE.bare_min_faces and bs["bare_share"] > WHOLE.bare_share:
        items.append(f"{100 * bs['bare_share']:.0f}% of the flat-face area is bare (no part within "
                     f"{WHOLE.bare_reach_mm:.0f} mm; correct assemblies cover their cut faces): parts are likely misplaced")
    return items, {"stands": st, "flat_faces": bs}
