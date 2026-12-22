"""Cut connectors as assembly evidence.

When Bambu Studio cuts a model with connectors, each connector leaves a pair of cutter volumes, ``<stem>_A`` in
one piece and ``<stem>_B`` in the other (the pieces share a ``cut_id``). Assembled, the two cutters are coaxial
and their mouths meet on the cut face. That fixes the pieces' relative pose exactly, whatever the saved view
says: a pair that does not line up means a piece is out of place, and the pairs themselves say where it goes.

A cutter's frame is read from geometry, not from its (baked) local coordinates: it lies just under its piece's
cut face, so the piece's surface point nearest the cutter's centroid is the mouth and the direction from there
through the centroid points into the piece; the depth is twice that distance.
"""

from __future__ import annotations

import re

import numpy as np

from ..mesh.distance import nearest_on_surface
from ..mesh.model import DisjointSets, Mesh
from .params import group

PLACE = group("placement")

PAIR_NAME = re.compile(r"^(?P<stem>.+)_(?P<side>[AB])$")


def cutter_frame(cutter: Mesh, owner) -> dict:
    """``owner``: the piece's mesh, or its prebuilt ``SurfaceDistance``."""
    c = cutter.vertices.mean(0)
    near, d = owner.nearest(c[None]) if hasattr(owner, "nearest") else nearest_on_surface(c[None], owner)
    axis = c - near[0]
    n = float(np.linalg.norm(axis))
    axis = axis / n if n > 1e-9 else np.array([0.0, 0.0, 1.0])
    return {"mouth": near[0], "axis": axis, "depth": 2 * float(d[0]), "centroid": c}


def pair_frames(cutters: list[tuple], owners: dict[int, Mesh], cut_info: dict[int, dict]) -> list[tuple[dict, dict]]:
    """``cutters``: (name, owner object id, part id, cutter mesh in the group frame). Pairs ``X_A``/``X_B`` in
    different objects, each with its frame - only between parts the project's cut record lists as connectors,
    of objects from the same cut (a name alone is not evidence: ``vent_A``/``vent_B`` are just names)."""
    by_stem: dict[tuple, dict] = {}
    for name, oid, pid, mesh in cutters:
        info = cut_info.get(oid)
        m = PAIR_NAME.match(name or "")
        if not m or not info or pid not in info["connector_parts"]:
            continue
        by_stem.setdefault((info["cut_id"], m["stem"]), {})[m["side"]] = (name, oid, mesh)
    from ..mesh.distance import surface_index

    def owner(o):
        return surface_index(owners[o])                      # one exact index per piece, shared by its cutters
    out = []
    for _, sides in sorted(by_stem.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        if set(sides) != {"A", "B"} or sides["A"][1] == sides["B"][1]:
            continue
        fa = {"name": sides["A"][0], "oid": sides["A"][1], **cutter_frame(sides["A"][2], owner(sides["A"][1]))}
        fb = {"name": sides["B"][0], "oid": sides["B"][1], **cutter_frame(sides["B"][2], owner(sides["B"][1]))}
        out.append((fa, fb))
    return out


def _apply(T: np.ndarray, f: dict) -> dict:
    return {**f, "mouth": T[:3, :3] @ f["mouth"] + T[:3, 3], "axis": T[:3, :3] @ f["axis"]}


def _residual(fx: dict, fy: dict) -> tuple[float, float]:
    gap = float(np.linalg.norm(fx["mouth"] - fy["mouth"]))
    ang = float(np.degrees(np.arccos(np.clip(-fx["axis"] @ fy["axis"], -1, 1))))
    return gap, ang


def _kabsch(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, qc - R @ pc
    return T


def _min_rotation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    v, c = np.cross(a, b), float(a @ b)
    if c < -0.999999:
        p = np.eye(3)[int(np.argmin(np.abs(a)))]
        v = np.cross(a, p)
        v /= np.linalg.norm(v)
        return 2 * np.outer(v, v) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def register(pairs: list[tuple[dict, dict]], volumes: dict[int, float]) -> tuple[dict[int, np.ndarray], dict]:
    """Corrections for every connected set of pieces (pieces linked by pairs), each from the anchor that leaves
    the most volume where the saved view put it (pieces that already agree stay; only those out of place
    move). See ``register_from``."""
    sets = DisjointSets(f["oid"] for pr in pairs for f in pr)
    for fa, fb in pairs:
        sets.union(fa["oid"], fb["oid"])
    comps: dict[int, list[int]] = sets.groups(sorted(sets.parent))
    T_all, report = {}, {"pairs": len(pairs), "pieces": {}, "components": []}
    for members in comps.values():
        sub = [pr for pr in pairs if pr[0]["oid"] in members]
        best = None
        for a in members:
            T, rep = register_from(sub, volumes, a)
            moved = sum(volumes.get(o, 0.0) for o in T)
            if best is None or (moved, -volumes.get(a, 0.0)) < best[0]:
                best = ((moved, -volumes.get(a, 0.0)), T, rep)
        T_all.update(best[1])
        report["pieces"].update(best[2]["pieces"])
        report["components"].append({"pieces": members, "anchor": best[2]["anchor"]})
    return T_all, report


def register_from(pairs: list[tuple[dict, dict]], volumes: dict[int, float],
                  anchor: int) -> tuple[dict[int, np.ndarray], dict]:
    """Corrections (4x4, applied on the left of an object's pose) that make every connector pair meet.

    ``anchor`` stays; pieces are fixed outwards along the pair graph. A piece whose pairs with the
    fixed pieces already agree keeps its pose; otherwise it is moved: by a rigid least-squares fit of mouths and
    axes when it has two or more pairs there, by the smallest rotation aligning the axes (keeping its saved spin)
    plus a translation when it has one."""
    oids = {f["oid"] for pr in pairs for f in pr}
    report = {"pairs": len(pairs), "pieces": {}}
    if not oids:
        return {}, report
    fixed = {anchor: np.eye(4)}
    report["anchor"] = anchor
    while True:
        best = None
        for o in oids - set(fixed):
            links = []
            for fa, fb in pairs:
                for mine, other in ((fa, fb), (fb, fa)):
                    if mine["oid"] == o and other["oid"] in fixed:
                        links.append((mine, _apply(fixed[other["oid"]], other)))
            if links and (best is None or len(links) > len(best[1])):
                best = (o, links)
        if best is None:
            break
        o, links = best
        res = [_residual(t, m) for m, t in links]
        if all(g <= PLACE.aligned_mm and a <= PLACE.aligned_deg for g, a in res):
            fixed[o] = np.eye(4)
            report["pieces"][o] = {"links": len(links), "moved": False,
                                   "residual_mm_deg": [[round(g, 3), round(a, 2)] for g, a in res]}
            continue
        if len(links) >= 2:
            P = np.vstack([[m["mouth"], m["mouth"] + 5 * m["axis"]] for m, _ in links])
            Q = np.vstack([[t["mouth"], t["mouth"] - 5 * t["axis"]] for _, t in links])
            T = _kabsch(P, Q)
            how = f"rigid fit to {len(links)} connector pairs"
        else:
            m, t = links[0]
            T = np.eye(4)
            T[:3, :3] = _min_rotation(m["axis"], -t["axis"])
            T[:3, 3] = t["mouth"] - T[:3, :3] @ m["mouth"]
            how = "one connector pair: axes aligned by the smallest rotation, mouths joined"
        after = [_residual(t, _apply(T, m)) for m, t in links]
        if any(g > PLACE.accept_mm or a > PLACE.accept_deg for g, a in after):
            # the pairs cannot all be met by one rigid move: keep the saved pose and say so
            fixed[o] = np.eye(4)
            report["pieces"][o] = {"links": len(links), "moved": False, "unresolved": True,
                                   "residual_before_mm_deg": [[round(g, 3), round(a, 2)] for g, a in res],
                                   "residual_after_fit_mm_deg": [[round(g, 3), round(a, 2)] for g, a in after]}
            continue
        fixed[o] = T
        report["pieces"][o] = {"links": len(links), "moved": True, "method": how,
                               "rotation_deg": round(float(np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1)))), 2),
                               "translation_mm": round(float(np.linalg.norm(T[:3, 3])), 3),
                               "residual_before_mm_deg": [[round(g, 3), round(a, 2)] for g, a in res],
                               "residual_after_mm_deg": [[round(g, 3), round(a, 2)] for g, a in after]}
    return {o: T for o, T in fixed.items() if not np.allclose(T, np.eye(4))}, report
