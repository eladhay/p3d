"""Assemble a multipart Bambu project into its rest pose.

Strategy (skill: geometry-verification 'Assembly ordering algorithm'):
 1. Recover each volume's authoring frame. Bambu records ``source_offset``: the translation removed when a
    file was imported. Two hypotheses per volume ('offset': mesh+offset, 'matrix': volume-matrix*mesh+offset)
    are scored by surface contact with every other volume; the evidence, not an assumption, picks the frame.
 2. Build a contact graph. Volumes with no contact (e.g. a part exported separately at the origin) are outliers.
 3. Solve each outlier as a rigid translation against its neighbours: candidates come from anti-parallel planar
    faces (plane offsets fix the normal component), a grid across the plane, then translation-only
    point-to-plane ICP on opposing-normal pairs. Candidates are ranked by deep interpenetration with closed
    neighbours (points on a shared glued surface count as contact, not penetration), then by contact, then by
    whether other isolated parts become attached. Ties within tolerance are reported as play, not hidden.
 4. Validate: connected contact graph, per-pair deep penetration, residuals. Rotational outliers are flagged,
    never silently solved.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.spatial import cKDTree

from ..mesh.inside import inside_tester
from ..mesh.model import Mesh
from ..mesh.report import mesh_metrics
from .params import group

PLACE = group("placement")


def _translation(t) -> np.ndarray:
    m = np.eye(4)
    m[:3, 3] = t
    return m


def _bbox_near(a: Mesh, b: Mesh, pad: float) -> bool:
    lo = np.maximum(a.bounds[0], b.bounds[0])
    hi = np.minimum(a.bounds[1], b.bounds[1])
    return bool(np.all(hi > lo - pad))


def surface_distance(points: np.ndarray, tree: cKDTree, centres: np.ndarray, normals: np.ndarray,
                     radius: float = 2.5) -> np.ndarray:
    """Approximate point-to-surface distance: point-to-plane of the nearest triangle when it is close,
    so coincident faces read as touching regardless of how either side is tessellated."""
    d, j = tree.query(points)
    plane = np.abs(((points - centres[j]) * normals[j]).sum(1))
    return np.where(d <= radius, np.minimum(plane, d), d)


def contact_fraction(a: Mesh, b_tree: cKDTree, tol: float = None, max_points: int = 15000) -> float:
    tol = PLACE.contact_tol if tol is None else tol
    pts = a.vertices
    if len(pts) > max_points:  # deterministic stride subsample: fractions, not counts, are compared
        pts = pts[:: int(np.ceil(len(pts) / max_points))]
    d, _ = b_tree.query(pts, distance_upper_bound=tol)
    return float(np.isfinite(d).mean()) if len(d) else 0.0


@dataclass
class Solution:
    poses: dict                          # key -> 4x4 (assembled = pose @ mesh_local)
    frame_evidence: dict = field(default_factory=dict)
    outliers: dict = field(default_factory=dict)
    graph: dict = field(default_factory=dict)
    validation: dict = field(default_factory=dict)


class AssemblySolver:
    def __init__(self, meshes: dict, offsets: dict, volume_matrices: dict, names: Optional[dict] = None,
                 log=lambda *a: None):
        self.local = meshes                 # key -> Mesh in mesh-local frame
        self.offsets = offsets              # key -> (3,) or None
        self.vmat = volume_matrices         # key -> 4x4
        self.names = names or {k: str(k) for k in meshes}
        self.log = log
        self._closed = {}

    # -- helpers ---------------------------------------------------------------------------
    def closed(self, key) -> bool:
        if key not in self._closed:
            self._closed[key] = mesh_metrics(self.local[key], "x")["is_volume"]
        return self._closed[key]

    def posed(self, key, pose) -> Mesh:
        return self.local[key].copy().apply_transform(pose)

    # -- step 1 ----------------------------------------------------------------------------
    def recover_frames(self) -> tuple[dict, dict]:
        poses, evidence = {}, {}
        base = {}
        for k, off in self.offsets.items():
            if off is not None:
                base[k] = self.posed(k, _translation(off))
        trees = {k: cKDTree(m.vertices) for k, m in base.items()}
        for k, off in self.offsets.items():
            if off is None:
                evidence[k] = {"chosen": None, "reason": "no source_offset recorded"}
                continue
            rot_identity = np.allclose(self.vmat[k][:3, :3], np.eye(3), atol=1e-5)
            cands = {"offset": _translation(off)}
            if not rot_identity:
                cands["matrix"] = _translation(off) @ np.block([[self.vmat[k][:3, :3], np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]])
            scores = {}
            for label, pose in cands.items():
                m = self.posed(k, pose)
                scores[label] = max((contact_fraction(m, trees[j]) for j in trees
                                     if j != k and _bbox_near(m, base[j], 1.0)), default=0.0)
            chosen = max(scores, key=scores.get)
            poses[k] = cands[chosen]
            evidence[k] = {"chosen": chosen, "best_neighbour_contact": scores,
                           "volume_matrix_identity": bool(rot_identity)}
        return poses, evidence

    # -- step 2 ----------------------------------------------------------------------------
    def contact_graph(self, poses: dict) -> dict:
        meshes = {k: self.posed(k, p) for k, p in poses.items()}
        trees = {k: cKDTree(m.vertices) for k, m in meshes.items()}
        edges = {}
        keys = sorted(meshes, key=str)
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                if not _bbox_near(meshes[a], meshes[b], 0.5):
                    continue
                fa, fb = contact_fraction(meshes[a], trees[b]), contact_fraction(meshes[b], trees[a])
                if max(fa, fb) > 0.002:
                    edges[(a, b)] = (fa, fb)
        adjacency = {k: set() for k in meshes}
        for a, b in edges:
            adjacency[a].add(b)
            adjacency[b].add(a)
        seen, components = set(), []
        for k in keys:
            if k in seen:
                continue
            stack, comp = [k], set()
            while stack:
                x = stack.pop()
                if x in comp:
                    continue
                comp.add(x)
                stack.extend(adjacency[x] - comp)
            seen |= comp
            components.append(comp)
        return {"edges": edges, "adjacency": adjacency, "components": components}

    # -- step 3 ----------------------------------------------------------------------------
    @staticmethod
    def _planes(mesh: Mesh, min_area: float = 150.0, max_planes: int = 6):
        n, c, a = mesh.face_normals, mesh.triangles_center, mesh.area_faces
        key = np.hstack([np.round(n * 20) / 20, np.round((np.einsum("ij,ij->i", n, c)) / 0.5)[:, None]])
        uniq, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.ravel()
        area = np.bincount(inv, weights=a)
        out = []
        for k in np.argsort(-area)[:max_planes]:
            if area[k] < min_area:
                break
            sel = inv == k
            normal = np.average(n[sel], axis=0, weights=a[sel])
            normal /= np.linalg.norm(normal)
            out.append((normal, float(np.average(c[sel] @ normal, weights=a[sel])), float(area[k])))
        return out

    def solve_outlier(self, key, fixed: dict, attach: dict, search_mm: float = 15.0, step: float = 5.0,
                      max_seeds: int = 50) -> dict:
        """Translate ``key`` so it seats against ``fixed`` meshes (world frame). ``attach`` = other isolated
        parts that should end up touching it (used for ranking only, reported as independent evidence)."""
        part = self.local[key]
        target = Mesh.concatenate(list(fixed.values()))
        tc, tn = target.triangles_center, target.face_normals
        tree = cKDTree(tc)
        testers = {k: inside_tester(m) for k, m in fixed.items() if mesh_metrics(m, "x")["is_volume"]}
        rng = np.random.default_rng(0)
        samp = rng.choice(len(part.faces), min(12000, len(part.faces)), replace=False)
        mp, mn = part.triangles_center[samp], part.face_normals[samp]
        ev = mp[rng.choice(len(mp), min(5000, len(mp)), replace=False)]

        seeds = []
        part_planes = self._planes(part)
        for pn, pd, parea in part_planes:
            sel = (tn @ (-pn)) > 0.995
            if sel.sum() < 20:
                continue
            offs = np.round((tc[sel] @ (-pn)) / 0.5) * 0.5
            vals, counts = np.unique(offs, return_counts=True)
            for hv in vals[np.argsort(-counts)[:3]]:
                on = sel.copy()
                on[sel] = np.abs(offs - hv) < 0.26
                centre = np.average(tc[on], axis=0, weights=target.area_faces[on])
                pcentre = part.triangles_center[(part.face_normals @ pn) > 0.995].mean(axis=0)
                t_norm = (-hv - pd) * pn
                t_tan = (centre - pcentre) - ((centre - pcentre) @ pn) * pn
                u = np.cross(pn, [0, 0, 1.0] if abs(pn[2]) < 0.9 else [1.0, 0, 0]); u /= np.linalg.norm(u)
                w = np.cross(pn, u)
                grid = np.arange(-search_mm, search_mm + 1e-9, step)
                for du in grid:
                    for dw in grid:
                        seeds.append(t_norm + t_tan + du * u + dw * w)
        if not seeds:
            return {"status": "unsolved", "reason": "no anti-parallel planar faces between outlier and neighbours"}
        seeds = np.array(seeds)
        # cheap pre-screen: fraction of a coarse probe within 3 mm of a neighbour; ICP only the best seeds
        probe = mp[:: max(1, len(mp) // 1200)]
        cheap = np.array([np.isfinite(tree.query(probe + sd, distance_upper_bound=3.0)[0]).mean() for sd in seeds])
        order = [i for i in np.argsort(-cheap) if cheap[i] > 0.02][:max_seeds]
        self.log(f"  {len(seeds)} plane-anchored seeds, {len(order)} kept after pre-screen")
        seeds = seeds[order]

        def icp(t, iters=40, maxd=1.5):
            err, npairs = np.inf, 0
            for _ in range(iters):
                d, j = tree.query(mp + t, distance_upper_bound=maxd)
                ok = np.isfinite(d)
                ok[ok] &= (mn[ok] * tn[j[ok]]).sum(1) < -0.8
                if ok.sum() < 50:
                    return t, np.inf, 0
                q, n = tc[j[ok]], tn[j[ok]]
                r = ((q - (mp[ok] + t)) * n).sum(1)
                keep = np.abs(r) <= np.quantile(np.abs(r), 0.8)
                dt, *_ = np.linalg.lstsq(n[keep], r[keep], rcond=None)
                t = t + dt
                err, npairs = float(np.abs(r[keep]).mean()), int(ok.sum())
                if np.linalg.norm(dt) < 1e-6:
                    break
            return t, err, npairs

        results = []
        seen = []
        for n_seed, s in enumerate(seeds):
            if any(np.linalg.norm(s - x) < 0.5 for x in seen):
                continue
            t, err, npairs = icp(s)
            if n_seed % 10 == 0:
                self.log(f"  seed {n_seed}/{len(seeds)}")
            if not np.isfinite(err):
                continue
            if any(np.linalg.norm(t - x) < 0.05 for x in seen):
                continue
            seen.append(t)
            p = ev + t
            dist = surface_distance(p, tree, tc, tn)
            contact = float((dist <= PLACE.deep_tol).mean())
            deep = 0.0
            for tester in testers.values():
                deep += float((tester.contains(p) & (dist > PLACE.deep_tol)).mean())
            moved = part.copy().apply_translation(t)
            attached = {}
            if attach:
                mt = cKDTree(moved.vertices)
                for ak, am in attach.items():
                    attached[ak] = contact_fraction(am, mt)
            results.append({"t": t, "residual_mm": err, "pairs": npairs, "contact": contact,
                            "deep_penetration": deep, "attach": attached})
        if not results:
            return {"status": "unsolved", "reason": "ICP found no seated candidate"}
        results.sort(key=lambda r: (round(r["deep_penetration"], 3), -round(r["contact"], 2),
                                    -sum(r["attach"].values()), r["residual_mm"]))
        best = results[0]
        equivalent = [r for r in results if abs(r["deep_penetration"] - best["deep_penetration"]) < 0.002
                      and abs(r["contact"] - best["contact"]) < 0.02 and np.linalg.norm(r["t"] - best["t"]) < 2.0]
        ts = np.array([r["t"] for r in equivalent])
        t_final = ts.mean(axis=0)
        return {
            "status": "solved" if best["deep_penetration"] < 0.01 and best["contact"] > 0.05 else "doubtful",
            "translation": t_final.tolist(),
            "play_mm": (np.ptp(ts, axis=0)).tolist(),
            "best": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in best.items()},
            "candidates_evaluated": len(results),
            "runner_up": None if len(results) < 2 else {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                                         for k, v in results[len(equivalent)].items()} if len(results) > len(equivalent) else None,
            "note": "translation-only; the outlier's stored orientation matched anti-parallel planar faces",
        }

    # -- full pipeline ----------------------------------------------------------------------
    def solve(self) -> Solution:
        poses, evidence = self.recover_frames()
        self.log(f"frames recovered for {len(poses)} volumes")
        norms = {k: (np.inf if o is None else float(np.linalg.norm(o))) for k, o in self.offsets.items()}
        finite = [n for n in norms.values() if np.isfinite(n)]
        spread = float(np.median(finite)) if finite else 0.0
        # exported-at-origin parts are pose outliers even if they happen to overlap something at the origin
        origin_like = [k for k, n in norms.items() if (not np.isfinite(n)) or (spread > 20.0 and n < 5.0)]
        placed = {k: p for k, p in poses.items() if k not in origin_like}
        g = self.contact_graph(placed)
        if not g["components"]:
            raise ValueError("no part has a recoverable source frame (no source offsets): nothing to anchor on")
        main = max(g["components"], key=len)
        isolated = [k for comp in g["components"] if comp is not main for k in comp]
        self.log(f"contact graph: {len(g['components'])} components; origin-exported: "
                 f"{[self.names[k] for k in origin_like]}; isolated: {[self.names[k] for k in isolated]}")
        outliers = {}
        main_meshes = {j: self.posed(j, poses[j]) for j in main}
        others = {j: self.posed(j, poses[j]) for j in isolated}
        for k in origin_like:
            fixed = main_meshes
            if others:  # parts left floating usually sit on the outlier: search near them
                anchor = np.vstack([m.vertices for m in others.values()])
                lo, hi = anchor.min(0) - 45, anchor.max(0) + 45
                near = {j: m for j, m in main_meshes.items() if np.all(m.bounds[1] > lo) and np.all(m.bounds[0] < hi)}
                fixed = near or main_meshes
            self.log(f"solving {self.names[k]} against {len(fixed)} neighbours")
            res = self.solve_outlier(k, fixed, others)
            outliers[k] = res
            if res.get("translation") is not None:
                poses[k] = _translation(res["translation"])
        g2 = self.contact_graph(poses)
        return Solution(poses=poses, frame_evidence=evidence, outliers=outliers,
                        graph={"before": {"components": len(g["components"]), "isolated": isolated,
                                          "origin_exported": origin_like},
                               "after": {"components": len(g2["components"]), "edges": len(g2["edges"]),
                                         "component_sizes": sorted(len(c) for c in g2["components"])}},
                        validation={"edges": g2["edges"]})

    def penetration_audit(self, poses: dict, edges: dict, samples: int = 8000) -> list:
        from ..mesh.inside import penetration
        meshes = {k: self.posed(k, p) for k, p in poses.items()}
        rows = []
        for a, b in edges:
            for mv, fx in ((a, b), (b, a)):
                if not self.closed(fx):
                    continue
                r = penetration(meshes[mv], meshes[fx], samples, contact_tol=PLACE.deep_tol)
                if r["inside_fraction"] > 0:
                    # names are not unique (two volumes may share a file name): the ids tell the parts apart
                    rows.append({"part": f"{self.names[mv]}#{mv}", "inside": f"{self.names[fx]}#{fx}",
                                 "fraction": r["inside_fraction"], "max_depth_mm": r["depth_max_mm"]})
        return sorted(rows, key=lambda r: -r["fraction"])
