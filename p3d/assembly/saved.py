"""Decode Bambu Studio's saved assembly view into rigid groups with known internal poses.

Studio stores, per object, an assembly-view instance transform ``T = [A | t]`` and an ``offset``. Objects
imported together share one arrangement origin ``g``, so ``t - offset`` (or ``t - s*offset``) is constant
across such a group. Inside a group the relative placement is the offset. Two unit conventions occur:

* ``raw``    offsets are in the same units as the assembly view: rest translation = ``offset``;
* ``scaled`` offsets stayed in the source units when the objects were later scaled by ``s``:
             rest translation = ``s * offset`` (Studio then shows the group "exploded").

The keying and the convention are not assumed: every keying that clusters objects is tried and, per group,
the convention whose members touch without interpenetrating is kept (with the evidence recorded).
Objects that share an origin also include cut siblings, whose component matrices already hold the cut frame.
An object with no saved offset and a unique origin is left ``unanchored`` (for example a loose connector), unless
it knits another saved frame together where that frame's origin puts it (``_shared_frames``).
Poses are object-level (``[A | offset']``); each volume applies its own component matrix on top, so cutters
and parts of one object stay together: ``group-frame vertex = pose @ component_matrix @ mesh-local vertex``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.spatial import cKDTree

from ..mesh.model import DisjointSets, Mesh
from .params import DEFAULT, group

SAVED = group("saved")
# former module constants other modules and tests read: the defaults (the active values are the
# GraphParams' in force, read through the groups above)
REG_RANGE = DEFAULT.saved.reg_range
SHARED_KNIT = DEFAULT.saved.shared_knit
SAME_TURN = DEFAULT.saved.same_turn


@dataclass
class RigidGroup:
    members: list[int]                       # object ids
    poses: dict[int, np.ndarray]             # object id -> object-level pose (apply before component matrices)
    convention: str                          # raw | scaled | single | unanchored
    evidence: dict = field(default_factory=dict)

    @property
    def size(self) -> int:
        return len(self.members)


def _scale(A: np.ndarray) -> float:
    return float(np.linalg.svd(A, compute_uv=False).mean())


def _cluster(keys: dict[int, np.ndarray], tol: float = None) -> list[list[int]]:
    tol = SAVED.key_tol if tol is None else tol
    ids = list(keys)
    if not ids:
        return []
    tree = cKDTree(np.array([keys[i] for i in ids]))
    seen, out = set(), []
    for n, i in enumerate(ids):
        if i in seen:
            continue
        members = [ids[j] for j in tree.query_ball_point(keys[i], tol) if ids[j] not in seen]
        seen.update(members)
        out.append(sorted(members))
    return out


def _object_pose(T: np.ndarray, offset: np.ndarray, convention: str) -> np.ndarray:
    A = T[:3, :3]
    P = np.eye(4)
    P[:3, :3] = A
    P[:3, 3] = offset * (_scale(A) if convention == "scaled" else 1.0)
    return P


def _internal_evidence(meshes: dict[int, Mesh], sample: int = 3000) -> dict:
    """Pairwise contact / penetration evidence for one candidate internal arrangement.

    Uses area-weighted surface samples (not vertices): two coarse meshes can share a face with no vertex of
    one near any vertex of the other.
    """
    from ..mesh.inside import inside_tester
    from .rigid import area_samples
    ids = list(meshes)
    contact_pairs, deep = 0, 0.0
    sets = DisjointSets(ids)
    samples = {i: area_samples(meshes[i], sample, seed=i) for i in ids}
    dense = {i: np.vstack([area_samples(meshes[i], sample * 4, seed=i + 1), meshes[i].vertices]) for i in ids}
    spacing = {i: float(np.sqrt(max(meshes[i].area, 1e-9) / (sample * 4))) for i in ids}
    trees = {i: cKDTree(dense[i]) for i in ids}
    # pairs are visited by their later mesh, so each mesh's inside tester is built once and only one is held at a
    # time; the shares are then summed in pair order
    inside = {}
    for b_i, b in enumerate(ids):
        tester = None
        for a in ids[:b_i]:
            ma, mb = meshes[a], meshes[b]
            lo = np.maximum(ma.bounds[0], mb.bounds[0]) - SAVED.contact_tol
            hi = np.minimum(ma.bounds[1], mb.bounds[1]) + SAVED.contact_tol
            if np.any(hi < lo):
                continue
            tester = tester or inside_tester(mb, cell=2.0)
            inside[a, b] = float(tester.contains(samples[a]).mean())
    for a_i, a in enumerate(ids):
        for b in ids[a_i + 1:]:
            if (a, b) not in inside:
                continue
            tol = max(SAVED.contact_tol, 1.5 * spacing[b])
            d, _ = trees[b].query(samples[a], distance_upper_bound=tol)
            if np.isfinite(d).any():
                contact_pairs += 1
                sets.union(a, b)
            deep += inside[a, b]
    n = len(ids)
    components = len({sets.find(i) for i in ids})
    return {"touching_pairs": contact_pairs, "pairs": n * (n - 1) // 2, "components": components,
            "mean_inside_fraction": deep / max(1, contact_pairs), "connected_fraction": contact_pairs / max(1, n - 1)}


def decode_saved_groups(project, meshes: dict[int, list[tuple[Mesh, np.ndarray]]],
                        cutters: Optional[dict] = None) -> tuple[list[RigidGroup], dict]:
    """``meshes``: object id -> [(mesh-local Mesh, component matrix)] for the MODEL volumes of each object;
    ``cutters``: the same for their negative volumes (cavities are not material when judging burial).

    Returns rigid groups (largest first) and a report of how the keying and conventions were chosen.
    """
    saved = {oid: v for oid, v in project.saved_assembly.items() if oid in meshes}
    report: dict = {"objects_with_saved_pose": len(saved), "objects": len(meshes)}
    if len(saved) < 2:
        report["usable"] = False
        return [], report
    keyings = {
        "t_minus_offset": {oid: saved[oid][0][:3, 3] - saved[oid][1] for oid in saved},
        "t_minus_scaled_offset": {oid: saved[oid][0][:3, 3] - _scale(saved[oid][0][:3, :3]) * saved[oid][1]
                                  for oid in saved},
    }
    best_key, best_clusters = None, None
    for name, keys in keyings.items():
        clusters = _cluster(keys)
        if best_clusters is None or len(clusters) < len(best_clusters):
            best_key, best_clusters = name, clusters
    report["keying"] = best_key
    best_clusters = _join_imports(best_clusters or [], saved,
                                  {v.object_id: v.object_name for v in getattr(project, "volumes", [])}, report)
    groups: list[RigidGroup] = []
    unplaced, scaled = [], {}
    for members in best_clusters or []:
        if len(members) == 1:
            oid = members[0]
            pose = _object_pose(*saved[oid], "raw")
            if np.linalg.norm(saved[oid][1]) > 1e-9:          # has a place in some saved frame
                groups.append(RigidGroup([oid], {oid: pose}, "single"))
                other = _object_pose(*saved[oid], "scaled")  # a scaled object's offset may be in source units
                if float(np.abs(other[:3, 3] - pose[:3, 3]).max()) > SAVED.key_tol:
                    scaled[oid] = other
            else:                       # usually not placed: unanchored (added below) unless it joins a frame
                unplaced.append(RigidGroup([oid], {oid: pose}, "single"))
            continue
        candidates = {}
        scales = {oid: _scale(saved[oid][0][:3, :3]) for oid in members}
        conventions = ["raw"] if all(abs(s - 1) < 1e-6 for s in scales.values()) else ["raw", "scaled"]
        for conv in conventions:
            poses = {oid: _object_pose(*saved[oid], conv) for oid in members}
            posed = {oid: Mesh.concatenate([m.copy().apply_transform(poses[oid] @ c) for m, c in meshes[oid]])
                     for oid in members}
            candidates[conv] = (poses, _internal_evidence(posed))
        # prefer the arrangement whose members form one connected whole, then the least interpenetrating: a
        # count of touching pairs would reward the convention that crams everything together
        conv = min(candidates, key=lambda c: (candidates[c][1]["components"],
                                              candidates[c][1]["mean_inside_fraction"]))
        poses = candidates[conv][0]
        # a member buried inside another has no real place in this frame (connectors parked at the origin):
        # it leaves the group and is placed on its own evidence
        posed = {oid: Mesh.concatenate([m.copy().apply_transform(poses[oid] @ c) for m, c in meshes[oid]])
                 for oid in members}
        cavities = {oid: [m.copy().apply_transform(poses[oid] @ c) for m, c in (cutters or {}).get(oid, [])]
                    for oid in members}
        buried = _buried(posed, cavities)
        if buried:
            report.setdefault("buried_members", []).extend(sorted(buried))
        kept = [oid for oid in sorted(members) if oid not in buried]
        # members that all have a zero offset may share a real frame (the pieces of a cut, each where it was cut)
        # or merely a plate spot (unplaced objects key at it, each centred on its own origin): pieces of a frame
        # sit apart, objects parked on one spot share one centre and run through each other. Co-centred members
        # that fit together without interpenetrating (a ring and its insert) are a real frame and stay a group.
        centres = np.array([posed[o].bounds.mean(0) for o in kept])
        if (len(kept) > 1 and all(np.linalg.norm(saved[oid][1]) <= 1e-9 for oid in members)
                and float(np.ptp(centres, axis=0).max()) <= SAVED.parked_spot_mm
                and (_material_components({o: posed[o] for o in kept}, cavities) > 1
                     or _deep_overlap({o: posed[o] for o in kept}, cavities) > SAVED.parked_overlap)):
            report.setdefault("unplaced_members", []).extend(kept)
            continue
        if len(kept) > 1:
            groups.append(RigidGroup(kept, {o: poses[o] for o in kept}, conv,
                                     {c: e for c, (_, e) in candidates.items()}))
        elif kept:                     # the one real part the parked ones belong to: it keeps its saved frame
            groups.append(RigidGroup(kept, {kept[0]: poses[kept[0]]}, "single"))
    groups = _shared_frames(groups, meshes, cutters, report, unplaced, scaled)
    groups = _source_unit(project, groups, meshes, cutters, report)
    for oid in meshes:
        if not any(oid in g.members for g in groups):
            T = saved[oid][0] if oid in saved else np.eye(4)
            P = np.eye(4)
            P[:3, :3] = T[:3, :3]                  # keep its scale/orientation, position unknown
            groups.append(RigidGroup([oid], {oid: P}, "unanchored"))
    groups = _register_loose(groups, meshes, cutters, report)
    groups.sort(key=lambda g: -g.size)
    report["usable"] = any(g.size > 1 for g in groups)
    report["groups"] = [{"members": g.members, "convention": g.convention, "evidence": g.evidence} for g in groups]
    return groups, report


def _source_unit(project, groups: list[RigidGroup], meshes: dict, cutters: Optional[dict],
                 report: dict) -> list[RigidGroup]:
    """Parts whose recorded source offsets put them in one scene form a rigid unit, checked by geometry. Studio
    records the translation it removed from each imported mesh; when the parts were exported from one modelling
    scene (a figure's parts, each its own file), placing each mesh at its offset rebuilds the figure, even where
    the saved assembly view is a default row. The offsets are a hypothesis like any saved frame: both readings
    (the mesh plus its offset, and the volume matrix applied first) are always posed, and the largest touching component
    is kept only when it holds at least SRC_MIN parts and SRC_COVER of the objects with an offset (export batches
    laid out for printing fall apart into many pieces), no part lies buried in another, and no part has more than
    SRC_OVERLAP of its surface deep inside another (parts misread into one scene run through each other;
    a small inlay - SRC_INLAY of the other's area - is exempt). It is adopted only when it relates at least as many
    parts as the largest saved frame, and only parts no saved frame of two or more holds join it. Of the two
    readings the larger unit wins; between units of one size, the one with the smaller worst overlap."""
    # parts with no saved offset that a saved frame took in (_shared_frames) are held by geometry alone: a source
    # scene that poses them outranks that join, so they neither hold a part nor count towards the frame's size
    zj = {o for g in groups for o in g.evidence.get("zero_joined", [])}
    real = lambda g: [o for o in g.members if o not in zj]
    # a frame without them is what competes, and where one of them was the only bridge between its imports it falls
    # into the pieces ``_split_frame`` would make: each piece is a frame of its own size
    pieces = []
    for g in groups:
        if len(real(g)) < len(g.members) and len(real(g)) > 1:
            pieces += [p.members for p in _split_frame(g, real(g), meshes, cutters)]
        else:
            pieces.append(real(g))
    held = {o for p in pieces if len(p) > 1 for o in p}
    largest = max([len(p) for p in pieces if len(p) > 1], default=0)
    vols: dict = {}
    for v in getattr(project, "volumes", []):
        if v.is_model and v.object_id in meshes:
            vols.setdefault(v.object_id, []).append(v)
    with_offset = [o for o in meshes
                   if vols.get(o) and len(vols[o]) == len(meshes[o]) and all(v.source_offset is not None for v in vols[o])]
    if len(with_offset) < SAVED.src_min or len(with_offset) < largest:
        return groups
    free = [o for o in with_offset if o not in held]
    if len(free) < max(SAVED.src_min, largest) or len(free) < SAVED.src_cover * len(with_offset):
        return groups                               # no unit of these could pass: nothing to pose
    tried = []
    best = None
    first = None
    for hyp in ("offset", "matrix"):
        poses = {}
        for o in free:
            ps = []
            for v in vols[o]:
                P = np.eye(4)
                P[:3, 3] = v.source_offset
                if hyp == "matrix":
                    P = P @ v.volume_matrix
                ps.append(P @ np.linalg.inv(v.component_matrix))
            if all(float(np.abs(p - ps[0]).max()) <= SAVED.src_same for p in ps):
                poses[o] = ps[0]
        if first is not None and poses.keys() == first.keys() and all(
                float(np.abs(poses[o] - first[o]).max()) <= SAVED.src_same for o in poses):
            tried.append({"reading": hyp, "same_as": "offset"})   # identity volume matrices: one reading, posed once
            continue
        first = poses
        posed = {o: Mesh.concatenate([m.copy().apply_transform(poses[o] @ c) for m, c in meshes[o]]) for o in poses}
        cav = {o: [m.copy().apply_transform(poses[o] @ c) for m, c in (cutters or {}).get(o, [])] for o in poses}
        sets = DisjointSets(poses)
        for a, b in _material_pairs(posed, cav):
            sets.union(a, b)
        comps: dict = sets.groups(poses)
        unit = sorted(max(comps.values(), key=len, default=[]))
        entry = {"reading": hyp, "pieces": len(comps), "unit": unit}
        tried.append(entry)
        if len(unit) < max(SAVED.src_min, largest) or len(unit) < SAVED.src_cover * len(with_offset):
            entry["refused"] = "too few parts in one piece"
            continue
        sub = {o: posed[o] for o in unit}
        subc = {o: cav[o] for o in unit}
        if _buried(sub, subc):
            entry["refused"] = "a part lies buried in another"
            continue
        fields = {o: _material_field(m, subc[o]) for o, m in sub.items()}
        if not all(getattr(f, "closed", True) for f in fields.values()):
            entry["refused"] = "an open mesh: overlap not measurable"
            continue
        worst = 0.0
        for a in unit:
            pts = _surface_samples(sub[a], subc[a], 3000, a)
            for b in unit:
                if b != a and float(sub[a].area) >= SAVED.src_inlay * float(sub[b].area):
                    worst = max(worst, float((fields[b](pts) < -SAVED.parked_depth).mean()))
        entry["worst_overlap"] = round(worst, 3)
        if worst > SAVED.src_overlap:
            entry["refused"] = "parts run through each other"
            continue
        # the larger unit wins; between units of one size, the one whose parts run less into each other
        if best is None or (len(unit), -worst) > (len(best[1]), -best[3]):
            best = (hyp, unit, poses, worst)
    report["source_unit"] = tried
    if best is None:
        return groups
    hyp, unit, poses, _ = best
    report["source_unit_reading"] = hyp
    rest = []
    for g in groups:
        keep = [o for o in g.members if o not in unit]
        if len(keep) == len(g.members):
            rest.append(g)
        elif keep:                                  # the unit took a part this frame had joined without an offset
            rest += _split_frame(g, keep, meshes, cutters)
    return [RigidGroup(unit, {o: poses[o] for o in unit}, "source", {"source_offset": hyp})] + rest


def _split_frame(g: RigidGroup, keep: list, meshes: dict, cutters: Optional[dict]) -> list[RigidGroup]:
    """A joined frame left with ``keep`` once a source unit took some of its parts. An import may have joined by
    touching a part that is now gone, so the frame is rebuilt from its imports (the base and each joined entry,
    each kept whole) as it was joined: in the original order, each import joins only on a knit of SHARED_KNIT with
    what remains; every other connected set of imports becomes a frame of its own. Each piece keeps its share of
    the join log and of the weak-join markers."""
    log = [dict(e, members=[o for o in e["members"] if o in keep]) for e in g.evidence.get("shared_frame", [])]
    log = [e for e in log if e["members"]]
    in_log = {o for e in log for o in e["members"]}
    atoms = [[o for o in keep if o not in in_log]] + [e["members"] for e in log]
    atoms = [a for a in atoms if a]
    posed = {o: Mesh.concatenate([m.copy().apply_transform(g.poses[o] @ c) for m, c in meshes[o]]) for o in keep}
    cav = {o: [m.copy().apply_transform(g.poses[o] @ c) for m, c in (cutters or {}).get(o, [])] for o in keep}
    atom_of = {o: i for i, a in enumerate(atoms) for o in a}
    sets = DisjointSets(range(len(atoms)))
    pairs = _material_pairs(posed, cav) if len(atoms) > 1 else []
    # the frame is rebuilt as it was joined: from its base, each import in its original order joins only on the knit
    # it has with what remains (a contact it made through a part now gone may leave a single touch, below
    # SHARED_KNIT); imports that no longer join form frames of their own, by contact among themselves
    comps = lambda idx: _count_components([o for i in idx for o in atoms[i]], pairs)
    base = [0]
    for i in range(1, len(atoms)):
        if comps(base) + comps([i]) - comps(base + [i]) >= SAVED.shared_knit:
            base.append(i)
    for a, b in pairs:
        if (atom_of[a] in base) == (atom_of[b] in base):
            sets.union(atom_of[a], atom_of[b])
    for i in base[1:]:
        sets.union(i, 0)
    pieces: dict = sets.groups(range(len(atoms)))
    out = []
    for idx in pieces.values():
        members = sorted(o for i in idx for o in atoms[i])
        ev = {k: v for k, v in g.evidence.items() if k not in ("shared_frame", "zero_joined")}
        if len(idx) > 1:                            # still a join of imports: the later ones are its log
            ev["shared_frame"] = [e for e in log if set(e["members"]) <= set(members)][-(len(idx) - 1):]
            zero = [o for o in g.evidence.get("zero_joined", []) if o in members]
            if zero:
                ev["zero_joined"] = zero
        out.append(RigidGroup(members, {o: g.poses[o] for o in members}, g.convention, ev))
    return out


# "Fixture AMS.stl_12_A": piece 12 of the file "Fixture AMS.stl", as Studio names the objects it splits an import into;
# a bare "Bracket_2" may be any object, so the mesh file's extension is required
IMPORT_PIECE = re.compile(r"^(.+?\.(?:stl|obj|3mf|step|stp|ply|amf|off|glb|gltf))_\d+(?:[_\- ].*)?$", re.IGNORECASE)


def import_files(names: dict) -> dict:
    """Each object that is a piece of a split import: object id -> the import's file name. A file whose pieces occur
    more than once (the split model imported or duplicated twice) has no one frame, so its pieces are left out."""
    count: dict = {}
    for n in names.values():
        count[n] = count.get(n, 0) + 1
    out = {o: m.group(1) for o, n in names.items() if (m := IMPORT_PIECE.match(n or ""))}
    copied = {out[o] for o, n in names.items() if o in out and count[n] > 1}
    return {o: f for o, f in out.items() if f not in copied}


def _join_imports(clusters: list[list[int]], saved: dict, names: dict, report: dict) -> list[list[int]]:
    """Pieces of one import (an object split into parts: the same file name before the ``_N`` suffix) share that
    import's frame through their offsets, even when some were moved in the assembly view and so key apart (a fly
    set aside, a lily pad moved off its mug): their clusters are one. Only pieces with a nonzero offset and the
    same assembly-view rotation count; a piece the cut or Boolean edit re-centred lands buried in the others and
    the burial check takes it out again. A file whose pieces occur more than once (the split model imported or
    duplicated twice) has no one frame to share, so its pieces are left as they key."""
    sets = DisjointSets(range(len(clusters)))
    find = sets.find
    count: dict = {}
    for members in clusters:
        for oid in members:
            count[names.get(oid)] = count.get(names.get(oid), 0) + 1
    copied = {m.group(1) for n, k in count.items() if k > 1 and (m := IMPORT_PIECE.match(n or ""))}
    seen: dict = {}
    for i, members in enumerate(clusters):
        for oid in members:
            m = IMPORT_PIECE.match(names.get(oid) or "")
            if not m or m.group(1) in copied or np.linalg.norm(saved[oid][1]) <= 1e-9:
                continue
            A = saved[oid][0][:3, :3]
            for j, B in seen.get(m.group(1), []):
                if float(np.abs(A - B).max()) <= SAVED.same_turn:
                    sets.union(i, j)
                    break
            else:
                seen.setdefault(m.group(1), []).append((i, A))
    joined: dict = {}
    for i, members in enumerate(clusters):
        joined.setdefault(find(i), []).extend(members)
    out = [sorted(v) for v in joined.values()]
    moved = [v for k, v in joined.items() if sum(find(i) == k for i in range(len(clusters))) > 1]
    if moved:
        report["import_joined"] = [sorted(v) for v in moved]
    return out


def _shared_frames(groups: list[RigidGroup], meshes: dict, cutters: Optional[dict], report: dict,
                   unplaced: list = (), scaled: Optional[dict] = None) -> list[RigidGroup]:
    """Join saved frames that are one frame. Each import keeps its own arrangement origin, but parts exported
    separately from one scene (the colours of a figure, each exported on its own) carry offsets from the same
    scene origin: placed by their offsets alone they knit into one whole. A frame joins the growing frame when
    together they form at least SHARED_KNIT fewer separate pieces than apart (contact across several pieces, not
    one chance touch) and no member runs through the other frame's members (SHARED_OVERLAP: parts misread into
    one frame pass through each other; designed overlaps between a figure's colours are partial). Studio centres
    an import on its bounding box, so two imports centred that way only share an origin when their boxes span the
    same stretch of the scene (each colour of a whole figure): a small import centred on the same point (the
    wisps of a base) is not trusted there, and a join whose overlap cannot be measured (an open mesh) is refused.
    Overlap is measured on volume too (SHARED_OVERLAP of one member's interior deep inside the other frame's
    material): coincident solids meet at every surface sample but are one volume.
    The largest knit joins first; every remaining frame seeds its own cluster in turn.

    ``unplaced``: single objects with no saved offset, posed at their own origin. On real models that usually
    means "not placed", so they never seed a cluster and join only on the same evidence as any frame; the rest
    stay out (unanchored). ``scaled``: the scaled-offset pose of a single object with a non-unit scale, whose
    offset may be in source units; it replaces the raw pose only where it knits the scene clearly better (at
    least SHARED_KNIT, measurably no more than SHARED_OVERLAP inside, and more knit or less overlap than raw)."""
    from ..mesh.sdf import SDF
    framed = [g for g in groups if g.convention != "unanchored"] + list(unplaced)
    if len(framed) < 2:
        return groups
    zero = {g.members[0] for g in unplaced}
    posed, cav = {}, {}
    for g in framed:
        for o in g.members:
            posed[o] = Mesh.concatenate([m.copy().apply_transform(g.poses[o] @ c) for m, c in meshes[o]])
            cav[o] = [m.copy().apply_transform(g.poses[o] @ c) for m, c in (cutters or {}).get(o, [])]
    pairs = _material_pairs(posed, cav)
    fields, surf, core, deep, unsigned = {}, {}, {}, {}, set()

    def field(b):
        if b not in fields:
            fields[b] = _material_field(posed[b], cav[b])
        if not fields[b].closed:
            unsigned.add(b)
        return fields[b]

    def surface(a):
        if a not in surf:
            surf[a] = _surface_samples(posed[a], cav[a], 3000, a)
        return surf[a]

    def interior(a):                            # samples of a's material deeper than PARKED_DEPTH (its volume)
        f = field(a)
        if a not in core:
            lo, hi = posed[a].bounds
            pts = np.random.default_rng(a).uniform(lo, hi, (SAVED.shared_interior, 3))
            core[a] = pts[f(pts) < -SAVED.parked_depth][:3000]
        return core[a]

    def inside(a, b, samples=surface):          # which of a's samples lie deeper than PARKED_DEPTH in b (None: apart)
        lo = np.maximum(posed[a].bounds[0], posed[b].bounds[0])
        hi = np.minimum(posed[a].bounds[1], posed[b].bounds[1])
        if np.any(hi < lo):
            return None
        pts = samples(a)
        if not len(pts):
            return np.zeros(0, bool)
        f = field(b)
        if (a, b, samples) not in deep:
            deep[(a, b, samples)] = f(pts) < -SAVED.parked_depth
        return deep[(a, b, samples)]

    cutters_of, cut = {}, {}

    def cuts_into(a, b):                        # a's negative volumes reach deeper than PARKED_DEPTH into b
        if not cav[a]:
            return False
        if (a, b) not in cut:
            if a not in cutters_of:
                c = Mesh.concatenate(cav[a])
                cutters_of[a] = (c.bounds, SDF(c, voxel=max(0.25, float(c.extents.max()) / 150.0)),
                                 _surface_samples(c, None, 3000, a))
            (lo, hi), reach, walls = cutters_of[a]
            pts = surface(b)
            near = np.all((pts >= lo - SAVED.parked_depth) & (pts <= hi + SAVED.parked_depth), axis=1)
            if near.any() and not reach.closed:     # an open cutter's reach is unmeasurable: assume it cuts
                cut[(a, b)] = True
            elif near.any() and (reach(pts[near]) < -SAVED.parked_depth).any():
                cut[(a, b)] = True
            else:                               # a cutter wholly inside b meets none of b's faces: its own do
                lo, hi = posed[b].bounds
                walls = walls[np.all((walls >= lo) & (walls <= hi), axis=1)]
                cut[(a, b)] = bool(len(walls)) and (not field(b).closed
                                                    or bool((field(b)(walls) < -SAVED.parked_depth).any()))
        return cut[(a, b)]

    def overlap(a, others, samples=surface):    # share of a's samples deep inside the other frame's material
        hits = [h for h in (inside(a, b, samples) for b in others) if h is not None]
        return float(np.logical_or.reduce(hits).mean()) if hits and len(hits[0]) else 0.0
    comps = lambda ids: _count_components(ids, pairs)

    def fit(o, P):                              # how a single object posed at P knits with every other frame
        m = Mesh.concatenate([x.copy().apply_transform(P @ c) for x, c in meshes[o]])
        cv = [x.copy().apply_transform(P @ c) for x, c in (cutters or {}).get(o, [])]
        rest = [b for b in posed if b != o and b not in zero]
        lo, hi = m.bounds[0] - SAVED.contact_tol, m.bounds[1] + SAVED.contact_tol
        near = [b for b in rest if np.all(posed[b].bounds[1] >= lo) and np.all(posed[b].bounds[0] <= hi)]
        touch = {p for p in _material_pairs({o: m, **{b: posed[b] for b in near}},
                                            {o: cv, **{b: cav[b] for b in near}}) if o in p}
        apart = {p for p in pairs if o not in p}
        knit = _count_components(rest, apart) + 1 - _count_components(rest + [o], apart | touch)
        own, pts = _material_field(m, cv), _surface_samples(m, cv, 3000, o)
        # surface and volume, both ways, as the join measures them: coincident solids put no surface sample
        # inside each other
        vol = np.random.default_rng(o).uniform(m.bounds[0], m.bounds[1], (SAVED.shared_interior, 3))
        vol = vol[own(vol) < -SAVED.parked_depth][:3000]
        closed, worst = own.closed, 0.0
        hits = [np.zeros(len(pts), bool), np.zeros(len(vol), bool)]
        for b in near:
            closed = closed and field(b).closed
            hits[0] |= field(b)(pts) < -SAVED.parked_depth
            if len(vol):
                hits[1] |= field(b)(vol) < -SAVED.parked_depth
            for theirs in (surface(b), interior(b)):
                worst = max(worst, float((own(theirs) < -SAVED.parked_depth).mean()) if len(theirs) else 0.0)
        worst = max([worst] + [float(h.mean()) for h in hits if len(h)])
        return {"knit": knit, "worst_overlap": round(worst, 3), "measurable": bool(closed)}, m, cv, touch
    raw_single, tried = {}, []
    for k, g in enumerate(framed):              # a single scaled object: its raw or its scaled-offset pose
        o = g.members[0]
        if g.size > 1 or o not in (scaled or {}):
            continue
        (raw, *_), (alt, m, cv, touch) = fit(o, g.poses[o]), fit(o, scaled[o])
        ok = lambda f: f["knit"] >= SAVED.shared_knit and f["worst_overlap"] <= SAVED.shared_overlap and f["measurable"]
        take = ok(alt) and (not ok(raw) or (-alt["knit"], alt["worst_overlap"]) < (-raw["knit"], raw["worst_overlap"]))
        tried.append({"member": o, "raw": raw, "scaled": alt, "pose": "scaled" if take else "raw"})
        if take:                                # kept only if it joins: otherwise the raw single stays
            raw_single[o] = g
            framed[k] = RigidGroup([o], {o: scaled[o]}, g.convention, dict(g.evidence, single_pose="scaled"))
            posed[o], cav[o] = m, cv
            pairs = {p for p in pairs if o not in p} | touch
            for cache in (fields, surf, core):
                cache.pop(o, None)
    if tried:
        report["single_pose"] = tried

    def box(ids):
        lo = np.min([posed[o].bounds[0] for o in ids], axis=0)
        hi = np.max([posed[o].bounds[1] for o in ids], axis=0)
        return (lo + hi) / 2, hi - lo

    def same_box(g, frames):
        # Studio centres an import on its bounding box: on an axis where two imports are centred so, their origins
        # are their box centres, which coincide in the scene only when the boxes span the same stretch of it.
        # Each import of the growing frame is checked on its own (their union need not be centred).
        cg, eg = box(g.members)
        for f in frames:
            cf, ef = box(f.members)
            at_g, at_f = np.abs(cg) <= SAVED.shared_centred * eg, np.abs(cf) <= SAVED.shared_centred * ef
            span = np.minimum(eg, ef) / np.maximum(np.maximum(eg, ef), 1e-9)
            if np.any(span[at_g & at_f] < SAVED.shared_span):
                return False
            # an import Studio centred on every axis has its origin at its own box centre: another import meets it
            # there by coincidence (a file's pieces laid out around their own centre) unless it is centred there too
            # (each colour of one figure); one piece of another file placed off that centre proves nothing. An
            # object with no offset is centred however it was placed: ``parked`` judges it instead
            if at_f.all() != at_g.all() and not any(o in zero for o in g.members + f.members):
                return False
        return True

    def parked(g, f):
        # an object with no saved offset sits at its own origin, centred on its own box as Studio centres an import:
        # where that centre is also the centre of another import and the two reach into each other, it was parked on
        # that import's spot (a body's stripe on the spot of its legs, both centred on one point), not placed in its
        # scene. Either may be the one with no offset, and only that pair's own overlap counts; as for objects parked
        # together, a pair that merely meets there (a ring and its insert) is a real frame
        if not any(o in zero for o in g.members + f.members):
            return False
        if float(np.linalg.norm(box(f.members)[0] - box(g.members)[0])) > SAVED.parked_spot_mm:
            return False
        return max([overlap(a, f.members, s) for a in g.members for s in (surface, interior)]
                   + [overlap(b, g.members, s) for b in f.members for s in (surface, interior)]) > SAVED.parked_overlap

    volume = lambda g: sum(abs(float(posed[o].volume)) for o in g.members)
    pool, out, clusters, log_reg = sorted(framed, key=lambda g: (-g.size, -volume(g))), [], [], []
    while pool:                                 # every cluster of frames, largest base first
        base = next((g for g in pool if g.members[0] not in zero), None)
        if base is None:                        # objects with no offset left: they stay unanchored
            break
        pool.remove(base)
        joined, taken, log = list(base.members), [base], []
        while True:
            best = None
            for g in pool:
                knit = comps(joined) + comps(g.members) - comps(joined + g.members)
                if knit < SAVED.shared_knit or (best is not None and knit <= best[1]) or not same_box(g, taken):
                    continue
                unsigned.clear()
                worst = max([overlap(a, joined, s) for a in g.members for s in (surface, interior)]
                            + [overlap(b, g.members, s) for b in joined for s in (surface, interior)])
                if worst > SAVED.shared_overlap or unsigned:           # an unmeasurable overlap is not ruled out
                    continue
                # either way round: an object with no offset taken flush may be parked on the new import's spot
                if worst > SAVED.parked_overlap and any(parked(g, t) for t in taken):
                    continue
                # one body subtracts all its cutters from all its solids: a negative volume of one import that
                # reaches into another's material would cut it once they are joined, so they stay apart
                if any(cuts_into(a, b) or cuts_into(b, a) for a in g.members for b in joined):
                    continue
                best = (g, knit, worst)
            if best is None:
                break
            g, knit, worst = best
            log.append({"members": list(g.members), "knit": knit, "worst_overlap": round(worst, 3)})
            joined += g.members
            taken.append(g)
            pool.remove(g)
        if not log:
            out.append(raw_single.get(base.members[0], base))
            continue
        poses = {o: P for t in taken for o, P in t.poses.items()}
        registered = _register_imports([t.members for t in taken], posed, cav, poses, fields, surface)
        ev = dict(base.evidence, shared_frame=log)
        if any(o in zero for t in taken for o in t.members):   # a weaker tie than a saved offset: see _source_unit
            ev["zero_joined"] = sorted(o for t in taken for o in t.members if o in zero)
        out.append(RigidGroup(sorted(joined), poses, base.convention, ev))
        if registered:
            log_reg.append({"base": list(base.members), "registration": registered})
        clusters.append({"base": list(base.members), "joined": log})
    if not clusters:
        return groups
    out = sorted(out, key=lambda g: -g.size)
    out, tried = _register_free(out, posed, cav, surface)
    report["shared_frame"] = clusters
    if log_reg:
        report["import_registration"] = log_reg
    if tried:
        report["import_registration_free"] = tried
    return out + [g for g in groups if g.convention == "unanchored"]


def _volume_within(m: Mesh, others: list, cavities: Optional[list] = None, n: int = 600) -> Optional[float]:
    """The share of a mesh's volume (sampled in its box) that lies inside the material of any of ``others``: its
    solid less its own cavities (``cavities``, one list per other), so an insert seated in a socket made by a
    negative volume is not inside it. Ray parity needs closed meshes: None when the mesh, another it meets or one
    of that one's cavities is open (no volume can be measured)."""
    from ..mesh.inside import inside_tester
    from ..mesh.sdf import _watertight
    rng = np.random.default_rng(0)
    lo, hi = m.bounds
    cavities = cavities or [[] for _ in others]
    near = [k for k, o in enumerate(others) if np.all(o.bounds[0] <= hi) and np.all(o.bounds[1] >= lo)]
    if not all(_watertight(x) for x in [m] + [y for k in near for y in [others[k]] + list(cavities[k])]):
        return None
    pts = lo + rng.random((4 * n, 3)) * (hi - lo)
    pts = pts[inside_tester(m).contains(pts)][:n]
    if not len(pts):
        return 0.0
    hit = np.zeros(len(pts), bool)
    for k in near:
        inside = inside_tester(others[k]).contains(pts)
        for c in cavities[k]:
            inside &= ~inside_tester(c).contains(pts)
        hit |= inside
    return float(hit.mean())


def _rotation(A: np.ndarray) -> np.ndarray:
    """The rotation of a 3x3 transform without its scale: the orthogonal factor of its polar decomposition."""
    U, _, Vt = np.linalg.svd(A)
    return U @ Vt


def _register_loose(groups: list, meshes: dict, cutters: Optional[dict], report: dict) -> list:
    """An object with no saved offset in a scene whose imports joined one frame is an import of its own (a cloud
    exported as one file, centred on its own box), turned like the scene's: it joins that frame where it seats
    snugly, by the same translation search as an import that did not join (``_register_import`` with ``free``).
    The frame is the largest one joined from several imports (a source-offset unit, however large, is not one).
    Only an object turned as the frame's members are is tried (its rotation, scale aside: the scale stays in its
    pose). Every object is searched before any seat is taken: the one seating the most snug area joins first, and
    the others are searched again against it, so two objects fit for one seat do not race in object order.
    Returns the groups."""
    framed = [g for g in groups if "shared_frame" in g.evidence]
    main = max(framed, key=lambda g: g.size) if framed else None
    if main is None:
        return groups
    turn = _rotation(main.poses[main.members[0]][:3, :3])
    loose = [g for g in groups if g.convention == "unanchored"
             and float(np.abs(_rotation(g.poses[g.members[0]][:3, :3]) - turn).max()) <= SAVED.same_turn]
    if not loose:
        return groups

    def pose_of(o, g):
        return (Mesh.concatenate([m.copy().apply_transform(g.poses[o] @ c) for m, c in meshes[o]]),
                [m.copy().apply_transform(g.poses[o] @ c) for m, c in (cutters or {}).get(o, [])])
    posed, cav = {}, {}
    for o in main.members:
        posed[o], cav[o] = pose_of(o, main)
    box = np.vstack([posed[k].bounds for k in main.members])
    lo, hi = box.min(0), box.max(0)
    for g in loose:
        posed[g.members[0]], cav[g.members[0]] = pose_of(g.members[0], g)
    rest, joined, found, fields = list(main.members), [], {}, {}

    def search(o):
        # with no offset its place is anywhere on the frame: searched, per axis, over every shift that brings its
        # box to the box of the frame and the objects that joined before it (half of its own, plus the band; in
        # whole grid steps, so the frame's centre stays a grid point), around the frame's centre, against all of
        # them (a seat one took is not offered again; a seat on one that joined beyond the frame is)
        c = (lo + hi) / 2
        grown = np.vstack([posed[k].bounds for k in rest])
        half = np.maximum(grown.max(0) - c, c - grown.min(0))
        reach = np.ceil((half + posed[o].extents / 2 + SAVED.reg_coarse[1]) / SAVED.reg_coarse[0]) * SAVED.reg_coarse[0]
        shift, fit = _register_import([o], rest, posed, cav, free=True, reach=reach,
                                      centre=c - posed[o].bounds.mean(0), fields=fields)
        if shift is not None:
            # surfaces that coincide seat snugly with nothing "inside": a copy laid over a part already there (two
            # alike objects, one seat) is told by its volume, most of it in the rest's material. An open mesh's
            # volume is unmeasurable: it is told by its surface instead, most of it snug on the rest's (a split model's
            # cloud, open, seats 12 % of its surface)
            within = _volume_within(posed[o].copy().apply_translation(shift), [posed[k] for k in rest],
                                    [cav[k] for k in rest])
            fit["volume_within"] = None if within is None else round(within, 3)
            if (fit["snug"] if within is None else within) > SAVED.loose_within:
                shift = None
        return shift, fit
    pending = [g.members[0] for g in loose]
    while pending:
        # every object searched against one rest shares its fields; one is searched again only once it has grown
        for o in pending:
            if found.get(o, (None,))[0] != len(rest):
                found[o] = (len(rest), *search(o))
        fits = [o for o in pending if found[o][1] is not None]
        if not fits:
            break
        o = max(fits, key=lambda k: found[k][2]["snug"] * found[k][2]["kept_mm2"])
        shift = found[o][1]
        g = next(g for g in loose if g.members[0] == o)
        P = g.poses[o].copy()
        P[:3, 3] += shift
        joined.append((o, P))
        posed[o] = posed[o].copy().apply_translation(shift)
        cav[o] = [c.copy().apply_translation(shift) for c in cav[o]]
        rest.append(o)
        pending.remove(o)
        fields.clear()                          # the rest has grown: its fields are built again
    done = {o for o, _ in joined}
    report["import_registration_loose"] = [{"members": [g.members[0]], "joined": g.members[0] in done,
                                            **found[g.members[0]][2]} for g in loose]
    if not joined:
        return groups
    poses = {**main.poses, **dict(joined)}
    shared = main.evidence["shared_frame"] + [{"members": [o], "registered": "loose"} for o, _ in joined]
    grown = RigidGroup(sorted(main.members + [o for o, _ in joined]), poses, main.convention,
                       dict(main.evidence, shared_frame=shared))
    return [grown if g is main else g for g in groups if not (g.convention == "unanchored" and g.members[0] in done)]


def _register_free(frames: list, posed: dict, cav: dict, surface=None) -> tuple:
    """Imports of one scene that did not join the largest frame by their offsets (Studio centred each on its own
    box, so an offset can be tens of mm off: a split model's blue lights) join it where they seat snugly, by translation
    only: over REG_FREE_SNUG of the import's surface snug at one clearly best, sharp place with nothing inside
    (``_register_import`` with ``free``). Only a frame of several members is tried, and only once a joined frame
    shows the scene's imports share orientation. ``posed`` and ``cav`` are updated in place; ``surface(o)`` gives a
    member's cached surface samples. Returns the frames
    and what was tried, for the report."""
    main, tried, keep = frames[0], [], []
    if "shared_frame" not in main.evidence:
        return frames, tried
    for g in frames[1:]:
        if g.size < 2:
            keep.append(g)
            continue
        shift, fit = _register_import(g.members, main.members, posed, cav, samples=surface, free=True)
        tried.append({"members": list(g.members), "joined": shift is not None, **fit})
        if shift is None:
            keep.append(g)
            continue
        poses = dict(main.poses)
        for o in g.members:
            poses[o] = g.poses[o].copy()
            poses[o][:3, 3] += shift
            posed[o] = posed[o].copy().apply_translation(shift)
            cav[o] = [c.copy().apply_translation(shift) for c in cav[o]]
        # a frame itself joined from several imports keeps its boundaries: its base import and each import it
        # joined are entries of their own, so the joined-frame audit still checks them against each other
        nested = g.evidence.get("shared_frame") or []
        base = sorted(set(g.members) - {o for j in nested for o in j["members"]})
        joins = main.evidence["shared_frame"] + [{"members": m, "registered": "free"}
                                                 for m in [base] + [list(j["members"]) for j in nested] if m]
        ev = dict(main.evidence, shared_frame=joins)
        zero = sorted(set(main.evidence.get("zero_joined", [])) | set(g.evidence.get("zero_joined", [])))
        if zero:                                    # a weak join stays marked in the frame it was registered into
            ev["zero_joined"] = zero
        main = RigidGroup(sorted(main.members + g.members), poses, main.convention, ev)
    return sorted([main] + keep, key=lambda g: -g.size), tried


def _register_imports(imports: list, posed: dict, cav: dict, poses: dict, fields: Optional[dict] = None,
                      surface=None) -> list:
    """Seat the imports of one joined frame against each other by translation. Studio centres every import on its
    own bounding box, so imports of one scene share an origin only when their boxes share a centre: a joined import
    may sit off by a translation (a split model's colours, tens of mm), while one already in place peaks at no shift. Each
    round, every import not yet in place is searched against all the others; the one that gains most moves, and
    the next round sees it there. ``posed``, ``cav`` and ``poses`` are updated in place; ``fields`` caches each
    member's material field where it was first built (the join checks build most of them), and ``surface(o)``
    gives a member's surface samples where it was first posed (the join checks' cache). Returns the moves and
    measurements, for the report."""
    out, fixed, fields, moved, built = [], set(), {} if fields is None else fields, {}, {}

    def near(pts, rest):
        """Snug and deep shares of ``pts`` against the rest's members where they are, from each member's own field
        (voxels up to 1/150 of its size, so snug is within REG_NEAR)."""
        lo, hi = pts.min(0) - SAVED.reg_coarse[1], pts.max(0) + SAVED.reg_coarse[1]
        close = [b for b in rest if not (np.any(posed[b].bounds[1] < lo) or np.any(posed[b].bounds[0] > hi))]
        if not close:
            return 0.0, 0.0
        d = np.full(len(pts), np.inf)
        for b in close:
            if b not in fields:
                fields[b] = _material_field(posed[b], cav[b])
                built[b] = moved.get(b, np.zeros(3))
            d = np.minimum(d, fields[b](pts - (moved.get(b, np.zeros(3)) - built.get(b, np.zeros(3)))))
        return float((np.abs(d) < SAVED.reg_near).mean()), float((d < -1.0).mean())

    def samples(o):
        pts = surface(o) if surface else _surface_samples(posed[o], cav[o], SAVED.reg_samples, o)
        return pts + moved.get(o, np.zeros(3))
    for _ in range(len(imports)):
        found = []
        for k, members in enumerate(imports):
            if k in fixed:
                continue
            rest = [o for m in imports if m is not members for o in m]
            shift, fit = _register_import(members, rest, posed, cav, near, samples)
            if fit.get("seated"):
                fixed.add(k)
            elif shift is not None:
                found.append(((fit["snug"] - fit["snug_unshifted"]) * fit["area_mm2"], k, shift, fit))   # mm2 gained
        if not found:
            break
        # the move that gains the most snug contact; two imports seating each other gain alike, and the smaller
        # one moves (the body, and a base, keep their place)
        most = max(g for g, *_ in found)
        _, k, shift, fit = min((x for x in found if x[0] >= 0.9 * most), key=lambda x: x[3]["area_mm2"])
        fixed.add(k)
        for o in imports[k]:
            moved[o] = moved.get(o, np.zeros(3)) + shift
            poses[o] = poses[o].copy()
            poses[o][:3, 3] += shift
            posed[o] = posed[o].copy().apply_translation(shift)
            cav[o] = [c.copy().apply_translation(shift) for c in cav[o]]
        out.append({"members": list(imports[k]), **fit})
    return out


def _register_import(members: list, rest: list, posed: dict, cav: dict, near=None, samples=None,
                     free: bool = False, reach=None, centre=None, fields: Optional[dict] = None) -> tuple:
    """The translation that seats one import snugly against the rest of its frame, or None to keep its place
    (``_register_imports``). Imports of one scene share orientation, so only translation is searched: the snug
    share of its surface (within a band of the rest) less REG_DEEP times the share deep inside the rest, on a coarse
    grid of a coarse field, then a fine one around the best. ``near(points, rest)``, when given, measures the place
    it is at (snug and deep shares) from each member's own field, so an import already in place costs no field of
    the whole rest. ``free``: an import that did not join by its offsets (``_register_free``); it is searched
    further (REG_FREE_RANGE) and must seat at least REG_FREE_SNUG of its surface at one clearly best place.
    ``reach`` and ``centre``: an object with no saved place (``_register_loose``) is searched this far (mm, one
    number or one per axis) around this shift instead, and its arbitrary start pose is no reference: it need not
    move or improve on it. ``fields``, when given, keeps the rest's fields for the next search against the same
    rest. Returns (shift or None, the measurements)."""
    from ..mesh.sdf import SDF
    rng = np.random.default_rng(0)
    if samples is None:
        samples = lambda o: _surface_samples(posed[o], cav[o], SAVED.reg_samples, o)

    def surviving(o):                                   # the share of a member's surface its own cavities leave
        if not cav[o]:
            return 1.0
        from ..mesh.inside import inside_tester
        from .rigid import area_samples
        pts = area_samples(posed[o], 1000, seed=o)
        keep = np.ones(len(pts), bool)
        for c in cav[o]:
            keep &= ~inside_tester(c).contains(pts)
        return float(keep.mean())
    # each member sampled in proportion to its surface, so shares of the samples are shares of the import's surface.
    # A free import's snug share becomes mm² (REG_FREE_AREA), so there the surface is the one it keeps: outside its
    # own cavities and, for an object of several positive volumes, on their union (a face buried in, or duplicated
    # by, another of its volumes is no surface): the samples, and the area they stand for, are of that
    areas = {o: float(posed[o].area) for o in members}
    pools, surface = {}, dict(areas)
    from .graph import _pieces
    for o in members:
        if free and len(_pieces(posed[o])[0]) > 1:
            pools[o], share = _union_samples(posed[o], cav[o], SAVED.reg_samples, o)
        else:
            pools[o], share = samples(o), (surviving(o) if free else 1.0)
        surface[o] = areas[o] * share
    want = {o: SAVED.reg_samples * a / max(sum(surface.values()), 1e-9) for o, a in surface.items()}
    scale = min([1.0] + [len(pools[o]) / want[o] for o in members if want[o] > 0 and len(pools[o])])
    S = np.vstack([pools[o][rng.permutation(len(pools[o]))[:max(1, int(round(want[o] * scale)))]] for o in members])
    S = S[rng.permutation(len(S))]
    # the reach may differ per axis (an object with no saved place is searched over the frame's own box)
    limit = np.asarray(reach if reach is not None else (SAVED.reg_free_range if free else SAVED.reg_range), float)
    origin = np.zeros(3) if centre is None else np.asarray(centre, float)
    inside_limit = lambda shifts: shifts[np.all(np.abs(shifts - origin) <= limit + 1e-9, axis=1)]

    def measure(field, shifts, band, pts=None):
        pts = S if pts is None else pts
        shifts = np.asarray(shifts, float)
        d = field((pts[None] + shifts[:, None]).reshape(-1, 3)).reshape(len(shifts), len(pts))
        return (np.abs(d) < band).mean(1), (d < -max(1.0, band)).mean(1)

    def search(field, shifts, band, pts, voxel):
        # a shift whose sample centre lies further from the rest's surface than every sample's reach (plus the band
        # and a read error of REG_PRUNE voxels) scores without reading its samples: none is snug, and either none
        # (outside) or all (deep inside) are deep. A small object searched over a large frame is mostly such shifts
        weigh = np.array([[1.0], [SAVED.reg_deep]])
        shifts = np.asarray(shifts, float)
        c = pts.mean(0)
        r = float(np.linalg.norm(pts - c, axis=1).max()) + SAVED.reg_prune * voxel
        dc = field(c + shifts)
        out = np.where(dc < -(r + max(1.0, band)), -SAVED.reg_deep, 0.0)
        todo = np.flatnonzero(np.abs(dc) <= r + max(1.0, band))
        if len(todo):
            out[todo] = np.concatenate([np.subtract(*measure(field, shifts[todo[k:k + 256]], band, pts) * weigh)
                                        for k in range(0, len(todo), 256)])
        return out

    def grid(centre, reach, step):                      # ``reach`` one number, or one per axis
        g = [np.arange(-r, r + 1e-9, step) for r in np.broadcast_to(np.asarray(reach, float), (3,))]
        return centre + np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
    area, rest_area = sum(areas.values()), sum(float(posed[o].area) for o in rest)
    seated = lambda at, inside: at * area >= SAVED.reg_seated * min(area, rest_area) and inside <= SAVED.reg_inside
    if near is not None and not free:
        at0, in0 = near(S, rest)
        if seated(at0, in0):
            return None, {"snug_unshifted": round(float(at0), 4), "inside_unshifted": round(float(in0), 4),
                          "area_mm2": round(area), "seated": True}
    ref = Mesh.concatenate([posed[o] for o in rest])
    hollow = [c for o in rest for c in cav[o]]
    size = float(ref.extents.max())

    def material(voxel, read=lambda f: f, built=None):  # the rest's solids less their own cavities (sockets open)
        if built is None and voxel is not None and fields is not None:
            built = fields.get((tuple(rest), voxel))
        built = built or [SDF(ref, voxel=voxel)] + ([SDF(Mesh.concatenate(hollow), voxel=voxel)] if hollow else [])
        if voxel is not None and fields is not None:
            fields[(tuple(rest), voxel)] = built
        solid = read(built[0])
        if not hollow:
            return solid, built
        cut = read(built[1])
        return (lambda q: np.maximum(solid(q), -cut(q))), built
    cvox, fvox = max(1.0, size / 150.0), max(0.4, size / 400.0)
    coarse, coarse_sdf = material(cvox, _nearest_voxel)   # the coarse band is 2.2 mm: a coarse
                                                                            # field serves
    few = S[:SAVED.reg_free_coarse_samples if free else SAVED.reg_coarse_samples]   # already shuffled: the coarse grid needs
                                                                        # no more (a free search spans more shifts)
    # a free import spans more shifts: first a grid twice as coarse (band likewise), its peaks refined below. An
    # object searched around the frame's centre (no saved place at all) keeps the usual grid: twice as coarse, a
    # narrow place (a cloud that runs through the rock it sits on everywhere but there) falls between its points
    step, band = (2 * SAVED.reg_coarse[0], 2 * SAVED.reg_coarse[1]) if free and centre is None else SAVED.reg_coarse
    shifts = grid(origin, limit, step)
    lo, hi = S.min(0), S.max(0)                         # shifts that leave its box clear of the rest's touch nothing
    shifts = shifts[np.all((lo + shifts <= ref.bounds[1] + band) & (hi + shifts >= ref.bounds[0] - band), axis=1)]
    if not len(shifts):
        return None, {"area_mm2": round(area)}
    score = search(coarse, shifts, band, few, cvox)
    best = shifts[int(np.argmax(score))]
    fit = {"area_mm2": round(area)}
    if free:
        # the strongest few peaks, each refined on the usual coarse grid: the best must stand out. A peak is a local
        # maximum of the grid (no neighbour scores higher), so two sockets two grid steps apart are two peaks while
        # the slope of one is none
        from scipy.spatial import cKDTree
        apart = SAVED.reg_free_neighbour * step
        nb = cKDTree(shifts).query_ball_point(shifts, apart)
        peaks, order = [], np.argsort(-score)
        for i in order:
            if len(peaks) == SAVED.reg_free_peaks:
                break
            if score[i] >= max(score[j] for j in nb[i]) and all(
                    np.linalg.norm(shifts[i] - shifts[j]) > apart for j in peaks):
                peaks.append(i)
        refined = []
        for i in peaks:
            near_shifts = inside_limit(grid(shifts[i], step, SAVED.reg_coarse[0]))
            sc = search(coarse, near_shifts, SAVED.reg_coarse[1], few, cvox)
            refined.append(near_shifts[int(np.argmax(sc))])
        kept = sum(surface.values())                    # the surface the samples stand for
        fit["kept_mm2"] = round(kept)
        # each peak read on the coarse field interpolated, in twice the fine band: a place that seats too little
        # there seats less on the fine field, which (the costly part) is then never built
        smooth, _ = material(None, built=coarse_sdf)
        rough = max([float(measure(smooth, grid(t, SAVED.reg_coarse[0] / 2, SAVED.reg_fine[0]), 2 * SAVED.reg_fine[1], few)[0].max())
                     for t in refined], default=0.0)
        fit["coarse_snug"] = round(rough, 4)
        if rough * kept < SAVED.reg_free_area and rough < SAVED.reg_free_snug:
            return None, fit
        # each peak is judged on the fine field: a coarse band of 2.2 mm is wider than a small import's own
        # features, and a large one that touches the rest only in places (a cloud on a rock) seats a small share
        field, _ = material(fvox)
        judged = []
        for t in refined:
            # around each peak on the coarse grid's few samples first, then on the full sample within a fine step of
            # the best of those (the full sample at every shift around every peak is most of a free search's cost)
            near_shifts = inside_limit(grid(t, SAVED.reg_coarse[0], SAVED.reg_fine[0]))
            t = near_shifts[int(np.argmax(search(field, near_shifts, SAVED.reg_fine[1], few, fvox)))]
            near_shifts = inside_limit(grid(t, SAVED.reg_fine[0], SAVED.reg_fine[0]))
            sc = search(field, near_shifts, SAVED.reg_fine[1], S, fvox)
            judged.append((float(sc.max()), near_shifts[int(np.argmax(sc))]))
        top, best = max(judged, key=lambda x: x[0])
        # another place is one more than two coarse steps away, or than the peaks' own neighbourhood where that is
        # nearer (the 4 mm grid's 7 mm): two peaks kept apart there are two places, and both count
        runner = max([sc for sc, t in judged if np.linalg.norm(t - best) > min(apart, 2 * SAVED.reg_coarse[0])],
                     default=-np.inf)
        (snug,), _ = measure(field, [best], SAVED.reg_fine[1])
        fit.update({"peak_snug": round(float(snug), 4), "runner_up": round(runner / max(top, 1e-9), 3)})
        if top <= 0 or snug * kept < SAVED.reg_free_area and snug < SAVED.reg_free_snug or runner > SAVED.reg_free_distinct * top:
            return None, fit                            # no place, or no clearly best one: left to the search
    else:
        field, _ = material(fvox)
    (at0,), (in0,) = measure(field, [np.zeros(3)], SAVED.reg_fine[1])
    fit.update({"snug_unshifted": round(float(at0), 4), "inside_unshifted": round(float(in0), 4)})
    if not free and seated(at0, in0):
        return None, {**fit, "seated": True}
    shifts = inside_limit(grid(best, SAVED.reg_coarse[0], SAVED.reg_fine[0]))
    best = shifts[int(np.argmax(search(field, shifts, SAVED.reg_fine[1], S, fvox)))]
    (at,), (inside,) = measure(field, [best], SAVED.reg_fine[1])
    around = measure(field, best + np.vstack([np.eye(3), -np.eye(3)]) * 2.0, SAVED.reg_fine[1])[0]
    fit.update({"shift_mm": np.round(best, 2).tolist(), "snug": round(float(at), 4),
                "inside": round(float(inside), 4), "snug_2mm_off": round(float(around.max()), 4)})
    placed = centre is None                             # a saved place to move from and to improve on
    take = ((not placed or np.linalg.norm(best) >= SAVED.reg_fine[0] and at >= SAVED.reg_gain * at0) and inside <= SAVED.reg_inside
            and around.max() <= SAVED.reg_sharp * at and (not free or at >= SAVED.reg_free_snug or at * kept >= SAVED.reg_free_area))
    return (best if take else None), fit


def _union_samples(m: Mesh, cavities: Optional[list], sample: int, seed: int) -> tuple:
    """(surface samples, the share of the surface they keep) of an object's material boundary: its faces outside its
    own cavities and on the outer boundary of the union of its positive volumes (``graph._unburied``: a face inside,
    or duplicating, another of its volumes is not boundary)."""
    from .graph import _unburied
    from .rigid import area_samples
    pts, faces = area_samples(m, sample, seed=seed, return_faces=True)
    keep, _ = _unburied(m, pts, faces)
    if cavities:
        from ..mesh.inside import inside_tester
        for c in cavities:
            keep[keep] = ~inside_tester(c).contains(pts[keep])
    return pts[keep], float(keep.mean()) if len(keep) else 0.0


def _nearest_voxel(field):
    """A signed-distance field read at the nearest voxel instead of interpolated (several times faster; within half a
    voxel), with the distance to the grid box added beyond it."""
    shape = np.array(field.field.shape) - 1

    def read(points):
        p = np.asarray(points, np.float32).reshape(-1, 3)
        idx = np.rint((p - field.lo) / field.voxel).astype(np.int32)
        if idx.min() >= 0 and (idx.max(0) <= shape).all():
            return field.field[idx[:, 0], idx[:, 1], idx[:, 2]]
        beyond = np.linalg.norm(np.maximum(0, np.maximum(field.lo - p, p - field.hi)), axis=1)
        idx = np.clip(idx, 0, shape)
        vals = field.field[idx[:, 0], idx[:, 1], idx[:, 2]]
        return np.where(beyond > 0, np.maximum(vals, 0) + beyond, vals)
    return read


def _material_points(meshes: dict[int, Mesh], cavities: Optional[dict], n: int = 6000) -> dict:
    """Each member's material samples: its solid faces outside its own cavities plus its cavity walls (each
    cavity's surface inside its solid and inside no other cavity)."""
    from ..mesh.inside import inside_tester
    from .rigid import area_samples
    cavities = cavities or {}
    pts = {}
    for o, m in meshes.items():
        p = area_samples(m, n, seed=o)
        cav = cavities.get(o) or []
        if cav:
            keep = np.ones(len(p), bool)
            for c in cav:
                keep &= ~inside_tester(c).contains(p)
            walls = []
            for i, c in enumerate(cav):
                w = area_samples(c, max(500, n // 5), seed=o + 1)
                w = w[inside_tester(m).contains(w)]
                for j, d in enumerate(cav):      # inside another cavity it is open space, not a wall
                    if j != i and len(w):
                        w = w[~inside_tester(d).contains(w)]
                walls.append(w)
            p = np.vstack([p[keep]] + walls)
        pts[o] = p
    return pts


def _material_pairs(meshes: dict[int, Mesh], cavities: Optional[dict], n: int = 6000) -> set:
    """The pairs of members whose material touches within CONTACT_TOL (``_material_touch``)."""
    cavities = cavities or {}
    pts = _material_points(meshes, cavities, n)
    trees = {o: cKDTree(p) for o, p in pts.items()}
    ids = list(meshes)
    out = set()
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            lo = np.maximum(meshes[a].bounds[0], meshes[b].bounds[0]) - SAVED.contact_tol
            hi = np.minimum(meshes[a].bounds[1], meshes[b].bounds[1]) + SAVED.contact_tol
            if np.all(hi >= lo) and _material_touch(a, b, meshes, cavities, pts, trees):
                out.add((a, b))
    return out


def _count_components(ids, pairs) -> int:
    sets = DisjointSets(ids)
    for a, b in pairs:
        if a in sets.parent and b in sets.parent:
            sets.union(a, b)
    return len({sets.find(o) for o in ids})


def _material_components(meshes: dict[int, Mesh], cavities: Optional[dict], n: int = 6000) -> int:
    """How many pieces the members form, judged on material: each member's solid faces outside its own cavities
    plus its cavity walls (each cavity's surface inside its solid), touching within CONTACT_TOL."""
    return _count_components(list(meshes), _material_pairs(meshes, cavities, n))


def _material_touch(a, b, meshes, cavities, pts, trees) -> bool:
    """Material samples of either member within CONTACT_TOL of the other's, or - when the larger member's
    samples are too sparse for a small patch - the smaller member's samples within CONTACT_TOL of the larger
    member's true material boundary (``contact.touches_material``: shell faces and cavity walls)."""
    from .contact import touches_material
    if (np.isfinite(trees[b].query(pts[a], distance_upper_bound=SAVED.contact_tol)[0]).any()
            or np.isfinite(trees[a].query(pts[b], distance_upper_bound=SAVED.contact_tol)[0]).any()):
        return True
    small, large = (a, b) if float(meshes[a].area) <= float(meshes[b].area) else (b, a)
    return touches_material(pts[small], meshes[large], cavities.get(large) or [], SAVED.contact_tol)


def _material_field(m: Mesh, cavities: Optional[list] = None):
    """A member's material as a signed distance: its solid minus its own cavities."""
    from ..mesh.sdf import SDF
    v = max(0.25, float(m.extents.max()) / 150.0)
    solid = SDF(m, voxel=v)
    if not cavities:
        return solid
    cut = SDF(Mesh.concatenate(cavities), voxel=v)
    field = lambda q: np.maximum(solid(q), -cut(q))
    field.closed = solid.closed and cut.closed          # an open mesh's field is unsigned: no overlap is measurable
    return field


def _surface_samples(m: Mesh, cavities: Optional[list], sample: int, seed: int) -> np.ndarray:
    """Surface samples of a member, without the faces its own cavities remove."""
    from .rigid import area_samples
    pts = area_samples(m, sample, seed=seed)
    if cavities:
        from ..mesh.inside import inside_tester
        keep = np.ones(len(pts), bool)
        for c in cavities:
            keep &= ~inside_tester(c).contains(pts)
        pts = pts[keep]
    return pts


def _deep_overlap(meshes: dict[int, Mesh], cavities: Optional[dict] = None, sample: int = 3000) -> float:
    """The largest share of one member's surface lying deeper than PARKED_DEPTH inside another member's material
    (its solid minus its own cavities): parts parked on one spot run through each other; parts made to fit
    together - an insert in a socket modelled as a negative volume included - only meet."""
    cavities = cavities or {}
    fields = {o: _material_field(m, cavities.get(o)) for o, m in meshes.items()}
    worst = 0.0
    for a, ma in meshes.items():
        pts = _surface_samples(ma, cavities.get(a), sample, a)
        for b in meshes:
            if b != a:
                worst = max(worst, float((fields[b](pts) < -SAVED.parked_depth).mean()))
    return worst
#                      (a parked part is wholly inside; a designed inset - a pupil in an eye - is only partly)


def _buried(posed: dict[int, Mesh], cavities: Optional[dict] = None, sample: int = 1500) -> set[int]:
    """Members whose surface lies (almost) wholly inside a larger member's material (its cavities - negative
    volumes - excluded: a connector seated in its bore is not parked)."""
    from ..mesh.inside import inside_tester
    from .rigid import area_samples
    out = set()
    ids = sorted(posed, key=lambda o: abs(float(posed[o].volume)))
    pts = {}
    # one larger member burying it is enough, so each larger member tests every smaller one not yet buried: its
    # inside tester is built once and only one is held at a time
    for i, big in enumerate(ids):
        lo, hi = posed[big].bounds
        tester = None
        for small in ids[:i]:
            if small in out:
                continue
            if small not in pts:
                pts[small] = area_samples(posed[small], sample, seed=small)
            p = pts[small]
            box = np.all((p >= lo) & (p <= hi), axis=1)
            if box.mean() < SAVED.buried:
                continue
            inside = np.zeros(len(p), bool)
            tester = tester or inside_tester(posed[big], cell=2.0)
            inside[box] = tester.contains(p[box])
            for cav in (cavities or {}).get(big, []):
                cb = np.all((p >= cav.bounds[0]) & (p <= cav.bounds[1]), axis=1) & inside
                if cb.any():
                    inside[cb] &= ~inside_tester(cav).contains(p[cb])
            if inside.mean() >= SAVED.buried:
                out.add(small)
    return out


def _touching_clusters(posed: list[Mesh], tol: float = None) -> list[tuple[int, ...]]:
    """Indices of parts grouped by physical contact (within ``tol``)."""
    tol = SAVED.contact_tol if tol is None else tol
    from .rigid import area_samples
    n = len(posed)
    sets = DisjointSets(range(n))
    from ..mesh.distance import SurfaceDistance
    surf = [SurfaceDistance(m) for m in posed]
    samples = [np.vstack([area_samples(m, 2000, seed=k), m.vertices]) for k, m in enumerate(posed)]
    for i in range(n):
        for j in range(i + 1, n):
            lo = np.maximum(posed[i].bounds[0], posed[j].bounds[0]) - tol
            hi = np.minimum(posed[i].bounds[1], posed[j].bounds[1]) + tol
            if np.any(hi < lo):
                continue
            # exact distance to the other surface, both ways: a large part's samples can miss a small patch
            touch = False
            for a, b in ((i, j), (j, i)):
                q = samples[a][np.all((samples[a] >= lo) & (samples[a] <= hi), axis=1)]
                if len(q) and float(surf[b](q).min()) <= tol:
                    touch = True
                    break
            if touch:
                sets.union(i, j)
    return [tuple(v) for v in sets.groups(range(n)).values()]


def _stretch(A: np.ndarray) -> np.ndarray:
    """The as-printed shape of a build transform without its plate rotation: the symmetric factor of the polar
    decomposition A = U P (per-axis scale in the object's own frame is kept). A mirroring transform keeps its
    handedness (point reflection of P: a mirrored copy, orientation left to placement)."""
    _, sv, vt = np.linalg.svd(A)
    P = vt.T @ np.diag(sv) @ vt
    return -P if np.linalg.det(A) < 0 else P


def loose_groups(project, meshes: dict[int, list[tuple[Mesh, np.ndarray]]]) -> tuple[list[RigidGroup], dict]:
    """No usable saved arrangement: every object is its own rigid group (its parts keep their relative placement).

    Orientation: the mesh-local frame, which is where Studio keeps a part's modelling orientation (print
    rotations live in the instance transform). Scale: as printed - from the saved assembly view when present,
    else the build transform's own stretch (per-axis scale kept, plate rotation removed). Position: unknown,
    solved by placement.
    """
    first = {}
    for v in project.volumes:
        if v.is_model and v.object_id not in first:
            first[v.object_id] = v
    groups, report = [], {"objects": len(meshes), "scales": {}, "split_objects": {}}
    for oid in meshes:
        if oid in project.saved_assembly:
            A = project.saved_assembly[oid][0][:3, :3].copy()
        else:
            A = _stretch(first[oid].build_matrix[:3, :3])
        P = np.eye(4)
        P[:3, :3] = A
        report["scales"][oid] = round(_scale(A), 5)
        clusters = _touching_clusters([m.copy().apply_transform(P @ c) for m, c in meshes[oid]])
        if len(clusters) == 1:
            groups.append(RigidGroup([oid], {oid: P}, "loose"))
        else:                       # parts that do not touch are separate prints laid out together on the plate
            report["split_objects"][oid] = [list(c) for c in clusters]
            for c in clusters:
                groups.append(RigidGroup([oid], {oid: P}, "loose", {"parts": list(c)}))
    distinct = sorted(set(report["scales"].values()))
    report["mixed_scales"] = len(distinct) > 1
    report["usable"] = len(groups) > 1
    return groups, report
