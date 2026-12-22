"""Kit plates: an object whose one mesh holds several parts laid out apart on the build plate, each to be printed
and then assembled (a car kit's 'Plate 1 - Black.STL': its body, two wheels and two axles in one file). The engine
places objects, so each part of such a plate is made an object of its own before any stage reads the project."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .contact import compact_piece
from .params import group

SAVED = group("saved")


def _clusters(boxes: list, gap: float) -> list[list[int]]:
    """Indices of ``boxes`` [(lo, hi)] grouped where boxes come within ``gap`` of each other, transitively."""
    owner = list(range(len(boxes)))

    def root(i):
        while owner[i] != i:
            owner[i] = owner[owner[i]]
            i = owner[i]
        return i
    for i, (lo, hi) in enumerate(boxes):
        for j in range(i + 1, len(boxes)):
            if np.all(lo - gap <= boxes[j][1]) and np.all(boxes[j][0] - gap <= hi):
                owner[root(i)] = root(j)
    out: dict = {}
    for i in range(len(boxes)):
        out.setdefault(root(i), []).append(i)
    return list(out.values())


def _open(mesh) -> bool:
    """A mesh with an edge only one triangle uses: a sheet with a rim, not a shell. A shell with a few edges three
    triangles share (designer meshes often have them: a kit's car body, 3 among 930,000) is closed all the same."""
    m = mesh.merged()
    e = np.sort(np.vstack([m.faces[:, [0, 1]], m.faces[:, [1, 2]], m.faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    return bool(np.any(counts == 1))


def plate_parts(v) -> list | None:
    """The parts of volume ``v``'s mesh when it is a kit plate, as lists of face indices, else None. A plate's
    pieces (``graph._pieces``: shells, those welded at a vertex or an edge apart), none of them open (``_open``),
    fall into two or more clusters whose boxes, in the printed pose (build and component matrices), stay more than PLATE_GAP_MM apart,
    and every cluster rests on the bed (its lowest point within PLATE_BED_MM of the object's). Pieces whose boxes
    meet stay one part: a print-in-place chain's links interlock, a hub sits inside its tyre, an eye on a face.
    Every face is in one part: a scrap too small to be a piece goes with the nearest."""
    from .graph import _pieces
    pieces, owner = _pieces(v.mesh)
    if len(pieces) < 2 or any(_open(p) for p in pieces):   # open sheets may be surfaces of one model
        return None
    M = v.build_matrix @ v.component_matrix
    boxes = []
    for p in pieces:
        w = p.vertices @ M[:3, :3].T + M[:3, 3]
        boxes.append((w.min(axis=0), w.max(axis=0)))
    clusters = _clusters(boxes, SAVED.plate_gap_mm)
    if len(clusters) < 2:
        return None
    bed = min(lo[2] for lo, _ in boxes)
    if any(min(boxes[i][0][2] for i in c) - bed > SAVED.plate_bed_mm for c in clusters):
        return None
    clusters.sort(key=lambda c: (round(float(min(boxes[i][0][1] for i in c)), 3),
                                 round(float(min(boxes[i][0][0] for i in c)), 3)))
    # scraps ``_pieces`` drops (pieces of under four faces: a stray triangle) go with the part whose box is nearest
    # their centre, so the split loses no triangle
    owner = np.asarray(owner).copy()
    stray = np.flatnonzero(owner < 0)
    if len(stray):
        centre = v.mesh.vertices[v.mesh.faces[stray]].mean(axis=1) @ M[:3, :3].T + M[:3, 3]
        lo = np.array([np.min([boxes[i][0] for i in c], axis=0) for c in clusters])
        hi = np.array([np.max([boxes[i][1] for i in c], axis=0) for c in clusters])
        gap = np.linalg.norm(np.maximum(0, np.maximum(lo[None] - centre[:, None], centre[:, None] - hi[None])), axis=2)
        owner[stray] = [clusters[k][0] for k in gap.argmin(axis=1)]
    return [np.flatnonzero(np.isin(owner, c)) for c in clusters]


def split_plates(project, log=None) -> dict:
    """Make each part of every kit plate (``plate_parts``) an object of its own, in place: a new object id above
    every id in use, named after its plate with its number on it (front to back, then left to right), carrying no
    saved place (a plate's layout is the printer's, not the model's) and its own mesh (``own_mesh``: the preview
    writes it as a mesh of its own, each triangle keeping its painting through ``plate_faces``). Only an object
    with one volume, a model part, is looked at. Returns {plate object id: [its parts' ids]}."""
    by_object: dict = {}
    for v in project.volumes:
        by_object.setdefault(v.object_id, []).append(v)
    used = {v.object_id for v in project.volumes} | {v.part_id for v in project.volumes}
    fresh = max(used, default=0) + 1
    out, volumes = {}, []
    for v in project.volumes:
        parts = plate_parts(v) if len(by_object[v.object_id]) == 1 and v.is_model else None
        if parts is None:
            volumes.append(v)
            continue
        ids = []
        for k, faces in enumerate(parts, 1):
            ids.append(fresh)
            volumes.append(replace(v, object_id=fresh, part_id=fresh, name=f"{v.name} #{k}",
                                   object_name=f"{v.object_name} #{k}", source_offset=None, own_mesh=True,
                                   plate_faces=(v.member, v.part_id, faces),
                                   mesh=compact_piece(v.mesh.vertices, v.mesh.faces[faces])))
            fresh += 1
        out[v.object_id] = ids
        (project.saved_assembly or {}).pop(v.object_id, None)
        (getattr(project, "cut_info", None) or {}).pop(v.object_id, None)
    if out:
        project.volumes = volumes
        if log:
            log("kit plates split into parts: " + "; ".join(f"{o}: {len(ids)} parts {ids}" for o, ids in out.items()))
    return out
