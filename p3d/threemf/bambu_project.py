"""Bambu Studio project model: every volume with its provenance, frames and print role.

Frames (row-vector 3MF math converted to 4x4 column-vector matrices):
  mesh-local  -- vertices as stored in 3D/Objects/*.model
  object      -- component transform (Bambu volume matrix) applied
  plate/world -- build-item transform applied
  source      -- the original imported file frame, recovered as mesh-local + source_offset (hypothesis 'offset')
                 or volume_matrix * mesh-local + source_offset (hypothesis 'matrix'). Which one is right is an
                 empirical question answered by the assembly solver, not assumed here.
"""

from __future__ import annotations

import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from ..fsutil import source_record
from ..mesh.io import transform_from_3mf
from ..mesh.model import Mesh
from .fastmesh import check_unit, read_member_meshes

CORE = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
PROD = "http://schemas.microsoft.com/3dmanufacturing/production/2015/06"
ROOT_MEMBER = "3D/3dmodel.model"
MODIFIER_SUBTYPES = {"support_blocker", "support_enforcer", "modifier_part", "negative_part"}


@dataclass
class Volume:
    object_id: int
    part_id: int
    name: str
    object_name: str
    subtype: str
    extruder: int
    member: str
    component_matrix: np.ndarray
    volume_matrix: np.ndarray
    build_matrix: np.ndarray
    source_offset: Optional[np.ndarray]
    plate: Optional[int]
    object_settings: dict = field(default_factory=dict)
    part_settings: dict = field(default_factory=dict)     # the part's own metadata (overrides object settings)
    mesh: Optional[Mesh] = None
    instance: int = 0               # build item index for objects printed more than once
    own_mesh: bool = False          # a part split from a kit plate (assembly.plates): its mesh is in no member
    # ... and where its triangles came from: (member, resource object id, face indices in that resource), so the
    # preview keeps each triangle's painting
    plate_faces: Optional[tuple] = None

    @property
    def is_model(self) -> bool:
        return self.subtype not in MODIFIER_SUBTYPES

    @property
    def label(self) -> str:
        return f"{self.object_id}:{self.name}"

    def world_mesh(self) -> Mesh:
        return self.mesh.copy().apply_transform(self.build_matrix @ self.component_matrix)

    def source_mesh(self, hypothesis: str = "offset") -> Mesh:
        if self.source_offset is None:
            raise ValueError(f"{self.label}: no source offset recorded")
        m = self.mesh.copy()
        if hypothesis == "matrix":
            m.apply_transform(self.volume_matrix)
        return m.apply_translation(self.source_offset)


def _member(el, default: str) -> str:
    """The model member an item or component's object lives in: its production p:path, else ``default``."""
    return posixpath.normpath((el.get(f"{{{PROD}}}path") or default).lstrip("/"))


def _member_objects(z: zipfile.ZipFile, member: str, ids: set[int]) -> list:
    """The objects ``ids`` of a model member, their mesh bodies left empty: streamed, because a member can hold
    tens of MB of vertices (see fastmesh) and only the objects' kind and components are needed here."""
    found, stack = [], []
    with z.open(member) as f:
        for event, el in ET.iterparse(f, events=("start", "end")):
            if event == "start":
                if not stack and el.get("unit", "millimeter") != "millimeter":   # as check_unit, for its components
                    raise ValueError(f"unsupported layout: {member} is in unit {el.get('unit')!r}; "
                                     "only millimetre models are read")
                stack.append(el)
                continue
            stack.pop()
            if el.tag in (f"{{{CORE}}}vertex", f"{{{CORE}}}triangle"):
                stack[-1].remove(el)
            elif el.tag == f"{{{CORE}}}object" and stack and stack[-1].tag == f"{{{CORE}}}resources":
                stack[-1].remove(el)
                if int(el.get("id")) in ids:
                    found.append(el)
    return found


def _meta(node) -> dict:
    return {m.get("key"): m.get("value") for m in node.findall("metadata") if m.get("key")}


def _matrix16(text: Optional[str]) -> np.ndarray:
    if not text:
        return np.eye(4)
    v = np.array([float(x) for x in text.split()])
    return v.reshape(4, 4) if len(v) == 16 else np.eye(4)


class BambuProject:
    def __init__(self, path: str, load_meshes: bool = True, include_modifiers: bool = False):
        self.path = Path(path)
        self.record = source_record(path)
        self.volumes: list[Volume] = []
        self.settings: dict = {}
        self.plates: dict[int, list[int]] = {}
        # Studio's saved assembly view: object_id -> (4x4 instance transform, offset vector)
        self.saved_assembly: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        # further printed copies (a build item repeated for the same object): same meshes, other transforms
        self.extra_instances: list[Volume] = []
        # Studio's cut record: object_id -> {"cut_id", "connector_parts": part ids that are cut connectors}
        self.cut_info: dict[int, dict] = {}
        # plate of each printed copy: (object_id, instance_id) -> plate id
        self.instance_plate: dict[tuple[int, int], int] = {}
        with zipfile.ZipFile(self.path) as z:
            names = set(z.namelist())
            main = z.read("3D/3dmodel.model")
            check_unit(main, "3D/3dmodel.model")
            root = ET.fromstring(main)
            del main
            ms = ET.fromstring(z.read("Metadata/model_settings.config")) if "Metadata/model_settings.config" in names else None
            if "Metadata/project_settings.config" in names:
                import json
                try:
                    self.settings = json.loads(z.read("Metadata/project_settings.config"))
                except ValueError:
                    self.settings = {}
            obj_meta, part_meta = {}, {}
            if ms is not None:
                for o in ms.findall("object"):
                    obj_meta[int(o.get("id"))] = _meta(o)
                    for p in o.findall("part"):
                        part_meta[(int(o.get("id")), int(p.get("id")))] = (p.get("subtype", "normal_part"), _meta(p))
                for item in ms.iter("assemble_item"):
                    try:
                        off = np.array([float(x) for x in (item.get("offset") or "0 0 0").split()])
                        self.saved_assembly[int(item.get("object_id"))] = (transform_from_3mf(item.get("transform")), off)
                    except (TypeError, ValueError):
                        continue
                for pl in ms.findall("plate"):
                    pid = int(_meta(pl).get("plater_id", 0))
                    self.plates[pid] = []
                    for i in pl.findall("model_instance"):
                        im = _meta(i)
                        oid = int(im.get("object_id"))
                        self.plates[pid].append(oid)
                        self.instance_plate[(oid, int(im.get("instance_id") or 0))] = pid
            plate_of = {oid: pid for (oid, iid), pid in sorted(self.instance_plate.items(), key=lambda kv: -kv[0][1])}
            # build items keyed by (member, object id): a production-extension item's p:path names the member
            # that holds its object, and ids are only unique within a member
            build: dict[tuple[str, int], list[np.ndarray]] = {}
            for item in root.find(f"{{{CORE}}}build"):
                build.setdefault((_member(item, ROOT_MEMBER), int(item.get("objectid"))), []).append(
                    transform_from_3mf(item.get("transform")))
            objects = [(ROOT_MEMBER, obj) for obj in root.find(f"{{{CORE}}}resources").findall(f"{{{CORE}}}object")]
            for other in sorted({m for m, _ in build} - {ROOT_MEMBER}):
                ids = {oid for m, oid in build if m == other}
                objects += [(other, obj) for obj in _member_objects(z, other, ids)]
            # an object elsewhere whose id a root object on the plate has gets a free one: ids name objects
            # downstream (root objects come first, so their ids are all taken by then)
            taken: set[int] = set()
            wanted: dict[str, list[Volume]] = {}
            object_order, parts_of, builds = [], {}, []
            for obj_member, obj in objects:
                oid = int(obj.get("id"))
                comps = obj.find(f"{{{CORE}}}components")
                if comps is None:
                    if obj.find(f"{{{CORE}}}mesh") is None or (obj_member, oid) not in build:
                        continue                    # a mesh that components use, not an object on the plate
                    # a plain 3MF's printed object: its own mesh, one volume of itself
                    comps = ET.fromstring(f'<components xmlns="{CORE}"><component objectid="{oid}"/></components>')
                placed = build.get((obj_member, oid)) or [np.eye(4)]
                at_root = obj_member == ROOT_MEMBER
                if at_root:                         # Studio's settings and cut record number the root's objects
                    object_order.append(oid)
                    parts_of[oid] = [int(c.get("objectid")) for c in comps.findall(f"{{{CORE}}}component")]
                    vid = oid
                    taken.add(oid)
                else:
                    vid = oid if oid not in taken else max(taken) + 1
                    taken.add(vid)
                om = obj_meta.get(oid, {}) if at_root else {}
                for comp in comps.findall(f"{{{CORE}}}component"):
                    pid = int(comp.get("objectid"))
                    member = _member(comp, obj_member)
                    subtype, pm = part_meta.get((oid, pid), ("normal_part", {})) if at_root else ("normal_part", {})
                    if subtype in MODIFIER_SUBTYPES and not include_modifiers:
                        continue
                    offs = [pm.get(f"source_offset_{a}") for a in "xyz"]
                    vol = Volume(
                        object_id=vid, part_id=pid, name=pm.get("name", f"part{pid}"),
                        object_name=om.get("name", f"object{oid}"), subtype=subtype,
                        extruder=int(pm.get("extruder") or om.get("extruder") or 1), member=member,
                        component_matrix=transform_from_3mf(comp.get("transform")),
                        volume_matrix=_matrix16(pm.get("matrix")),
                        build_matrix=placed[0],
                        source_offset=np.array([float(x) for x in offs]) if all(offs) else None,
                        plate=plate_of.get(oid) if at_root else None, object_settings=om, part_settings=pm)
                    self.volumes.append(vol)
                    builds.append(placed)
                    wanted.setdefault(member, []).append(vol)
            if load_meshes:
                for member, vols in wanted.items():
                    nested: set = set()
                    meshes = read_member_meshes(z, member, nested)
                    for v in vols:
                        if v.part_id not in meshes:
                            why = ("is made of components itself (nested components are not supported)"
                                   if v.part_id in nested else "is not a mesh object there")
                            raise ValueError(f"unsupported layout: object {v.object_id}'s component {v.part_id} in "
                                             f"{member} {why}")
                        v.mesh = meshes[v.part_id]
                    del meshes
            import dataclasses
            for v, placed in zip(self.volumes, builds):
                for k, T in enumerate(placed[1:], start=1):
                    self.extra_instances.append(dataclasses.replace(
                        v, build_matrix=T, instance=k, plate=self.instance_plate.get((v.object_id, k), v.plate)))
            if "Metadata/cut_information.xml" in names:
                self._read_cut_info(ET.fromstring(z.read("Metadata/cut_information.xml")), object_order, parts_of)

    def _read_cut_info(self, root, object_order: list[int], parts_of: dict[int, list[int]]) -> None:
        """Studio numbers the cut record's objects 1.. in model-resource order; a connector's ``volume_id`` is
        the index of the part within its object."""
        for node in root.findall("object"):
            try:
                oid = object_order[int(node.get("id")) - 1]
            except (TypeError, ValueError, IndexError):
                continue
            cut = node.find("cut_id")
            parts = parts_of.get(oid, [])
            conn = set()
            for c in node.iter("connector"):
                try:
                    conn.add(parts[int(c.get("volume_id"))])
                except (TypeError, ValueError, IndexError):
                    continue
            self.cut_info[oid] = {"cut_id": None if cut is None else cut.get("id"), "connector_parts": conn}

    def without_modifiers(self) -> "BambuProject":
        """This project as ``BambuProject(path)`` reads it (no modifier volumes), sharing its volumes and meshes:
        a project read with ``include_modifiers`` need not be read again."""
        import copy
        out = copy.copy(self)
        out.volumes = [v for v in self.volumes if v.subtype not in MODIFIER_SUBTYPES]
        out.extra_instances = [v for v in self.extra_instances if v.subtype not in MODIFIER_SUBTYPES]
        return out

    def printed_volumes(self) -> list[Volume]:
        """Every printed copy: the volumes plus further build instances of the same objects."""
        return self.volumes + self.extra_instances

    def filament(self, extruder: int) -> dict:
        s = self.settings
        i = extruder - 1
        pick = lambda k: (s.get(k) or [None] * (i + 1))[i] if isinstance(s.get(k), list) and i < len(s.get(k)) else None  # noqa: E731
        return {"extruder": extruder, "colour": pick("filament_colour"), "type": pick("filament_type"),
                "profile": pick("filament_settings_id")}

    def summary(self) -> list[dict]:
        return [{"label": v.label, "object_name": v.object_name, "subtype": v.subtype, "plate": v.plate,
                 "extruder": v.extruder, "colour": self.filament(v.extruder)["colour"],
                 "faces": None if v.mesh is None else int(len(v.mesh.faces)),
                 "source_offset": None if v.source_offset is None else v.source_offset.round(3).tolist(),
                 "volume_matrix_is_identity": bool(np.allclose(v.volume_matrix[:3, :3], np.eye(3), atol=1e-5))}
                for v in self.printed_volumes()]
