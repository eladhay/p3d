"""Build a Bambu Studio project 3MF entirely in-engine: geometry, orientation, plates, filaments, settings.

The slicer is only asked to turn the finished project into G-code (``p3d slice``); every preparation
decision is made and recorded here. The layout mirrors what Bambu Studio 02.08.02.61 itself writes and
reads (``src/libslic3r/Format/bbs_3mf.cpp``):

* ``3D/3dmodel.model`` holds one ``type="model"`` object per printed object whose ``<component>`` elements
  point into ``3D/Objects/object_N.model`` (3MF production extension); the build item carries the
  object's position on its plate.
* ``Metadata/model_settings.config`` names every part, its filament slot (``extruder``), subtype and
  per-object/per-part setting overrides, and lists which object sits on which plate.
* ``Metadata/project_settings.config`` is the complete, flattened printer + process + filament
  configuration, taken from an accepted template project and changed only by declared overrides.
* The ``Application`` metadata starts with ``BambuStudio-``: Studio only honours the settings and the
  plate list of a 3MF carrying that tag, and never re-arranges such a project when slicing from the CLI.

Plate N lives at a world offset Studio derives from the bed size (``PartPlateList::compute_origin``):
columns = ceil-ish sqrt(plate count), stride = 1.2 x printable width/depth, later rows at negative Y.

Frames (4x4 column-vector matrices): mesh vertices are stored exactly as read from the source file;
``component = centre_on_bed @ object_rotation @ part_transform``; ``build = plate_origin + position``.
Rotations are degrees about the fixed X, then Y, then Z axes (R = Rz @ Ry @ Rx).

Nothing here repairs a mesh, silently moves an object to another plate, or invents a setting. Hard
problems stop the build before anything is written; the source files are never modified.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union
from xml.sax.saxutils import escape, quoteattr

import numpy as np

from ..fsutil import sha256_bytes, source_record
from ..mesh.io import Part, load_parts
from ..mesh.model import Mesh
from ..verify.bedcontact import bed_contact
from .commit import commit_new, temp_beside
from .numbers import matrix16, number_unsigned_zero as _fmt, transform12

SUBTYPES = ("normal_part", "negative_part", "modifier_part", "support_blocker", "support_enforcer")
SOLID_SUBTYPES = ("normal_part",)
PLATE_GAP = 1.0 / 5.0          # LOGICAL_PART_PLATE_GAP in Studio's PartPlate.cpp
MAX_PLATES = 36                # MAX_PLATE_COUNT
DEFAULT_SPACING_MM = 6.0
CORE = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
PROD = "http://schemas.microsoft.com/3dmanufacturing/production/2015/06"
BAMBU_NS = "http://schemas.bambulab.com/package/2021"
MODEL_REL = "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"
HEX_COLOUR = re.compile(r"^#[0-9A-Fa-f]{6}([0-9A-Fa-f]{2})?$")


class BuildError(ValueError):
    """The job cannot be built as specified. ``problems`` lists every reason found, not just the first."""

    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


# -- geometry helpers -----------------------------------------------------------------------
def rotation(deg) -> np.ndarray:
    rx, ry, rz = np.deg2rad([float(a) for a in (deg or (0, 0, 0))])
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    X = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    m = np.eye(4)
    m[:3, :3] = Z @ Y @ X
    return m


def translation(v) -> np.ndarray:
    m = np.eye(4)
    m[: len(v), 3] = [float(x) for x in v]
    return m


def _apply(m: np.ndarray, vertices: np.ndarray) -> np.ndarray:
    return vertices @ m[:3, :3].T + m[:3, 3]


def parse_points(values) -> np.ndarray:
    """Studio point lists: ["0x0", "350x0", ...] or "0x0,350x0,..." -> (n, 2) array."""
    if isinstance(values, str):
        values = [v for v in values.split(",") if v.strip()]
    pts = []
    for v in values or []:
        a, b = str(v).lower().split("x")
        pts.append((float(a), float(b)))
    return np.array(pts, dtype=float).reshape(-1, 2)


@dataclass(frozen=True)
class Rect:
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def w(self) -> float:
        return self.x1 - self.x0

    @property
    def d(self) -> float:
        return self.y1 - self.y0

    def inside(self, outer: "Rect", eps: float = 1e-6) -> bool:
        return (self.x0 >= outer.x0 - eps and self.y0 >= outer.y0 - eps
                and self.x1 <= outer.x1 + eps and self.y1 <= outer.y1 + eps)

    def overlaps(self, other: "Rect", gap: float = 0.0) -> bool:
        return (self.x0 < other.x1 + gap - 1e-9 and other.x0 < self.x1 + gap - 1e-9
                and self.y0 < other.y1 + gap - 1e-9 and other.y0 < self.y1 + gap - 1e-9)

    def as_list(self) -> list[float]:
        return [round(v, 4) for v in (self.x0, self.y0, self.x1, self.y1)]


def _rect_of(points: np.ndarray) -> Rect:
    lo, hi = points.min(axis=0), points.max(axis=0)
    return Rect(float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))


def plate_columns(count: int) -> int:
    """Studio's compute_colum_count."""
    value = float(np.sqrt(np.float32(count)))
    rounded = float(np.floor(value + 0.5))
    return int(rounded + 1 if value > rounded else rounded)


def plate_origin(index0: int, plate_count: int, width: int, depth: int) -> np.ndarray:
    cols = max(plate_columns(plate_count), 1)
    row, col = divmod(index0, cols)
    return np.array([col * width * (1.0 + PLATE_GAP), -row * depth * (1.0 + PLATE_GAP), 0.0])


# -- settings template ----------------------------------------------------------------------
@dataclass
class SettingsTemplate:
    settings: dict
    application: Optional[str]
    source: dict

    @property
    def filament_count(self) -> int:
        return len(self.settings.get("filament_colour") or [])

    @property
    def bed(self) -> Rect:
        return _rect_of(parse_points(self.settings["printable_area"]))

    @property
    def plate_size(self) -> tuple[int, int]:
        pts = parse_points(self.settings["printable_area"])
        # Studio: (int)(printable_area[2] - printable_area[0])
        return int(pts[2, 0] - pts[0, 0]), int(pts[2, 1] - pts[0, 1])

    @property
    def printable_height(self) -> float:
        return float(self.settings.get("printable_height") or 0.0)

    def excluded(self) -> list[Rect]:
        pts = parse_points(self.settings.get("bed_exclude_area") or [])
        if len(pts) < 3:
            return []
        rect = _rect_of(pts)
        return [rect] if rect.w > 0 and rect.d > 0 else []

    def extruder_areas(self) -> list[Rect]:
        areas = []
        for group in self.settings.get("extruder_printable_area") or []:
            try:
                pts = parse_points(group)
            except ValueError:
                continue
            if len(pts) >= 3:
                areas.append(_rect_of(pts))
        return areas

    def common_area(self) -> Optional[Rect]:
        """Bounding rectangle reachable by every nozzle, when the printer defines per-nozzle areas."""
        areas = self.extruder_areas()
        if len(areas) < 2:
            return None
        r = Rect(max(a.x0 for a in areas), max(a.y0 for a in areas), min(a.x1 for a in areas), min(a.y1 for a in areas))
        return r if r.w > 0 and r.d > 0 else None


def load_settings(source: Union[str, os.PathLike]) -> SettingsTemplate:
    """Read a flattened Bambu configuration from a project/.gcode.3mf or a project_settings JSON file."""
    path = Path(source)
    application = None
    if path.suffix.lower() == ".3mf":
        with zipfile.ZipFile(path) as z:
            names = set(z.namelist())
            if "Metadata/project_settings.config" not in names:
                raise BuildError([f"{path} has no Metadata/project_settings.config; use a project saved by Bambu Studio"])
            settings = json.loads(z.read("Metadata/project_settings.config"))
            if "3D/3dmodel.model" in names:
                head = z.read("3D/3dmodel.model")[:20000].decode("utf-8", "replace")
                m = re.search(r'<metadata name="Application">([^<]*)</metadata>', head)
                application = m.group(1).strip() if m else None
    else:
        settings = json.loads(path.read_text(encoding="utf-8"))
    problems = []
    if not isinstance(settings, dict):
        raise BuildError([f"{path}: settings are not a JSON object"])
    if len(parse_points(settings.get("printable_area") or [])) < 4:
        problems.append("settings lack printable_area (need the printer's flattened configuration)")
    if not settings.get("filament_colour"):
        problems.append("settings lack filament_colour (need the flattened filament configuration)")
    if problems:
        raise BuildError([f"{path}: {p}" for p in problems])
    return SettingsTemplate(settings, application, source_record(path))


def _setting_value(template_value, new, key: str, problems: list[str]):
    if isinstance(template_value, list):
        if not isinstance(new, list) or len(new) != len(template_value):
            problems.append(f"setting {key!r} is a list of {len(template_value)} values in the template; "
                            f"supply a list of the same length")
            return None
        return [_scalar(v) for v in new]
    if isinstance(new, (list, dict)):
        problems.append(f"setting {key!r} is a single value in the template")
        return None
    return _scalar(new)


def _scalar(v) -> str:
    if isinstance(v, bool):
        return "1" if v else "0"
    return str(v)


# the printer's bed as the template defines it: bed checks, placement, plate origins, nozzle-reach warnings and the
# round-trip all read these from the template, so an override would write a bed the parts were never checked on
BED_KEYS = ("printable_area", "printable_height", "bed_exclude_area", "extruder_printable_area")


def apply_overrides(tpl: SettingsTemplate, overrides: dict, colours: dict, problems: list[str]) -> tuple[dict, list[dict]]:
    settings = json.loads(json.dumps(tpl.settings))
    diff = []
    for key, new in (overrides or {}).items():
        if key in BED_KEYS:
            problems.append(f"setting {key!r} defines the printer's bed and cannot be overridden: use a settings "
                            "template for that printer instead")
            continue
        if key not in settings:
            problems.append(f"unknown setting {key!r}: not present in the template configuration")
            continue
        value = _setting_value(settings[key], new, key, problems)
        if value is not None and value != settings[key]:
            diff.append({"key": key, "before": settings[key], "after": value, "label": "declared override"})
            settings[key] = value
    for slot, colour in (colours or {}).items():
        try:
            i = int(slot) - 1
        except ValueError:
            problems.append(f"filament slot {slot!r} is not a number")
            continue
        if not 0 <= i < tpl.filament_count:
            problems.append(f"filament slot {slot} does not exist (template has {tpl.filament_count})")
        elif not HEX_COLOUR.match(str(colour)):
            problems.append(f"filament slot {slot}: colour {colour!r} is not #RRGGBB")
        elif settings["filament_colour"][i].upper() != str(colour).upper():
            before = list(settings["filament_colour"])
            settings["filament_colour"][i] = str(colour).upper()
            diff.append({"key": "filament_colour", "before": before, "after": list(settings["filament_colour"]),
                         "label": "declared filament colour"})
    return settings, diff


# -- job ------------------------------------------------------------------------------------
@dataclass
class PartSpec:
    name: str
    mesh: Mesh
    source: dict
    filament: int
    subtype: str
    transform: np.ndarray
    settings: dict = field(default_factory=dict)


@dataclass
class ObjectSpec:
    name: str
    plate: Union[int, str]
    rotate_deg: list
    position: Optional[list]
    settings: dict
    parts: list[PartSpec]
    # filled by the builder
    component: dict = field(default_factory=dict)       # part index -> 4x4
    footprint: Optional[Rect] = None                     # object frame, xy
    height: float = 0.0
    placed_plate: Optional[int] = None
    centre: Optional[np.ndarray] = None


def _load_mesh(path: Path, select: Optional[str], problems: list[str], label: str) -> Optional[tuple[Mesh, dict]]:
    if not path.is_file():
        problems.append(f"{label}: mesh file not found: {path}")
        return None
    try:
        parts = load_parts(path)
    except (OSError, ValueError, KeyError) as exc:
        problems.append(f"{label}: cannot read {path}: {exc}")
        return None
    if select is not None:
        parts = [p for p in parts if p.name == select]
        if not parts:
            problems.append(f"{label}: no part named {select!r} in {path}")
            return None
    if len(parts) != 1:
        problems.append(f"{label}: {path} holds {len(parts)} meshes ({', '.join(p.name for p in parts)}); "
                        "list each as its own part (use \"select\") so every colour region keeps its own filament")
        return None
    mesh = parts[0].mesh.merged()
    if not len(mesh.faces):
        problems.append(f"{label}: {path} has no triangles")
        return None
    return mesh, source_record(path)


def parse_job(job: dict, base_dir: Path, tpl: SettingsTemplate, problems: list[str]) -> list[ObjectSpec]:
    objects = []
    for oi, o in enumerate(job.get("objects") or [], start=1):
        oname = str(o.get("name") or f"object{oi}")
        plate = o.get("plate", 1)
        if plate != "auto" and not (isinstance(plate, int) and 1 <= plate <= MAX_PLATES):
            problems.append(f"object {oname!r}: plate must be 1..{MAX_PLATES} or \"auto\"")
            plate = 1
        pos = o.get("position_mm")
        if pos is not None and (not isinstance(pos, list) or len(pos) != 2):
            problems.append(f"object {oname!r}: position_mm must be [x, y] (object centre on the plate)")
            pos = None
        parts = []
        for pi, p in enumerate(o.get("parts") or [], start=1):
            label = f"object {oname!r} part {pi}"
            if "mesh" not in p:
                problems.append(f"{label}: missing \"mesh\"")
                continue
            subtype = p.get("subtype", "normal_part")
            if subtype not in SUBTYPES:
                problems.append(f"{label}: subtype {subtype!r} is not one of {', '.join(SUBTYPES)}")
                continue
            filament = p.get("filament", 1)
            if not isinstance(filament, int) or not 1 <= filament <= tpl.filament_count:
                problems.append(f"{label}: filament {filament!r} is not a slot of the template (1..{tpl.filament_count})")
                continue
            path = (base_dir / p["mesh"]).resolve() if not Path(p["mesh"]).is_absolute() else Path(p["mesh"])
            loaded = _load_mesh(path, p.get("select"), problems, label)
            if loaded is None:
                continue
            mesh, record = loaded
            transform = translation(p.get("translate_mm") or (0, 0, 0)) @ rotation(p.get("rotate_deg"))
            parts.append(PartSpec(str(p.get("name") or path.stem), mesh, record, filament, subtype, transform,
                                  dict(p.get("settings") or {})))
        if not parts:
            problems.append(f"object {oname!r}: no usable parts")
            continue
        if not any(p.subtype in SOLID_SUBTYPES for p in parts):
            problems.append(f"object {oname!r}: needs at least one normal_part")
            continue
        objects.append(ObjectSpec(oname, plate, list(o.get("rotate_deg") or [0, 0, 0]), pos,
                                  dict(o.get("settings") or {}), parts))
    if not objects and not problems:
        problems.append("the job lists no objects")
    return objects


def _check_local_settings(settings: dict, local: dict, label: str, problems: list[str]) -> dict:
    out = {}
    for key, value in local.items():
        if key not in settings:
            problems.append(f"{label}: unknown setting {key!r}")
        elif isinstance(settings[key], list) or isinstance(value, (list, dict)):
            problems.append(f"{label}: {key!r} is a list setting; per-object/per-part overrides take single values")
        else:
            out[key] = _scalar(value)
    return out


# -- placement ------------------------------------------------------------------------------
def _prepare_object(obj: ObjectSpec, tpl: SettingsTemplate, problems: list[str]) -> None:
    R = rotation(obj.rotate_deg)
    local = {i: R @ p.transform for i, p in enumerate(obj.parts)}
    solid = np.vstack([_apply(local[i], p.mesh.vertices) for i, p in enumerate(obj.parts) if p.subtype in SOLID_SUBTYPES])
    lo, hi = solid.min(axis=0), solid.max(axis=0)
    centre = translation([-(lo[0] + hi[0]) / 2.0, -(lo[1] + hi[1]) / 2.0, -lo[2]])
    obj.component = {i: centre @ m for i, m in local.items()}
    w, d = hi[0] - lo[0], hi[1] - lo[1]
    obj.footprint = Rect(-w / 2.0, -d / 2.0, w / 2.0, d / 2.0)
    obj.height = float(hi[2] - lo[2])
    bed = tpl.bed
    if tpl.printable_height and obj.height > tpl.printable_height + 1e-6:
        problems.append(f"object {obj.name!r}: {obj.height:.2f} mm tall in this orientation; printable height is "
                        f"{tpl.printable_height:.2f} mm")
    if w > bed.w + 1e-6 or d > bed.d + 1e-6:
        problems.append(f"object {obj.name!r}: footprint {w:.2f} x {d:.2f} mm does not fit the "
                        f"{bed.w:.0f} x {bed.d:.0f} mm printable area in this orientation")


def _at(obj: ObjectSpec, cx: float, cy: float) -> Rect:
    f = obj.footprint
    return Rect(cx + f.x0, cy + f.y0, cx + f.x1, cy + f.y1)


def _find_spot(obj: ObjectSpec, bed: Rect, occupied: list[Rect], spacing: float) -> Optional[tuple[float, float]]:
    """Bottom-left fill: try corners formed by the bed edge and the far edges of occupied rectangles."""
    w, d = obj.footprint.w, obj.footprint.d
    xs = sorted({bed.x0, *[r.x1 + spacing for r in occupied]})
    ys = sorted({bed.y0, *[r.y1 + spacing for r in occupied]})
    for y in ys:
        for x in xs:
            cand = Rect(x, y, x + w, y + d)
            if cand.inside(bed) and not any(cand.overlaps(r, spacing) for r in occupied):
                return x - obj.footprint.x0, y - obj.footprint.y0
    return None


def place(objects: list[ObjectSpec], tpl: SettingsTemplate, spacing: float, problems: list[str]) -> int:
    bed, blocked = tpl.bed, tpl.excluded()
    occupied: dict[int, list[Rect]] = {}
    for obj in objects:                           # explicit positions first; they are never moved
        if obj.position is None or obj.footprint is None:
            continue
        if obj.plate == "auto":
            problems.append(f"object {obj.name!r}: an explicit position needs an explicit plate")
            continue
        rect = _at(obj, *obj.position)
        clash = [r for r in occupied.get(obj.plate, []) + blocked if rect.overlaps(r, spacing)]
        if not rect.inside(bed):
            problems.append(f"object {obj.name!r}: at {obj.position} it leaves the printable area {bed.as_list()}")
        elif clash:
            problems.append(f"object {obj.name!r}: at {obj.position} it is closer than {spacing} mm to another "
                            "object or an excluded bed area")
        obj.placed_plate, obj.centre = obj.plate, np.array(obj.position, dtype=float)
        occupied.setdefault(obj.plate, []).append(rect)
    fixed_plates = set(occupied)
    # Prefer the region every nozzle reaches (dual-nozzle printers); fall back to the whole bed.
    regions = [r for r in (tpl.common_area(), bed) if r is not None]
    pending = [o for o in objects if o.position is None and o.footprint is not None]
    pending.sort(key=lambda o: -(o.footprint.w * o.footprint.d))
    auto_placed: dict[int, list[ObjectSpec]] = {}
    for obj in pending:
        candidates = [obj.plate] if obj.plate != "auto" else list(range(1, MAX_PLATES + 1))
        spot = None
        for plate in candidates:
            for region in regions:
                spot = _find_spot(obj, region, occupied.get(plate, []) + blocked, spacing)
                if spot is not None:
                    break
            if spot is not None:
                obj.placed_plate, obj.centre = plate, np.array(spot)
                occupied.setdefault(plate, []).append(_at(obj, *spot))
                auto_placed.setdefault(plate, []).append(obj)
                break
        else:
            where = f"plate {obj.plate}" if obj.plate != "auto" else "any plate"
            problems.append(f"object {obj.name!r}: no free {obj.footprint.w:.1f} x {obj.footprint.d:.1f} mm space "
                            f"left on {where}; it is not moved elsewhere automatically")
    for plate, group in auto_placed.items():
        # Like Studio's arrange, centre a packed group - only on plates with nothing pinned or excluded.
        if plate in fixed_plates or blocked:
            continue
        rects = [_at(o, *o.centre) for o in group]
        lo = np.array([min(r.x0 for r in rects), min(r.y0 for r in rects)])
        hi = np.array([max(r.x1 for r in rects), max(r.y1 for r in rects)])
        for region in regions:
            if Rect(*lo, *hi).inside(region):
                shift = np.array([(region.x0 + region.x1) / 2, (region.y0 + region.y1) / 2]) - (lo + hi) / 2
                for o in group:
                    o.centre = o.centre + shift
                break
    used =[o.placed_plate for o in objects if o.placed_plate]
    return max(used) if used else 1


# -- writing --------------------------------------------------------------------------------
def _model_header(title: str, application: str, sub: bool) -> str:
    now = _dt.date.today().isoformat()
    head = ('<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<model unit="millimeter" xml:lang="en-US" xmlns="{CORE}" xmlns:BambuStudio="{BAMBU_NS}" '
            f'xmlns:p="{PROD}" requiredextensions="p">\n'
            ' <metadata name="BambuStudio:3mfVersion">1</metadata>\n')
    if not sub:
        head += (f' <metadata name="Application">{escape(application)}</metadata>\n'
                 f' <metadata name="Title">{escape(title)}</metadata>\n'
                 f' <metadata name="CreationDate">{now}</metadata>\n'
                 f' <metadata name="ModificationDate">{now}</metadata>\n')
    return head


def _mesh_object_xml(object_id: int, mesh: Mesh) -> str:
    verts = "\n".join(f'     <vertex x="{_fmt(x)}" y="{_fmt(y)}" z="{_fmt(z)}"/>' for x, y, z in mesh.vertices)
    tris = "\n".join(f'     <triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in mesh.faces)
    return (f'  <object id="{object_id}" type="model">\n   <mesh>\n    <vertices>\n{verts}\n    </vertices>\n'
            f'    <triangles>\n{tris}\n    </triangles>\n   </mesh>\n  </object>\n')


def _uuid(seed: str) -> str:
    h = hashlib.sha256(seed.encode()).hexdigest()
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"


def _content_types() -> str:
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
            ' <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
            ' <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>\n'
            ' <Default Extension="png" ContentType="image/png"/>\n'
            ' <Default Extension="gcode" ContentType="text/x.gcode"/>\n'
            '</Types>')


def _rels(targets: list[str]) -> str:
    body = "".join(f' <Relationship Target="/{t}" Id="rel-{i}" Type="{MODEL_REL}"/>\n' for i, t in enumerate(targets, 1))
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
            f'{body}</Relationships>')


def _render(objects: list[ObjectSpec], plate_count: int, plate_names: list, tpl: SettingsTemplate,
            settings: dict, title: str, application: str) -> tuple[dict[str, str], list[dict]]:
    width, depth = tpl.plate_size
    members: dict[str, str] = {}
    comps_xml, build_xml, config_objects = [], [], []
    plates: dict[int, list[tuple[int, int]]] = {}
    layout = []
    next_id = 1
    for k, obj in enumerate(objects, start=1):
        member = f"3D/Objects/object_{k}.model"
        part_ids = list(range(next_id, next_id + len(obj.parts)))
        main_id = next_id + len(obj.parts)
        next_id = main_id + 1
        members[member] = (_model_header(title, application, sub=True) + " <resources>\n"
                           + "".join(_mesh_object_xml(pid, p.mesh) for pid, p in zip(part_ids, obj.parts))
                           + " </resources>\n <build/>\n</model>\n")
        comps = "".join(
            f'    <component p:path="/{member}" objectid="{pid}" p:UUID="{_uuid(f"{title}/{k}/{pid}")}" '
            f'transform="{transform12(obj.component[i], _fmt)}"/>\n'
            for i, pid in enumerate(part_ids))
        comps_xml.append(f'  <object id="{main_id}" p:UUID="{_uuid(f"{title}/{k}")}" type="model">\n'
                         f'   <components>\n{comps}   </components>\n  </object>\n')
        origin = plate_origin(obj.placed_plate - 1, plate_count, width, depth)
        build = translation([origin[0] + obj.centre[0], origin[1] + obj.centre[1], 0.0])
        build_xml.append(f'  <item objectid="{main_id}" p:UUID="{_uuid(f"{title}/item/{k}")}" '
                         f'transform="{transform12(build, _fmt)}" printable="1"/>\n')
        first_solid = next(p for p in obj.parts if p.subtype in SOLID_SUBTYPES)
        meta = [f'    <metadata key="name" value={quoteattr(obj.name)}/>\n',
                f'    <metadata key="extruder" value="{first_solid.filament}"/>\n']
        meta += [f'    <metadata key={quoteattr(k2)} value={quoteattr(v)}/>\n' for k2, v in obj.settings.items()]
        meta.append(f'    <metadata face_count="{sum(len(p.mesh.faces) for p in obj.parts)}"/>\n')
        parts_xml = []
        for i, (pid, p) in enumerate(zip(part_ids, obj.parts)):
            lines = [f'      <metadata key="name" value={quoteattr(p.name)}/>\n',
                     f'      <metadata key="matrix" value="{matrix16(obj.component[i], _fmt)}"/>\n',
                     f'      <metadata key="source_file" value={quoteattr(Path(p.source["path"]).name)}/>\n',
                     '      <metadata key="source_object_id" value="0"/>\n',
                     '      <metadata key="source_volume_id" value="0"/>\n',
                     '      <metadata key="source_offset_x" value="0"/>\n',
                     '      <metadata key="source_offset_y" value="0"/>\n',
                     '      <metadata key="source_offset_z" value="0"/>\n',
                     f'      <metadata key="extruder" value="{p.filament}"/>\n']
            lines += [f'      <metadata key={quoteattr(k2)} value={quoteattr(v)}/>\n' for k2, v in p.settings.items()]
            lines.append(f'      <mesh_stat face_count="{len(p.mesh.faces)}" edges_fixed="0" degenerate_facets="0" '
                         'facets_removed="0" facets_reversed="0" backwards_edges="0"/>\n')
            parts_xml.append(f'    <part id="{pid}" subtype="{p.subtype}">\n' + "".join(lines) + '    </part>\n')
        config_objects.append(f'  <object id="{main_id}">\n' + "".join(meta) + "".join(parts_xml) + '  </object>\n')
        plates.setdefault(obj.placed_plate, []).append((main_id, 1000 + k))
        layout.append({"object": obj.name, "object_id": main_id, "plate": obj.placed_plate,
                       "centre_on_plate_mm": [round(float(c), 4) for c in obj.centre],
                       "footprint_on_plate_mm": _at(obj, *obj.centre).as_list(),
                       "height_mm": round(obj.height, 4), "rotate_deg": obj.rotate_deg,
                       "plate_origin_world_mm": origin.round(4).tolist(),
                       "parts": [{"name": p.name, "subtype": p.subtype, "filament": p.filament,
                                  "colour": settings["filament_colour"][p.filament - 1],
                                  "faces": int(len(p.mesh.faces)), "source_sha256": p.source["sha256"]}
                                 for p in obj.parts]})
    members["3D/3dmodel.model"] = (_model_header(title, application, sub=False) + " <resources>\n" + "".join(comps_xml)
                                   + " </resources>\n" + f' <build p:UUID="{_uuid(title + "/build")}">\n'
                                   + "".join(build_xml) + " </build>\n</model>\n")
    plate_xml = []
    for n in range(1, plate_count + 1):
        name = plate_names[n - 1] if n - 1 < len(plate_names) else ""
        inst = "".join('    <model_instance>\n'
                       f'      <metadata key="object_id" value="{oid}"/>\n'
                       '      <metadata key="instance_id" value="0"/>\n'
                       f'      <metadata key="identify_id" value="{ident}"/>\n'
                       '    </model_instance>\n' for oid, ident in plates.get(n, []))
        plate_xml.append('  <plate>\n'
                         f'    <metadata key="plater_id" value="{n}"/>\n'
                         f'    <metadata key="plater_name" value={quoteattr(str(name))}/>\n'
                         '    <metadata key="locked" value="false"/>\n' + inst + '  </plate>\n')
    members["Metadata/model_settings.config"] = ('<?xml version="1.0" encoding="UTF-8"?>\n<config>\n'
                                                 + "".join(config_objects) + "".join(plate_xml) + "</config>\n")
    members["Metadata/project_settings.config"] = json.dumps(settings, indent=4, ensure_ascii=False) + "\n"
    members["[Content_Types].xml"] = _content_types()
    members["_rels/.rels"] = _rels(["3D/3dmodel.model"])
    members["3D/_rels/3dmodel.model.rels"] = _rels([f"3D/Objects/object_{k}.model" for k in range(1, len(objects) + 1)])
    return members, layout


# -- checks after placement -----------------------------------------------------------------
def _warnings(objects: list[ObjectSpec], tpl: SettingsTemplate, settings: dict) -> list[str]:
    out = []
    areas = tpl.extruder_areas()
    if len(areas) > 1:
        for obj in objects:
            rect = _at(obj, *obj.centre)
            reach = [i + 1 for i, a in enumerate(areas) if rect.inside(a)]
            if len(reach) < len(areas):
                out.append(f"object {obj.name!r} lies outside the printable area of nozzle(s) "
                           f"{[i + 1 for i in range(len(areas)) if i + 1 not in reach]}: its filaments must be mapped "
                           f"to nozzle(s) {reach or 'none'}; confirm the mapping in the slice")
    if str(settings.get("enable_prime_tower", "0")) == "1":
        width = float(settings.get("prime_tower_width") or 0)
        xs, ys = settings.get("wipe_tower_x") or [], settings.get("wipe_tower_y") or []
        for plate in sorted({o.placed_plate for o in objects}):
            on_plate = [o for o in objects if o.placed_plate == plate]
            filaments = {p.filament for o in on_plate for p in o.parts}
            if len(filaments) < 2 or not xs or not ys:
                continue
            x = float(xs[min(plate - 1, len(xs) - 1)])
            y = float(ys[min(plate - 1, len(ys) - 1)])
            tower = Rect(x, y, x + width, y + width)
            for o in on_plate:
                if _at(o, *o.centre).overlaps(tower):
                    out.append(f"plate {plate}: object {o.name!r} overlaps the prime-tower anchor {tower.as_list()} "
                               "(tower depth is decided by the slicer); move the object or the tower")
    return out


def _roundtrip(path: Path, objects: list[ObjectSpec], layout: list[dict], tpl: SettingsTemplate, plate_count: int) -> dict:
    """Re-read the written file with the engine's independent Bambu reader and compare every vertex."""
    from .bambu_project import BambuProject
    proj = BambuProject(str(path), load_meshes=True, include_modifiers=True)
    width, depth = tpl.plate_size
    by_obj = {}
    for v in proj.volumes:
        by_obj.setdefault(v.object_id, []).append(v)
    worst, problems = 0.0, []
    for obj, row in zip(objects, layout):
        vols = sorted(by_obj.get(row["object_id"], []), key=lambda v: v.part_id)
        if len(vols) != len(obj.parts):
            problems.append(f"{obj.name}: {len(vols)} volumes read back, {len(obj.parts)} written")
            continue
        origin = plate_origin(obj.placed_plate - 1, plate_count, width, depth)
        build = translation([origin[0] + obj.centre[0], origin[1] + obj.centre[1], 0.0])
        for i, (v, p) in enumerate(zip(vols, obj.parts)):
            expected = _apply(build @ obj.component[i], p.mesh.vertices)
            worst = max(worst, float(np.abs(v.world_mesh().vertices - expected).max()))
            if v.extruder != p.filament or v.subtype != p.subtype or v.plate != obj.placed_plate:
                problems.append(f"{obj.name}/{p.name}: read back filament {v.extruder}, subtype {v.subtype}, "
                                f"plate {v.plate}")
    if worst > 1e-4:
        problems.append(f"vertex positions differ by up to {worst:.3g} mm after re-reading")
    return {"ok": not problems, "max_vertex_error_mm": worst, "problems": problems,
            "evidence_label": "engine round-trip (independent reader); not a slicer load"}


def _bed_report(objects: list[ObjectSpec], settings: dict) -> list[dict]:
    first_layer = float(settings.get("initial_layer_print_height") or 0.2)
    out = []
    for obj in objects:
        parts = [Part(p.name, Mesh(_apply(obj.component[i], p.mesh.vertices), p.mesh.faces))
                 for i, p in enumerate(obj.parts) if p.subtype in SOLID_SUBTYPES]
        contact = bed_contact(parts, bed_z=0.0, first_layer_height=first_layer)
        total = sum(c["contact_area_mm2"] for c in contact)
        out.append({"object": obj.name, "contact_area_mm2": round(total, 3),
                    "parts": [{"name": c["name"], "contact_area_mm2": round(c["contact_area_mm2"], 3),
                               "starts_above_bed": c.get("starts_above_bed", False)} for c in contact],
                    "topology": [{"name": p.name, **{k: v for k, v in p.mesh.topology().items()
                                                     if k in ("is_watertight", "is_winding_consistent", "body_count")},
                                  "volume_mm3": round(float(p.mesh.volume), 3)} for p in obj.parts]})
    return out


# -- entry point ----------------------------------------------------------------------------
def build_project(job_path: Union[str, os.PathLike], out_path: Union[str, os.PathLike]) -> dict:
    job_path, out = Path(job_path), Path(out_path)
    job_bytes = job_path.read_bytes()
    job = json.loads(job_bytes)
    base = job_path.parent
    if out.exists():
        raise FileExistsError(f"{out} exists; choose a new name (sources and prior versions are preserved)")
    problems: list[str] = []
    if "settings" not in job:
        raise BuildError(["the job needs \"settings\": an accepted project .3mf/.gcode.3mf or a project_settings JSON"])
    settings_path = Path(job["settings"]) if Path(job["settings"]).is_absolute() else base / job["settings"]
    tpl = load_settings(settings_path)
    settings, diff = apply_overrides(tpl, job.get("settings_overrides") or {}, job.get("filament_colours") or {}, problems)
    objects = parse_job(job, base, tpl, problems)
    for obj in objects:
        obj.settings = _check_local_settings(settings, obj.settings, f"object {obj.name!r}", problems)
        for p in obj.parts:
            p.settings = _check_local_settings(settings, p.settings, f"part {obj.name!r}/{p.name!r}", problems)
        _prepare_object(obj, tpl, problems)
    spacing = float(job.get("spacing_mm", DEFAULT_SPACING_MM))
    plate_count = place(objects, tpl, spacing, problems) if not problems else 1
    plate_names = list(job.get("plate_names") or [])
    plate_count = max(plate_count, len(plate_names))
    if plate_count > MAX_PLATES:
        problems.append(f"{plate_count} plates requested; Bambu Studio supports {MAX_PLATES}")
    application = job.get("application") or tpl.application or (
        f"BambuStudio-{tpl.settings['version']}" if tpl.settings.get("version") else None)
    if not application or not application.startswith("BambuStudio-"):
        problems.append("cannot determine the Bambu Studio version tag (template has no Application metadata or "
                        "\"version\"); set \"application\": \"BambuStudio-<version>\" in the job")
    if problems:
        raise BuildError(problems)

    title = str(job.get("title") or job_path.stem)
    members, layout = _render(objects, plate_count, plate_names, tpl, settings, title, application)
    warnings = _warnings(objects, tpl, settings)
    provenance = {
        "generator": "p3d build-3mf",
        "job": {"path": str(job_path.resolve()), "sha256": sha256_bytes(job_bytes)},
        "settings_template": tpl.source, "application_tag": application,
        "settings_diff": diff, "layout": layout, "warnings": warnings,
    }
    members["Metadata/p3d_build.json"] = json.dumps(provenance, indent=2) + "\n"
    order = ["[Content_Types].xml", "_rels/.rels", "3D/3dmodel.model", "3D/_rels/3dmodel.model.rels",
             *sorted(m for m in members if m.startswith("3D/Objects/")),
             "Metadata/model_settings.config", "Metadata/project_settings.config", "Metadata/p3d_build.json"]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = temp_beside(out, ".3mf.part")
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for name in order:
                z.writestr(zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0)), members[name].encode("utf-8"),
                           zipfile.ZIP_DEFLATED)
        roundtrip = _roundtrip(tmp, objects, layout, tpl, plate_count)
        if not roundtrip["ok"]:
            raise BuildError(["written project failed the round-trip check: " + "; ".join(roundtrip["problems"])])
        commit_new(tmp, out)  # fails instead of overwriting if the destination appeared meanwhile
    finally:
        if tmp.exists():
            tmp.unlink()
    return {
        "output": source_record(out), "plates": plate_count, "layout": layout,
        "settings_diff": diff, "warnings": warnings, "bed_contact": _bed_report(objects, settings),
        "roundtrip": roundtrip, "application_tag": application,
        "next": "p3d slice <project> --out <dir> --datadir <dir>  (Bambu Studio CLI only converts it to G-code)",
    }
