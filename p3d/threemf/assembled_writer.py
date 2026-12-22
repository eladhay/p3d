"""Write an assembled-pose Bambu project: every model volume becomes a part of ONE multipart object.

Skill rules applied: keep a multicolour assembly as one multipart object (never Boolean-union colour regions);
preserve mesh members byte-for-byte; remove stale plate thumbnails / slice data when plate membership changes;
keep the project's printer, process and filament settings unchanged (plate 1's prime tower anchor alone moves, when
the preview could not otherwise be placed clear of it). The result is an assembly PREVIEW for
inspection in Bambu Studio, not a print file: the parts were designed to be printed separately and glued.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import uuid
import zipfile
from pathlib import Path
from xml.sax.saxutils import quoteattr, escape

import numpy as np

from ..fsutil import source_record
from .commit import commit_new, temp_beside
from .numbers import matrix16, number as _fmt, transform12
from .report import compare, inspect

MAIN_MODEL = "3D/3dmodel.model"
STALE = re.compile(r"^Metadata/(plate_\d+(_small)?\.png|plate_no_light_\d+\.png|top_\d+\.png|pick_\d+\.png|"
                   r"plate_\d+\.json|plate_\d+\.gcode(\.md5)?|layer_heights_profile\.txt|cut_information\.xml)$")


def _resource_layout(model):
    """Locate resource spans with a namespace-aware streaming parser, without rewriting XML. ``model``: the main
    member's bytes (or text); the spans are byte offsets into the returned bytes."""
    from xml.parsers import expat
    data = model.encode('utf-8') if isinstance(model, str) else model
    core = 'http://schemas.microsoft.com/3dmanufacturing/core/2015/02}'
    parser = expat.ParserCreate(namespace_separator='}')
    depth = 0
    resource_depth = None
    bounds = []
    objects = []
    current = None
    ids = []

    def tag_end(offset):
        quote = None
        for position in range(offset, len(data)):
            char = data[position]
            if quote is not None:
                if char == quote:
                    quote = None
            elif char in (34, 39):
                quote = char
            elif char == 62:
                return position + 1
        raise ValueError('unterminated XML tag')

    def start(name, attrs):
        nonlocal depth, resource_depth, current
        depth += 1
        offset = parser.CurrentByteIndex
        if name == core + 'resources':
            resource_depth = depth
            bounds.append(tag_end(offset))
        elif resource_depth is not None:
            if depth == resource_depth + 1:
                if 'id' in attrs:
                    ids.append(int(attrs['id']))
                if name == core + 'object':
                    opening_end = tag_end(offset)
                    current = [offset, None, False, data[opening_end-2:opening_end] == b'/>', int(attrs.get('id', -1))]
            elif current is not None and depth == resource_depth + 2 and name == core + 'mesh':
                current[2] = True

    def end(name):
        nonlocal depth, resource_depth, current
        offset = parser.CurrentByteIndex
        if current is not None and depth == resource_depth + 1 and name == core + 'object':
            # For an empty element Expat points just after '/>'; otherwise it
            # points at the closing tag. Both spans preserve the original bytes.
            current[1] = offset if current[3] else tag_end(offset)
            objects.append((current[0], current[1], current[2], current[4]))
            current = None
        if name == core + 'resources':
            bounds.append(offset)
            resource_depth = None
        if name == core + 'model' and depth == 1:
            bounds.append((offset, tag_end(offset)))
        depth -= 1

    parser.StartElementHandler = start
    parser.EndElementHandler = end
    parser.Parse(data, True)
    if len(bounds) != 3:
        raise ValueError('expected one 3MF resources element')
    return data, bounds, objects, ids


def _embedded_mesh_hashes(model) -> list[str]:
    data, _, objects, _ = _resource_layout(model)
    view = memoryview(data)
    return sorted(hashlib.sha256(view[start:end]).hexdigest()
                  for start, end, mesh, _ in objects if mesh)


def _excluded(settings: dict, key: str = "bed_exclude_area") -> list[list[float]]:
    """A point list as rectangles [x0, y0, x1, y1]: every four points one rectangle, as Studio reads
    ``bed_exclude_area`` (a list that is not whole rectangles is boxed as one)."""
    from .project_builder import parse_points
    try:
        pts = parse_points(settings.get(key) or [])
    except ValueError:
        return []
    groups = [pts[i:i + 4] for i in range(0, len(pts), 4)] if len(pts) % 4 == 0 else [pts]
    out = []
    for g in groups:
        if len(g) >= 3:
            lo, hi = g.min(axis=0), g.max(axis=0)
            if np.all(hi > lo):
                out.append([float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])])
    return out


OUTLINE_CELLS = 1_000_000   # box-edge pairs the outline test holds in memory at once (~8 MB per array)


OUTLINE_MAX_POINTS = 1024   # corners a printable outline may keep (after repeats and straight runs are dropped)


def _corners(pts: np.ndarray) -> np.ndarray:
    """The polygon without repeated points or points on a straight run between their neighbours."""
    keep = np.ones(len(pts), bool)
    keep[1:] = np.any(np.abs(np.diff(pts, axis=0)) > 1e-9, axis=1)
    pts = pts[keep]
    if len(pts) > 1 and np.all(np.abs(pts[0] - pts[-1]) <= 1e-9):
        pts = pts[:-1]
    if len(pts) < 3:
        return pts
    a, b = np.roll(pts, 1, axis=0) - pts, np.roll(pts, -1, axis=0) - pts
    return pts[np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) > 1e-9]


def _outline(pts: np.ndarray):
    """The printable polygon when it is not simply its bounding rectangle (a round or cut-corner bed), else None."""
    pts = _corners(pts)
    x, y = pts[:, 0], pts[:, 1]
    area = abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))) / 2
    box = float(np.prod(pts.max(axis=0) - pts.min(axis=0)))
    return None if area >= box * (1 - 1e-9) else pts.tolist()


def _inside_outline(outline, lo_: np.ndarray, hi_: np.ndarray) -> np.ndarray:
    """(n,) boxes [lo_, hi_] wholly inside the polygon ``outline`` (None: no polygon beyond the rectangle): their
    corners inside it (even-odd rule, on the polygon counts) and none of its edges through them."""
    lo_, hi_ = np.atleast_2d(lo_), np.atleast_2d(hi_)
    if outline is None:
        return np.ones(len(lo_), bool)
    poly = np.asarray(outline, float)
    step = max(1, OUTLINE_CELLS // len(poly))      # boxes per batch: the box x edge arrays stay within OUTLINE_CELLS
    if len(lo_) > step:
        return np.concatenate([_inside_outline(poly, lo_[i:i + step], hi_[i:i + step])
                               for i in range(0, len(lo_), step)])
    a, b = poly, np.roll(poly, -1, axis=0)
    shrink = 1e-6                                   # a corner on the outline counts as inside
    ok = np.ones(len(lo_), bool)
    for cx, cy in ((lo_[:, 0] + shrink, lo_[:, 1] + shrink), (hi_[:, 0] - shrink, lo_[:, 1] + shrink),
                   (hi_[:, 0] - shrink, hi_[:, 1] - shrink), (lo_[:, 0] + shrink, hi_[:, 1] - shrink)):
        px, py = cx[:, None], cy[:, None]
        crosses = (a[None, :, 1] > py) != (b[None, :, 1] > py)
        with np.errstate(divide="ignore", invalid="ignore"):
            at = a[None, :, 0] + (py - a[None, :, 1]) * (b[None, :, 0] - a[None, :, 0]) / (b[None, :, 1] - a[None, :, 1])
        ok &= (np.count_nonzero(crosses & (px < at), axis=1) % 2) == 1
    # no outline edge through the box's interior (Liang-Barsky clip): a notch may cross it between two corners
    blo, bhi = lo_ + shrink, hi_ - shrink
    d = b - a
    t0, t1 = np.zeros((len(lo_), len(poly))), np.ones((len(lo_), len(poly)))
    for k in range(2):
        dk, ak = d[None, :, k], a[None, :, k]
        flat = np.abs(dk) < 1e-12
        with np.errstate(divide="ignore", invalid="ignore"):
            ta, tb = (blo[:, k:k + 1] - ak) / dk, (bhi[:, k:k + 1] - ak) / dk
        enter, leave = np.minimum(ta, tb), np.maximum(ta, tb)
        within = (blo[:, k:k + 1] < ak) & (ak < bhi[:, k:k + 1])
        t0 = np.where(flat, np.where(within, t0, np.inf), np.maximum(t0, enter))
        t1 = np.where(flat, np.where(within, t1, -np.inf), np.minimum(t1, leave))
    ok &= ~np.any(t0 < t1, axis=1)
    return ok


def _wrapping_box(settings: dict) -> list[list[float]]:
    """With wrapping detection on, the box around ``wrapping_exclude_area``: Studio reads the whole list as one
    polygon, and its box holds it whatever its shape."""
    from .project_builder import parse_points
    if not _flag(settings, "enable_wrapping_detection"):
        return []
    try:
        pts = parse_points(settings.get("wrapping_exclude_area") or [])
    except ValueError:
        return []
    if len(pts) < 3 or not np.all(pts.max(0) > pts.min(0)):
        return []
    (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
    return [[float(x0), float(y0), float(x1), float(y1)]]


def _bed(settings: dict):
    """The project's printable rectangle (``printable_area``) and height, or None when the settings lack it.
    ``centre``/``size`` are the full bed (reports); ``lo``/``hi`` and ``preview_centre`` the area every nozzle
    reaches on a multi-nozzle printer (where the preview is placed and judged)."""
    from .project_builder import parse_points
    try:
        pts = parse_points(settings.get("printable_area") or [])
    except ValueError:
        return None
    if len(_corners(pts)) < 3 or len(_corners(pts)) > OUTLINE_MAX_POINTS:
        return None                                 # no area, or an outline too detailed to test placements against
    from .project_builder import SettingsTemplate
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    height = settings.get("printable_height")
    tpl = SettingsTemplate(settings, None, {})
    common = tpl.common_area()                      # what every nozzle reaches, on multi-nozzle printers
    usable_lo = np.maximum(lo, [common.x0, common.y0]) if common else lo
    usable_hi = np.minimum(hi, [common.x1, common.y1]) if common else hi
    return {"centre": ((lo + hi) / 2).tolist(), "size": (hi - lo).tolist(), "lo": usable_lo.tolist(),
            "preview_centre": ((usable_lo + usable_hi) / 2).tolist(),
            "hi": usable_hi.tolist(), "excluded": _excluded(settings), "outline": _outline(pts),
            "height": float(height) if height not in (None, "") else None}


def _fits(bed: dict, centre: np.ndarray, extents: np.ndarray) -> bool:
    """The placed footprint (centred on ``centre``) inside the printable area, and the height within it."""
    lo, hi = centre - extents[:2] / 2, centre + extents[:2] / 2
    inside = bool(np.all(lo >= np.array(bed["lo"]) - 1e-6) and np.all(hi <= np.array(bed["hi"]) + 1e-6)
                  and _inside_outline(bed.get("outline"), lo, hi)[0])
    clear = not any(lo[0] < x1 and hi[0] > x0 and lo[1] < y1 and hi[1] > y0
                    for x0, y0, x1, y1 in bed.get("excluded", []))      # no overlap with a non-printable region
    return inside and clear and (bed["height"] is None or float(extents[2]) <= bed["height"] + 1e-6)


# Prime tower: where Bambu Studio will build it on the preview plate, so the preview is placed clear of it (a
# tower over the model fails the slice with a path conflict). The footprint follows Studio's own pre-slice
# estimate (Print::has_wipe_tower, Print::wipe_tower_data, the compacted-footprint padding, the rotation about
# the anchor), taken as the axis-aligned box around the rotated rectangle.
TOWER_GAP_MM = 2.0          # air kept between the model's brim and the tower's padded footprint
TOWER_GRID_MM = 2.0         # step of the placement search (coarser on very large beds, see TOWER_MAX_PAIRS)
RAFT_AUTO_FIRST_MM = 3.0    # an "auto" first raft layer expansion: Studio's largest former default, to be safe
TOWER_MAX_REGIONS = 32      # regions searched one by one (their edges stay within TOWER_MAX_CELLS); past this, one box
TOWER_MAX_CELLS = 40_000     # lattice positions for the model, and for the tower, at most (outline tests per box)
CUSTOM_GCODE_MAX_BYTES = 4 << 20    # a plate tool-change list larger than this is not read
TOWER_BLOCK = 256           # tower anchors tested against every model position at once
TOWER_MAX_PAIRS = 50_000_000    # anchor-position pairs the search tests at most (well under a second per 10M)
# WipeTower::min_depth_per_height: the least tower depth (mm) for a print of this height (mm), interpolated
TOWER_DEPTH_BY_HEIGHT = ((5.0, 5.0), (100.0, 20.0), (250.0, 40.0), (350.0, 60.0))


# PrintConfigDef::handle_legacy: older projects save these tower-sizing options under their old names
LEGACY_TOWER_KEYS = {"enable_wipe_tower": "enable_prime_tower", "wipe_tower_width": "prime_tower_width",
                     "wipe_tower_brim_width": "prime_tower_brim_width", "wiping_volume": "filament_prime_volume",
                     "prime_volume": "filament_prime_volume", "timelapse_no_toolhead": "timelapse_type",
                     "support_material_extruder": "support_filament",
                     "support_material_interface_extruder": "support_interface_filament",
                     "support_material_enforce_layers": "enforce_support_layers", "perimeter_extruder": "wall_filament",
                     "solid_infill_extruder": "solid_infill_filament", "infill_extruder": "sparse_infill_filament"}


def _current_names(settings: dict) -> dict:
    """The settings with legacy tower options under their current names (a current name already set wins)."""
    out = dict(settings)
    for old, new in LEGACY_TOWER_KEYS.items():
        if old in settings and out.get(new) in (None, "", []):
            out[new] = settings[old]
    return out


def _number(value, default: float) -> float:
    if isinstance(value, list):
        value = value[0] if value else None
    try:
        return float(str(value).rstrip("%"))
    except (TypeError, ValueError):
        return default


def _numbers(value) -> list[float]:
    out = []
    for v in (value if isinstance(value, list) else [value]):
        n = _number(v, float("nan"))
        if n == n:
            out.append(n)
    return out


def _flag(settings: dict, key: str, default: bool = False) -> bool:
    if settings.get(key) in (None, "", []):
        return default
    return _number(settings.get(key), 0.0) == 1.0 or str(settings.get(key)).lower() == "true"


def _depth_by_height(height: float) -> float:
    """WipeTower::get_limit_depth_by_height."""
    (h0, d0), rest = TOWER_DEPTH_BY_HEIGHT[0], TOWER_DEPTH_BY_HEIGHT[1:]
    if height <= h0:
        return d0
    for h1, d1 in rest:
        if height < h1:
            return d0 + (height - h0) / (h1 - h0) * (d1 - d0)
        h0, d0 = h1, d1
    return d0


def _tower(settings: dict, filaments: set[int], height: float):
    """The prime tower Studio builds on plate 1, or None when it builds none: its saved anchor, and the box
    around its padded, rotated footprint as offsets from that anchor (``lo``/``hi``)."""
    if not _flag(settings, "enable_prime_tower"):
        return None
    timelapse = _smooth_timelapse(settings)
    wrapping = _flag(settings, "enable_wrapping_detection") and len(settings.get("wrapping_exclude_area") or []) > 2
    if not (wrapping or timelapse or (not _flag(settings, "spiral_mode")
                                      and len(settings.get("filament_diameter") or []) > 1)):
        return None
    xs, ys = settings.get("wipe_tower_x"), settings.get("wipe_tower_y")
    xs, ys = (xs if isinstance(xs, list) else [xs]), (ys if isinstance(ys, list) else [ys])
    anchor = np.array(_numbers(xs[:1]) + _numbers(ys[:1]))
    if len(anchor) != 2:
        return None
    count = max(len(filaments), 1)
    dual = len(settings.get("nozzle_diameter") or []) == 2
    wipe = 15.0 if str(settings.get("prime_volume_mode", "")).lower() == "saving" else \
        max(_numbers(settings.get("filament_prime_volume")) or [45.0])
    depth_count = count if dual else count - 1
    if count == 1 and timelapse:
        depth_count = 1
    volume = wipe * depth_count
    if dual:
        length = max(_numbers(settings.get("filament_change_length")) or [0.0])
        diameter = max(_numbers(settings.get("filament_diameter")) or [1.75])
        volume += length * np.pi * diameter ** 2 / 4 * (count // 2)
    layer = max(_number(settings.get("layer_height"), 0.2), 0.01)
    # a missing option takes Studio's default (PrintConfig.cpp): projects saved before it existed
    spacing = _number(settings.get("prime_tower_infill_gap"), 150.0) / 100.0
    width = _number(settings.get("prime_tower_width"), 35.0)
    floor = _depth_by_height(height)
    if _flag(settings, "prime_tower_rib_wall", True):   # a square tower whose ribs reach past its walls
        depth = max(floor, np.sqrt(volume / layer * spacing)) + _number(settings.get("prime_tower_rib_width"), 8.0) \
            / np.sqrt(2) + _number(settings.get("prime_tower_extra_rib_length"), 0.0)
        width = depth
    else:   # the tower Studio builds is spaced out to the floor (WipeTower's height_to_spacing), whatever it estimates
        depth = max(floor, volume / (layer * width) * spacing)
    brim = _number(settings.get("prime_tower_brim_width"), 3.0)
    if brim < 0:                                    # WipeTower::get_auto_brim_by_height
        brim = 8.0 * min(height, 100.0) / 100.0
    pad = max(brim, 0.0) + 2 * _number(settings.get("nozzle_diameter"), 0.4)
    corners = np.array([[-pad, -pad], [width + pad, -pad], [width + pad, depth + pad], [-pad, depth + pad]])
    turn = np.radians(_number(settings.get("wipe_tower_rotation_angle"), 0.0))
    rot = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    corners = corners @ rot.T
    return {"anchor": anchor, "lo": corners.min(0),
            "hi": corners.max(0), "size": np.array([width, depth]), "brim": brim}


def _retained_filaments(path: str) -> set[int] | None:
    """Filaments the source archive names beyond the parts' own, which the preview keeps: plate 1's tool changes
    (``custom_gcode_per_layer.xml``, type 2 as in ``Print::extruders``). Object, part and layer-range overrides
    are not counted: the preview's own ``model_settings.config`` keeps only each part's filament. None when the
    list is larger than CUSTOM_GCODE_MAX_BYTES and not read: any project filament may then print."""
    import xml.etree.ElementTree as ET
    out = set()
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        if "Metadata/custom_gcode_per_layer.xml" in names and \
                z.getinfo("Metadata/custom_gcode_per_layer.xml").file_size > CUSTOM_GCODE_MAX_BYTES:
            return None
        if "Metadata/custom_gcode_per_layer.xml" in names:
            try:
                root = ET.fromstring(z.read("Metadata/custom_gcode_per_layer.xml"))
            except ET.ParseError:
                root = None
            for plate in (root.iter("plate") if root is not None else ()):
                info = plate.find("plate_info")
                if info is not None and info.get("id") not in (None, "1"):
                    continue
                for layer in plate.iter("layer"):
                    if layer.get("type") == "2":
                        out.add(int(_number(layer.get("extruder"), 0.0)))
    return {n for n in out if n > 0}


def _print_filaments(settings: dict, vols, painted: bool = False, retained=()) -> set[int]:
    """The filaments the slice uses (``Print::extruders``): the parts' (every project filament when faces are
    painted, which the reader does not resolve per face) and, with supports on, the support and support-interface
    filaments (0 prints with the part's own), the process's wall and infill filaments and ``retained`` (see
    ``_retained_filaments``). Supports are on, as ``PrintObject::has_support_material`` reads them,
    when enabled, forced under the first layers (``enforce_support_layers``) or under a raft (``raft_layers``)."""
    count = len(settings.get("filament_colour") or [])
    used = {v.extruder if v.extruder > 0 else 1 for v in vols} | set(retained or ())   # 0: the default, filament 1
    for key in ("wall_filament", "solid_infill_filament", "sparse_infill_filament"):   # the process's own roles
        n = int(_number(settings.get(key), 0.0))
        if n > 0:
            used.add(n)
    if painted or retained is None:     # faces painted in other filaments, or tool changes not read: any may print
        used |= set(range(1, len(settings.get("filament_colour") or []) + 1))
    if _supports_on(settings):
        for key in ("support_filament", "support_interface_filament"):
            n = int(_number(settings.get(key), 0.0))
            if n > 0:                               # a slot past the project's filaments prints with the first
                used.add(1 if count and n > count else n)
    return {n for n in used if not count or n <= count}     # a tool change or role past the filaments is ignored


def _supports_on(settings: dict) -> bool:
    """``PrintObject::has_support_material``: enabled, forced under the first layers or under a raft."""
    return _flag(settings, "enable_support") or _number(settings.get("enforce_support_layers"), 0.0) > 0 \
        or _number(settings.get("raft_layers"), 0.0) > 0


def _by_layer(settings: dict) -> bool:
    return str(settings.get("print_sequence", "by layer")).lower().replace("_", " ") == "by layer"


def _smooth_timelapse(settings: dict) -> bool:
    return str(settings.get("timelapse_type", "")) in ("1", "Smooth", "smooth", "tlSmooth")


def _compacted(settings: dict) -> bool:
    """Studio's compacted tower (``wipe_tower_sparse_layers_skipped``): no sparse layers in a by-layer print, unless a
    smooth timelapse or wrapping detection keeps the full tower."""
    return _flag(settings, "wipe_tower_no_sparse_layers") and _by_layer(settings) \
        and not _smooth_timelapse(settings) \
        and not _flag(settings, "enable_wrapping_detection")


def _model_margin(settings: dict) -> float:
    """The model's own brim, which the slicer prints around it, and its raft's expansion when it has one
    (``raft_expansion`` for every raft layer, and ``raft_first_layer_expansion`` beyond it, -1 for auto taken as
    RAFT_AUTO_FIRST_MM)."""
    brim = 0.0 if str(settings.get("brim_type", "auto_brim")) == "no_brim" else \
        max(_number(settings.get("brim_width"), 5.0), 0.0)
    if _number(settings.get("raft_layers"), 0.0) <= 0:
        return brim
    first = _number(settings.get("raft_first_layer_expansion"), -1.0)
    return brim + max(_number(settings.get("raft_expansion"), 1.5), 0.0) + (RAFT_AUTO_FIRST_MM if first < 0 else first)


def _clear_of_tower(bed: dict, tower: dict, extents: np.ndarray, centre: np.ndarray, settings: dict):
    """A preview centre, and a tower anchor, that keep the model and the prime tower apart, both with their brims
    on the bed and off its excluded regions: the tower where the project saved it when that is on the bed and
    any model position clears it (the one nearest ``centre``), else the tower moved as little as possible and
    the model as near ``centre`` as it can be, the nearest anchors tried first and at most TOWER_MAX_PAIRS pairs.
    None when nothing fits."""
    lo, hi = np.array(bed["lo"], float), np.array(bed["hi"], float)
    half = extents[:2] / 2
    brim = _model_margin(settings)
    excluded = np.array(bed.get("excluded") or np.zeros((0, 4)), float).reshape(-1, 4)
    wrapping = np.array(_wrapping_box(settings), float).reshape(-1, 4)

    regions = np.vstack([excluded, wrapping])          # Studio keeps the model and the tower out of both
    if len(regions) > TOWER_MAX_REGIONS:               # so many that their edges would swamp the search: one box
        regions = np.concatenate([regions[:, :2].min(0), regions[:, 2:].max(0)])[None]

    def grid(a, b, knots=((), ())):
        """A ``step`` lattice over [a, b], plus the given per-axis positions (obstacle edges) inside it, each
        on the micrometre grid the writer rounds to."""
        if b[0] < a[0] - 1e-9 or b[1] < a[1] - 1e-9:
            return np.zeros((0, 2))
        axes = []
        for k in range(2):
            lattice = np.round(np.arange(a[k], b[k], step) * 1e3) / 1e3    # one written position each
            v = np.concatenate([lattice, [a[k], b[k]], np.asarray(knots[k], float)])
            # on the micrometre either side, as written, so every check below is of the written position
            v = np.unique(np.concatenate([np.floor(v * 1e3 + 1e-6), np.ceil(v * 1e3 - 1e-6)]) / 1e3)
            axes.append(v[(v >= a[k]) & (v <= b[k])])
        return np.stack(np.meshgrid(*axes), -1).reshape(-1, 2)

    def off_excluded(lo_, hi_):
        ok = np.ones(len(lo_), bool)
        for x0, y0, x1, y1 in regions:
            ok &= ~((lo_[:, 0] < x1) & (hi_[:, 0] > x0) & (lo_[:, 1] < y1) & (hi_[:, 1] > y0))
        return ok

    gap = brim + TOWER_GAP_MM
    saved = tower["anchor"]
    reach = brim
    if np.any(lo + half + brim > hi - half - brim + 1e-9):     # a model that fills the bed keeps its brim's own fate
        reach = 0.0
    # positions that put the model just beside an obstacle: the saved tower, the regions, the bed's own edges
    edge = [np.concatenate([[centre[k], saved[k] + tower["lo"][k] - gap - half[k],
                             saved[k] + tower["hi"][k] + gap + half[k]],
                            regions[:, k] - half[k] - reach, regions[:, k + 2] + half[k] + reach]) for k in range(2)]
    # the lattice step: TOWER_GRID_MM, coarser on a bed so large that model positions times tower anchors would
    # pass TOWER_MAX_PAIRS (the obstacle-edge positions are kept whatever the step)
    spans = np.concatenate([hi - lo - 2 * (half + reach), hi - lo - (tower["hi"] - tower["lo"])])
    if np.any(spans < -1e-9):                       # the model or the tower alone is wider than the bed
        return None
    spans = np.clip(spans, 0, None)
    # each axis also carries its obstacle-edge positions (both micrometre sides of each): 3 for the model and 7
    # for the tower besides two per region, so the completed lattices are what the cap counts; past the point
    # where the lattice adds nothing, the edges alone (bounded by TOWER_MAX_REGIONS) are the grid
    knots = 2 * np.array([3 + 2 * len(regions)] * 2 + [7 + 2 * len(regions)] * 2, float)
    step = TOWER_GRID_MM
    while step < 2 * max(spans.max(), 1.0) and (
            np.prod(spans / step + 2) > TOWER_MAX_PAIRS / 4
            or max(np.prod(spans[:2] / step + 2 + knots[:2]), np.prod(spans[2:] / step + 2 + knots[2:]))
            > TOWER_MAX_CELLS):
        step *= 1.25
    centres = grid(lo + half + reach, hi - half - reach, edge)
    centres = centres[off_excluded(centres - half - reach, centres + half + reach)
                      & _inside_outline(bed.get("outline"), centres - half - reach, centres + half + reach)]
    if not len(centres):
        return None
    # tower anchors just beside a region, or beside the model at the centre or pushed to either bed edge
    spots = [np.array([centre[k], lo[k] + half[k] + reach, hi[k] - half[k] - reach]) for k in range(2)]
    edge = [np.concatenate([[saved[k]], regions[:, k] - tower["hi"][k], regions[:, k + 2] - tower["lo"][k],
                            spots[k] - half[k] - gap - tower["hi"][k], spots[k] + half[k] + gap - tower["lo"][k]])
            for k in range(2)]
    anchors = grid(lo - tower["lo"], hi - tower["hi"], edge)
    anchors = anchors[off_excluded(anchors + tower["lo"], anchors + tower["hi"])
                      & _inside_outline(bed.get("outline"), anchors + tower["lo"], anchors + tower["hi"])]

    def apart(cs, a):                       # (len(cs),) model footprints clear of the tower anchored at a
        mlo, mhi = cs - half - gap, cs + half + gap
        tlo, thi = a + tower["lo"], a + tower["hi"]
        return ~((mlo[:, 0] < thi[0]) & (tlo[0] < mhi[:, 0]) & (mlo[:, 1] < thi[1]) & (tlo[1] < mhi[:, 1]))

    near = np.linalg.norm(centres - centre, axis=1)
    on_bed = bool(np.all(saved + tower["lo"] >= lo - 1e-6) and np.all(saved + tower["hi"] <= hi + 1e-6)
                  and off_excluded((saved + tower["lo"])[None], (saved + tower["hi"])[None])[0]
                  and _inside_outline(bed.get("outline"), saved + tower["lo"], saved + tower["hi"])[0])
    ok = apart(centres, saved) if on_bed else np.zeros(len(centres), bool)
    if ok.any():
        return centres[ok][np.argmin(near[ok])], saved, False
    # anchors nearest the saved one first, a block at a time over centres sorted nearest first; stop once no
    # farther anchor can beat the best cost (its move alone, plus the nearest centre, already costs more)
    order = np.argsort(near, kind="stable")
    centres, near = centres[order], near[order]
    # a tower over the ground every model position covers clears none of them
    core_lo, core_hi = centres.max(0) - half - gap, centres.min(0) + half + gap
    if np.all(core_lo < core_hi):
        tlo, thi = anchors + tower["lo"], anchors + tower["hi"]
        anchors = anchors[~np.all((tlo < core_hi) & (core_lo < thi), axis=1)]
    moves = np.linalg.norm(anchors - saved, axis=1)
    order = np.argsort(moves, kind="stable")
    anchors, moves = anchors[order], moves[order]
    mlo, mhi = centres - half - gap, centres + half + gap
    best, work = None, 0
    for s0 in range(0, len(anchors), TOWER_BLOCK):
        if work >= TOWER_MAX_PAIRS:                 # a bounded search: what it has not reached counts as no fit
            break
        work += min(TOWER_BLOCK, len(anchors) - s0) * len(centres)
        if best is not None and moves[s0] + near[0] >= best[0]:
            break
        a = anchors[s0:s0 + TOWER_BLOCK]
        tlo, thi = (a + tower["lo"])[:, None], (a + tower["hi"])[:, None]
        ok = ~((mlo[None, :, 0] < thi[..., 0]) & (tlo[..., 0] < mhi[None, :, 0])
               & (mlo[None, :, 1] < thi[..., 1]) & (tlo[..., 1] < mhi[None, :, 1]))     # (block, centres)
        hit = ok.any(axis=1)
        if not hit.any():
            continue
        first = ok.argmax(axis=1)                   # the nearest clear centre for each anchor
        cost = np.where(hit, near[first] + moves[s0:s0 + TOWER_BLOCK], np.inf)
        i = int(np.argmin(cost))
        if best is None or cost[i] < best[0]:
            best = (float(cost[i]), centres[first[i]], a[i])
    return None if best is None else (best[1], best[2], True)


def _move_tower(text: str, anchor: np.ndarray) -> str:
    """``project_settings.config`` with plate 1's tower anchor replaced and every other byte as it was."""
    for key, value in (("wipe_tower_x", anchor[0]), ("wipe_tower_y", anchor[1])):
        new = _fmt(value)
        text, n = re.subn(r'("%s"\s*:\s*\[\s*")[^"]*(")' % key, lambda m: m.group(1) + new + m.group(2), text, count=1)
        if not n:
            text = re.sub(r'("%s"\s*:\s*")[^"]*(")' % key, lambda m: m.group(1) + new + m.group(2), text, count=1)
    return text


# Plate keys that are rewritten here or point at plate images the preview drops.
_PLATE_KEYS_REWRITTEN = {"plater_id", "plater_name"}
# Plate keys that record a past slice (its estimates and checks), stale for the assembled plate.
_PLATE_RESULT_WORDS = ("prediction", "weight", "time", "outside", "gcode", "result", "used", "warning")


def _source_plate_metadata(zin: zipfile.ZipFile) -> list[tuple[str, str]]:
    """The first source plate's own metadata (filament maps and whatever else the project's Studio version
    keeps there), minus its identity and image references, so the preview plate stays valid for that printer."""
    import xml.etree.ElementTree as ET
    try:
        root = ET.fromstring(zin.read("Metadata/model_settings.config"))
    except (KeyError, ET.ParseError):
        return []
    plates = []
    for plate in root.iter("plate"):
        meta = [(m.get("key"), m.get("value")) for m in plate.findall("metadata") if m.get("key") is not None]
        ident = dict(meta).get("plater_id", "")
        plates.append((int(ident) if ident.isdigit() else 1 << 30, meta))
    if not plates:
        return []
    meta = min(plates, key=lambda p: p[0])[1]
    return [(k, v if v is not None else "") for k, v in meta
            if k not in _PLATE_KEYS_REWRITTEN and not k.endswith("_file")
            and not any(w in k.lower() for w in _PLATE_RESULT_WORDS)]


TRIANGLE_TAG = re.compile(rb"<(?:[\w.-]+:)?triangle\b([^>]*?)/?>")
TRIANGLES_END = re.compile(rb"</(?:[\w.-]+:)?triangles\s*>")
COORD_ATTR = re.compile(rb"\s+(?:v[123]|pid|p[123])\s*=\s*(\"[^\"]*\"|'[^']*')")
MESH_ROWS = 50_000                  # vertices or triangles formatted per chunk of a generated mesh object


def _triangle_extras(zin: zipfile.ZipFile, member: str, oid: int) -> list[bytes] | None:
    """Each triangle's attributes beyond its corners (Bambu's ``paint_color``, ``paint_supports``, ``paint_seam``)
    in resource ``oid`` of ``member``, in triangle order; None when no triangle carries any. Property references
    (``pid``, ``p1``-``p3``) are left out: the resources they name are not written with a generated mesh."""
    data = zin.read(member)
    try:
        return triangle_extras_in(data, oid)
    finally:
        del data


def triangle_extras_in(data: bytes, oid: int) -> list[bytes] | None:
    """``_triangle_extras`` on a member already read (``data``)."""
    at = re.search(rb"<(?:[\w.-]+:)?object\b[^>]*\sid\s*=\s*[\"']" + str(oid).encode() + rb"[\"']", data)
    if at is None:
        return None
    end = TRIANGLES_END.search(data, at.end())             # the object's own triangles, whatever their prefix
    extras = [COORD_ATTR.sub(b"", m.group(1)).strip()
              for m in TRIANGLE_TAG.finditer(data, at.end(), end.start() if end else len(data))]
    return extras if any(extras) else None


def _mesh_object(oid: int, mesh, ns_core: str, ns_prod: str, extras=None):
    """A main-member mesh object: ``mesh``'s vertices and triangles under id ``oid``, with each triangle's
    ``extras`` (attribute bytes, one per face) when given, as UTF-8 chunks of at most MESH_ROWS rows: a large
    plate's parts are formatted and written a chunk at a time, never held whole."""
    yield (f'  <object xmlns="{ns_core}" xmlns:p="{ns_prod}" id="{oid}" p:UUID="{uuid.uuid4()}" type="model">\n'
           '   <mesh>\n    <vertices>\n').encode("utf-8")
    vertices, faces = np.asarray(mesh.vertices, float), np.asarray(mesh.faces, int)
    for k in range(0, len(vertices), MESH_ROWS):
        yield "".join(f'     <vertex x="{_fmt(x)}" y="{_fmt(y)}" z="{_fmt(z)}"/>\n'
                      for x, y, z in vertices[k:k + MESH_ROWS]).encode("utf-8")
    yield b"    </vertices>\n    <triangles>\n"
    for k in range(0, len(faces), MESH_ROWS):
        rows = faces[k:k + MESH_ROWS]
        more = extras[k:k + MESH_ROWS] if extras is not None else [b""] * len(rows)
        yield b"".join(f'     <triangle v1="{a}" v2="{b}" v3="{c}"'.encode("utf-8") + (b" " + e if e else b"") + b"/>\n"
                       for (a, b, c), e in zip(rows, more))
    yield b"    </triangles>\n   </mesh>\n  </object>\n"


def _write_archive(tmp: Path, zin, members, settings: str, tower_moved, sequence: str, head: bytes, kept: list,
                   view, tail: bytes, generated=()) -> None:
    """The preview archive at ``tmp``: every source member but the stale ones, the settings, tower and sequence
    rewritten, the main model streamed as its head, the kept spans of the source as they are, each of
    ``generated`` (chunks of a generated mesh object: ``_mesh_object``) and the new tail."""
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zout:
        for info in members:
            name = info.filename
            if STALE.match(name):
                continue
            target = zipfile.ZipInfo(name, info.date_time)
            target.compress_type = zipfile.ZIP_DEFLATED
            if name == "Metadata/model_settings.config":
                zout.writestr(target, settings.encode("utf-8"))
            elif name == "Metadata/project_settings.config" and tower_moved is not None:
                text = zin.read(info).decode("utf-8")
                zout.writestr(target, _move_tower(text, tower_moved).encode("utf-8"))
            elif name == "Metadata/filament_sequence.json":
                zout.writestr(target, sequence.encode("utf-8"))
            elif name == "3D/3dmodel.model":         # streamed: head, the kept spans as they are, the new tail
                with zout.open(target, "w", force_zip64=True) as handle:
                    handle.write(head)
                    for start, end in kept:
                        handle.write(view[start:end])
                    for chunks in generated:
                        for chunk in chunks:
                            handle.write(chunk)
                    handle.write(tail)
            else:                                  # streamed member to member: a large mesh is never held
                with zin.open(info) as src, zout.open(target, "w", force_zip64=True) as handle:
                    shutil.copyfileobj(src, handle, 1 << 20)


def write_assembled(project, poses: dict, out_path: str, title: str = "assembled preview",
                    bed_centre=None, object_level: bool = False, volume_poses: dict | None = None,
                    printable: bool = True, log=None) -> dict:
    """``project``: BambuProject (meshes loaded); ``poses``: object_id -> 4x4, assembled = pose @ mesh_local,
    or, with ``object_level``, assembled = pose @ component_matrix @ mesh_local (per volume).
    ``bed_centre`` defaults to the centre of the project's own ``printable_area`` (on a multi-nozzle printer, of the
    area every nozzle reaches); the report gives it as ``bed.preview_centre``. ``log``: progress at the
    XML and archive boundaries (the caller's log carries time and memory)."""
    log = log or (lambda *a: None)
    out = Path(out_path)
    if out.exists():
        raise FileExistsError(f"{out} exists; the source and prior versions are preserved")
    volume_poses = volume_poses or {}
    vols = [v for v in project.volumes if v.is_model and (v.object_id in poses or (v.object_id, v.part_id) in volume_poses)]

    def pose_of(v):
        if (v.object_id, v.part_id) in volume_poses:    # object split into separately placed pieces
            return volume_poses[(v.object_id, v.part_id)] @ v.component_matrix
        return (poses[v.object_id] @ v.component_matrix) if object_level else poses[v.object_id]
    full = {id(v): pose_of(v) for v in vols}
    allv = np.vstack([v.mesh.vertices @ full[id(v)][:3, :3].T + full[id(v)][:3, 3] for v in vols])
    lo, hi = allv.min(axis=0), allv.max(axis=0)
    shift = np.eye(4)
    shift[:3, 3] = [-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]]   # object frame: xy-centred, sits on z=0
    bed = _bed(project.settings)
    placed_by_caller = bed_centre is not None
    if bed_centre is None:
        bed_centre = bed["preview_centre"] if bed else (128.0, 128.0)
    tower = None
    tower_settings = _current_names(project.settings)
    with zipfile.ZipFile(project.path) as zin:          # plate 1's own sequence, which the preview plate keeps
        plate_sequence = dict(_source_plate_metadata(zin)).get("print_sequence")
    if str(plate_sequence or "").lower().replace("_", " ") in ("by layer", "by object"):
        tower_settings = {**tower_settings, "print_sequence": plate_sequence}
    if bed and printable and _flag(tower_settings, "enable_prime_tower"):
        from ..assembly.photos import painted
        tower = _tower(tower_settings, _print_filaments(tower_settings, vols, painted(project.path),
                                                       _retained_filaments(project.path)),
                       float(hi[2] - lo[2]))
    tower_report, tower_moved = None, None
    if tower is not None:
        tower_report = {"saved_anchor_mm": tower["anchor"].round(3).tolist(),
                        "estimated_size_mm": np.round(tower["size"], 3).tolist(),
                        "footprint_offsets_mm": [np.round(tower["lo"], 3).tolist(), np.round(tower["hi"], 3).tolist()],
                        "brim_mm": round(float(tower["brim"]), 3),
                        "evidence_label": "Bambu Studio's pre-slice tower estimate, recomputed; the slice decides"}
        placed = None if placed_by_caller else _clear_of_tower(bed, tower, hi - lo, np.asarray(bed_centre, float),
                                                               tower_settings)
        if placed is not None:
            bed_centre, anchor, moved = placed      # to the micrometre, as written (well inside TOWER_GAP_MM)
            bed_centre, anchor = [round(float(c), 3) for c in bed_centre], np.round(anchor, 3)
            # a compacted tower (no sparse layers) has toolhead and rod keep-outs, and supports their own
            # footprint, not estimated here: the preview is placed by the model's footprint, clear is not claimed
            notes = []
            if _compacted(tower_settings):
                notes.append("compacted tower (wipe_tower_no_sparse_layers): the slicer adds "
                             "toolhead and rod clearances not estimated here")
            if _supports_on(tower_settings):
                notes.append("supports on: support material can reach past the model's footprint, "
                             "which is all that is kept clear here")
            tower_report.update(anchor_mm=np.round(anchor, 3).tolist(), moved=moved,
                                clear=None if notes else True)
            if notes:
                tower_report["note"] = "; ".join(notes)
            tower_moved = anchor if moved else None
        else:
            tower_report.update(anchor_mm=tower["anchor"].round(3).tolist(), moved=False,
                                clear=None if placed_by_caller else False)
    build = np.eye(4)
    build[:3, 3] = [bed_centre[0], bed_centre[1], 0.0]
    # Some projects keep their mesh resources in the main member. Preserve those
    # resource blocks exactly; replacing the build must not remove their targets. The member is held once, as
    # bytes, and the kept spans are written from it as they are: never copied into one string
    with zipfile.ZipFile(project.path) as zin:
        data = zin.read("3D/3dmodel.model")
    log(f"writer: {len(vols)} parts; main model {len(data) / 2 ** 20:.1f}MB; building the XML")
    data, resource_bounds, objects, ids = _resource_layout(data)
    resource_start, resource_end, root_close_bounds = resource_bounds
    kept = []                                           # byte spans of the resources kept as they are
    cursor = resource_start
    for start, end, mesh, _ in objects:
        if not mesh:
            kept.append((cursor, start))
            cursor = end
    kept.append((cursor, resource_end))
    view = memoryview(data)
    embedded_before = sorted(hashlib.sha256(view[start:end]).hexdigest() for start, end, mesh, _ in objects if mesh)
    used_ids = set(ids) | {v.object_id for v in project.volumes}
    new_id = 1
    while new_id in used_ids:
        new_id += 1
    used_ids.add(new_id)
    # a part split from a kit plate (assembly.plates) is in no member: its mesh is written as a main-member object
    # of its own, under an id no resource uses
    own, nxt = {}, new_id
    for v in vols:
        if v.own_mesh:
            while nxt in used_ids:
                nxt += 1
            own[id(v)] = nxt
            used_ids.add(nxt)
    ns_core = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
    ns_prod = "http://schemas.microsoft.com/3dmanufacturing/production/2015/06"

    # every component must resolve the way Bambu Studio's importer looks it up: a main-member mesh by its id alone
    main_meshes = {oid for *_, mesh, oid in objects if mesh}
    unresolved = [v.part_id for v in vols if not v.own_mesh and v.member == MAIN_MODEL and v.part_id not in main_meshes]
    if unresolved:
        raise ValueError(f"components {unresolved} name no mesh object in {MAIN_MODEL}")
    comps, parts = [], []
    for v in vols:
        local = shift @ full[id(v)]
        # A mesh kept in the main member is referenced without p:path: Bambu Studio's importer keys main-member
        # objects under an empty path, so a self-path finds nothing and the preview imports with no geometry
        path = "" if v.member == MAIN_MODEL or v.own_mesh else f'p:path="/{v.member}" '
        pid = own.get(id(v), v.part_id)
        comps.append(f'   <component {path}objectid="{pid}" '
                     f'p:UUID="{uuid.uuid4()}" transform="{transform12(local)}"/>')
        so = v.source_offset if v.source_offset is not None else np.zeros(3)
        parts.append(
            f'    <part id="{pid}" subtype="normal_part">\n'
            f'      <metadata key="name" value={quoteattr(v.name)}/>\n'
            f'      <metadata key="matrix" value="{matrix16(local)}"/>\n'
            f'      <metadata key="source_object_id" value="0"/>\n      <metadata key="source_volume_id" value="0"/>\n'
            f'      <metadata key="source_offset_x" value="{_fmt(so[0])}"/>\n'
            f'      <metadata key="source_offset_y" value="{_fmt(so[1])}"/>\n'
            f'      <metadata key="source_offset_z" value="{_fmt(so[2])}"/>\n'
            f'      <metadata key="extruder" value="{v.extruder}"/>\n'
            f'    </part>')

    with zipfile.ZipFile(project.path) as zin:
        # Keep the resources opening tag, including namespace declarations used
        # by retained children. Preserve its qualified closing name as well.
        head = data[:resource_start].decode("utf-8")
        resources_close = data[resource_end:data.index(b">", resource_end) + 1].decode("utf-8")
        root_close = data[root_close_bounds[0]:root_close_bounds[1]].decode("utf-8")
        head = re.sub(r'\s*<metadata name="Thumbnail_(Middle|Small)">[^<]*</metadata>', "", head)
        head = re.sub(r'(<metadata name="Title">)([^<]*)(</metadata>)',
                      lambda m: m.group(1) + m.group(2) + " (" + escape(title) + ")" + m.group(3), head)
        head = (head + "\n").encode("utf-8")
        # a kit plate's parts keep each triangle's painting: read once per plate resource, then picked per part
        sources = {}
        for v in vols:
            if id(v) in own and v.plate_faces is not None and v.plate_faces[:2] not in sources:
                sources[v.plate_faces[:2]] = _triangle_extras(zin, *v.plate_faces[:2])

        def extras_of(v):
            whole = sources.get(v.plate_faces[:2]) if v.plate_faces is not None else None
            return None if whole is None else [whole[i] for i in v.plate_faces[2]]
        generated = [(own[id(v)], v) for v in vols if id(v) in own]
        tail = ("\n" + f'  <object xmlns="{ns_core}" xmlns:p="{ns_prod}" id="{new_id}" p:UUID="{uuid.uuid4()}" type="model">\n   <components>\n'
                + "\n".join(comps) + "\n   </components>\n  </object>\n " + resources_close + f'\n <build xmlns="{ns_core}" xmlns:p="{ns_prod}">\n'
                f'  <item objectid="{new_id}" p:UUID="{uuid.uuid4()}" transform="{transform12(build)}" printable="{int(printable)}"/>\n'
                " </build>\n" + root_close + "\n").encode("utf-8")
        model_size = len(head) + sum(e - s_ for s_, e in kept) + len(tail) + sum(
            100 * len(v.mesh.vertices) + 60 * len(v.mesh.faces) for _, v in generated)   # generated: estimated
        n_ext = len(project.settings.get("filament_colour") or [1])
        plate_meta = _source_plate_metadata(zin) or [("locked", "false"), ("filament_map_mode", "Auto For Flush"),
                                                     ("filament_maps", " ".join(["1"] * n_ext))]
        settings = ('<?xml version="1.0" encoding="UTF-8"?>\n<config>\n'
                    f'  <object id="{new_id}">\n    <metadata key="name" value={quoteattr(title)}/>\n'
                    '    <metadata key="extruder" value="1"/>\n' + "\n".join(parts) + "\n  </object>\n"
                    '  <plate>\n    <metadata key="plater_id" value="1"/>\n    <metadata key="plater_name" value="assembly preview"/>\n'
                    + "".join(f'    <metadata key={quoteattr(k)} value={quoteattr(v)}/>\n' for k, v in plate_meta) +
                    '    <model_instance>\n'
                    f'      <metadata key="object_id" value="{new_id}"/>\n'
                    '      <metadata key="instance_id" value="0"/>\n      <metadata key="identify_id" value="1"/>\n'
                    '    </model_instance>\n  </plate>\n</config>\n')
        sequence = json.dumps({"plate_1": {"nozzle_sequence": [], "optimal_assignment": [], "sequence": []}})
        members = zin.infolist()
        log(f"writer: XML {model_size / 2 ** 20:.1f}MB, settings {len(settings) / 2 ** 20:.1f}MB; archive "
            f"{len(members)} members, {sum(i.file_size for i in members) / 2 ** 20:.0f}MB uncompressed")
        # written beside the target and renamed: a run killed mid-archive leaves no truncated preview behind
        tmp = temp_beside(out, ".tmp")
        try:
            _write_archive(tmp, zin, members, settings, tower_moved, sequence, head, kept, view, tail,
                           # built as the archive reaches each part: one part's extras held at a time
                           (_mesh_object(oid, v.mesh, ns_core, ns_prod, extras_of(v)) for oid, v in generated))
            commit_new(tmp, out)                        # never over a preview another run wrote meanwhile
        finally:
            if tmp.exists():
                tmp.unlink()
    view.release()
    del data, view
    log(f"writer: archive written ({out.stat().st_size / 2 ** 20:.1f}MB); comparing its members with the source")
    cmp_ = compare(inspect(project.path), inspect(out), [])
    mesh_members = [n for n in cmp_["changed"] if n.startswith("3D/Objects/")]
    with zipfile.ZipFile(out) as zout:
        embedded_same = embedded_before == _embedded_mesh_hashes(zout.read("3D/3dmodel.model"))
    return {
        "output": source_record(out),
        "object_id": new_id,
        "build_item_printable": printable,
        "parts": len(vols),
        "assembled_extents_mm": (hi - lo).round(3).tolist(),
        # the full bed's centre beside its size; where the preview was placed (on a multi-nozzle printer, the
        # centre of the area every nozzle reaches) apart from it
        "bed": {"centre": bed["centre"] if bed else None, "size_mm": bed["size"] if bed else None,
                "preview_centre": [float(c) for c in bed_centre], "height_mm": bed["height"] if bed else None,
                "fits": _fits(bed, np.asarray(bed_centre, float), hi - lo) if bed else None},
        # the slicer's prime tower and the preview kept apart: where the tower is, and whether it was moved
        "prime_tower": tower_report,
        "changed_members": cmp_["changed"],
        "removed_members": cmp_["removed"],
        "mesh_members_byte_identical": not mesh_members,
        # main-member meshes are referenced without p:path (Studio resolves a self-path to nothing), others with it
        "component_references": {"main_member": sum(v.member == MAIN_MODEL or v.own_mesh for v in vols),
                                 "external_members": sum(v.member != MAIN_MODEL and not v.own_mesh for v in vols)},
        "mesh_members_scope": "3D/Objects/* only; embedded mesh resources compared separately",
        "embedded_mesh_resources_byte_identical": embedded_same,
        "mesh_resources_byte_identical": not mesh_members and embedded_same,
        "note": "assembly preview for inspection; not a print file",
    }
