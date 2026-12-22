"""Synthetic fixtures: no network, no external tools, no proprietary files."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from p3d.mesh.io import write_stl
from p3d.mesh.model import Mesh


def temp_dir(test) -> Path:
    """A new temporary directory, removed with everything in it when ``test`` (a TestCase) finishes."""
    path = Path(tempfile.mkdtemp())
    test.addCleanup(shutil.rmtree, path, ignore_errors=True)
    return path


def box(size=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0)) -> Mesh:
    sx, sy, sz = size
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
    v = v * np.array([sx, sy, sz]) + np.array(origin)
    f = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                  [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    return Mesh(v, f)


def write_box_stl(path, size=(10, 20, 30), origin=(0, 0, 0)) -> Path:
    write_stl(box(size, origin), path)
    return Path(path)


def _model_xml(mesh: Mesh, oid: int, name: str, extra_objects="", build="") -> str:
    verts = "".join(f'<vertex x="{x}" y="{y}" z="{z}"/>' for x, y, z in mesh.vertices)
    tris = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in mesh.faces)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
        'xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06">'
        f'<resources><object id="{oid}" name="{name}" type="model"><mesh><vertices>{verts}</vertices>'
        f'<triangles>{tris}</triangles></mesh></object>{extra_objects}</resources>{build}</model>'
    )


def write_bambu_like_3mf(path, parts=(("A", (10, 10, 10), (0, 0, 0)), ("B", (10, 10, 5), (0, 0, 10))),
                         offsets_coherent=True) -> Path:
    """A Bambu-style 3MF: main model with components pointing at 3D/Objects/*.model."""
    path = Path(path)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>')
        z.writestr("_rels/.rels", '<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
        objects, items, settings, assembly = "", "", "", ""
        for i, (name, size, origin) in enumerate(parts, start=1):
            mesh = box(size)
            centre = np.array(size) / 2.0
            mesh.vertices = mesh.vertices - centre  # locally centred mesh, as Bambu stores it
            z.writestr(f"3D/Objects/object_{i}.model", _model_xml(mesh, 1, name))
            top = 100 + i
            objects += (f'<object id="{top}" type="model"><components>'
                        f'<component p:path="/3D/Objects/object_{i}.model" objectid="1"/></components></object>')
            tx, ty, tz = (origin[0] + centre[0], origin[1] + centre[1], origin[2] + centre[2])
            items += f'<item objectid="{top}" transform="1 0 0 0 1 0 0 0 1 {tx} {ty} {tz}"/>'
            settings += (f'<object id="{top}"><metadata key="name" value="{name}"/>'
                         f'<metadata key="extruder" value="{i}"/></object>')
            off = (tx, ty, tz) if offsets_coherent else (0, 0, 0)
            assembly += (f'<assemble_item object_id="{top}" instance_id="0" '
                         f'transform="1 0 0 0 1 0 0 0 1 {tx} {ty} {tz}" offset="{off[0]} {off[1]} {off[2]}"/>')
        z.writestr("3D/3dmodel.model",
                   '<?xml version="1.0"?><model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
                   'xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06">'
                   f'<resources>{objects}</resources><build>{items}</build></model>')
        z.writestr("Metadata/model_settings.config", f'<?xml version="1.0"?><config>{settings}<assemble>{assembly}</assemble></config>')
        z.writestr("Metadata/project_settings.config", '{"layer_height": "0.2"}')
        z.writestr("Metadata/slice_info.config", '<config/>')
    return path


GCODE = """; HEADER_BLOCK_START
; BambuStudio 02.08.02.61
; total layer number: 3
; HEADER_BLOCK_END
; CONFIG_BLOCK_START
; layer_height = 0.2
; wall_loops = 2
; nozzle_diameter = 0.4
; filament_colour = #FF0000;#00FF00
; CONFIG_BLOCK_END
M104 S220
T0
; layer num/total_layer_count: 1/3
; FEATURE: Bottom surface
G1 X0 Y0 Z0.2 F3000
G1 X10 Y0 E0.5
G1 X10 Y10 E0.5
; FEATURE: Outer wall
G1 X0 Y10 E0.5
G1 X0.1 Y10.1 E0.01
; layer num/total_layer_count: 2/3
; FEATURE: Support
G1 X0 Y0 Z0.4
G1 X5 Y0 E0.3
T1
; FEATURE: Support interface
G1 X5 Y5 E0.3
; layer num/total_layer_count: 3/3
; FEATURE: Top surface
G1 X0 Y0 Z0.6
G1 X10 Y0 E0.5
"""


def write_gcode(path, text=GCODE) -> Path:
    Path(path).write_text(text, encoding="utf-8")
    return Path(path)


def write_gcode_3mf(path, gcode=GCODE, plate=1) -> Path:
    data = gcode.encode()
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"Metadata/plate_{plate}.gcode", data)
        z.writestr(f"Metadata/plate_{plate}.gcode.md5", hashlib.md5(data).hexdigest().upper())
        z.writestr("3D/3dmodel.model", '<model/>')
    return Path(path)


def grid_box(size, origin=(0, 0, 0), n=6) -> Mesh:
    """Closed box whose faces are subdivided n x n (so point-sampling methods have surface to work with)."""
    sx, sy, sz = size
    ox, oy, oz = origin
    verts, faces = [], []

    def face(p0, du, dv, flip):
        base = len(verts)
        for i in range(n + 1):
            for j in range(n + 1):
                verts.append(np.array(p0) + du * i / n + dv * j / n)
        for i in range(n):
            for j in range(n):
                a, b, c, d = base + i * (n + 1) + j, base + (i + 1) * (n + 1) + j, base + (i + 1) * (n + 1) + j + 1, base + i * (n + 1) + j + 1
                faces.extend([[a, c, b], [a, d, c]] if flip else [[a, b, c], [a, c, d]])

    X, Y, Z = np.array([sx, 0, 0.]), np.array([0, sy, 0.]), np.array([0, 0, sz])
    o = np.array([ox, oy, oz], float)
    face(o, X, Y, True); face(o + Z, X, Y, False)
    face(o, X, Z, False); face(o + Y, X, Z, True)
    face(o, Y, Z, True); face(o + X, Y, Z, False)
    return Mesh(np.array(verts), np.array(faces)).merged()


def cylinder(radius=5.0, height=10.0, n=48, axis=2) -> Mesh:
    """Closed cylinder centred at the origin along ``axis`` (0=x, 1=y, 2=z)."""
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([radius * np.cos(ang), radius * np.sin(ang)], 1)
    bottom = np.column_stack([ring, np.full(n, -height / 2)])
    top = np.column_stack([ring, np.full(n, height / 2)])
    v = np.vstack([bottom, top, [[0, 0, -height / 2]], [[0, 0, height / 2]]])
    f = []
    for i in range(n):
        j = (i + 1) % n
        f += [[i, j, n + j], [i, n + j, n + i], [2 * n, j, i], [2 * n + 1, n + i, n + j]]
    v = np.roll(v, shift=axis - 2, axis=1)
    return Mesh(v, np.array(f))


def centred(mesh: Mesh) -> Mesh:
    """Mesh-local frame as Bambu Studio stores it: bounding-box centre at the origin."""
    m = mesh.copy()
    m.vertices = m.vertices - ((m.bounds[0] + m.bounds[1]) / 2)
    return m


def _mat3mf(m) -> str:
    return " ".join(f"{m[r, c]:.9g}" for c in range(4) for r in range(3))


def write_saved_assembly_3mf(path, objects) -> Path:
    """A Bambu-style project with a saved assembly view.

    ``objects``: list of dicts: ``id``, ``parts`` = [(mesh_local, component 4x4, subtype[, name])], ``saved`` = 4x4
    assembly-view transform, ``offset`` = xyz, optional ``source`` = the source offset recorded on every part.
    Build items put every object somewhere on plate 1.
    """
    path = Path(path)
    resources, items, config, assemble, rels = [], [], [], [], []
    next_sub = 1000
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for k, obj in enumerate(objects):
            member = f"3D/Objects/object_{obj['id']}.model"
            subs, comps, parts_cfg = [], [], []
            for part in obj["parts"]:
                mesh, comp, subtype = part[:3]
                pname = part[3] if len(part) > 3 else None
                next_sub += 1
                verts = "".join(f'<vertex x="{x:.9g}" y="{y:.9g}" z="{zz:.9g}"/>' for x, y, zz in mesh.vertices)
                tris = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in mesh.faces)
                subs.append(f'<object id="{next_sub}" type="model"><mesh><vertices>{verts}</vertices>'
                            f'<triangles>{tris}</triangles></mesh></object>')
                comps.append(f'<component p:path="/{member}" objectid="{next_sub}" transform="{_mat3mf(comp)}"/>')
                src = "".join(f'<metadata key="source_offset_{a}" value="{x:.9g}"/>'
                              for a, x in zip("xyz", obj["source"])) if obj.get("source") is not None else ""
                parts_cfg.append(f'<part id="{next_sub}" subtype="{subtype}"><metadata key="name" value="{pname or f"p{next_sub}"}"/>'
                                 f'<metadata key="extruder" value="1"/>{src}</part>')
            z.writestr(member, '<?xml version="1.0"?><model unit="millimeter" '
                       'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"><resources>'
                       + "".join(subs) + "</resources><build/></model>")
            rels.append(member)
            resources.append(f'<object id="{obj["id"]}" type="model"><components>{"".join(comps)}</components></object>')
            items.append(f'<item objectid="{obj["id"]}" transform="1 0 0 0 1 0 0 0 1 {20 + 25 * k} 100 20" printable="1"/>')
            config.append(f'<object id="{obj["id"]}"><metadata key="name" value="{obj.get("name") or "o" + str(obj["id"])}"/>'
                          f'<metadata key="extruder" value="1"/>{"".join(parts_cfg)}</object>')
            off = " ".join(f"{x:.9g}" for x in obj["offset"])
            assemble.append(f'<assemble_item object_id="{obj["id"]}" instance_id="0" '
                            f'transform="{_mat3mf(obj["saved"])}" offset="{off}"/>')
        z.writestr("3D/3dmodel.model",
                   '<?xml version="1.0"?><model unit="millimeter" '
                   'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
                   'xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06">'
                   f'<resources>{"".join(resources)}</resources><build>{"".join(items)}</build></model>')
        plate = "".join(f'<model_instance><metadata key="object_id" value="{o["id"]}"/>'
                        '<metadata key="instance_id" value="0"/></model_instance>' for o in objects)
        z.writestr("Metadata/model_settings.config",
                   f'<?xml version="1.0"?><config>{"".join(config)}<plate><metadata key="plater_id" value="1"/>'
                   f'{plate}</plate><assemble>{"".join(assemble)}</assemble></config>')
        z.writestr("Metadata/project_settings.config", '{"layer_height": "0.2"}')
        if any(o.get("cut") for o in objects):          # Studio's cut record: objects numbered in resource order
            rows = "".join(
                f'<object id="{k + 1}"><cut_id id="{o["cut"]["cut_id"]}" check_sum="1" '
                f'connectors_cnt="{len(o["cut"].get("connectors", []))}"/><connectors>'
                + "".join(f'<connector volume_id="{v}" type="1" radius="5" height="6"/>' for v in o["cut"].get("connectors", []))
                + "</connectors></object>" for k, o in enumerate(objects) if o.get("cut"))
            z.writestr("Metadata/cut_information.xml", f'<?xml version="1.0"?><objects>{rows}</objects>')
    return path


def blocks(solid: np.ndarray, cell: float = 1.0) -> Mesh:
    """The closed surface of a boolean voxel grid's filled cells (``cell`` mm each, the grid's corner at the origin):
    shapes such as a hollow with a hole into it, which boxes cannot make."""
    corners = {0: [(0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)], 1: [(0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 0, 0)],
               2: [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]}
    v, f = [], []
    pad = np.pad(solid, 1)
    for ax in range(3):
        for side in (0, 1):
            nb = np.roll(pad, -1 if side else 1, axis=ax)
            for idx in np.argwhere(pad & ~nb):
                q = np.array(corners[ax], float)
                q[:, ax] += side
                n = len(v)
                v.extend((idx - 1 + q) * cell)
                f.extend([[n, n + 1, n + 2], [n, n + 2, n + 3]] if side else [[n, n + 2, n + 1], [n, n + 3, n + 2]])
    return Mesh(np.array(v), np.array(f))
