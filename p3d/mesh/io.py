"""Read STL (binary/ASCII), OBJ, PLY, 3MF and glTF/GLB into transformed, named ``Part`` objects.

glTF coordinates are used as stored. The format's nominal unit is metres, but 3D-printing exporters
usually write millimetres: check the reported extents before trusting dimensions from a GLB.
"""

from __future__ import annotations

import base64
import json
import posixpath
import re
import struct
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .model import Mesh

UNIT_TO_MM = {"micron": 0.001, "millimeter": 1.0, "centimeter": 10.0, "inch": 25.4, "foot": 304.8, "meter": 1000.0}


@dataclass
class Part:
    name: str
    mesh: Mesh


class UnsupportedFormat(ValueError):
    pass


# -- helpers ---------------------------------------------------------------------------
def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def transform_from_3mf(text: str | None) -> np.ndarray:
    """3MF 12-value row-vector transform -> 4x4 column-vector matrix."""
    if not text:
        return np.eye(4)
    values = np.array([float(x) for x in text.replace(",", " ").split()])
    if len(values) != 12:
        raise ValueError(f"3MF transform needs 12 numbers, got {len(values)}")
    rows = values.reshape(4, 3)
    matrix = np.eye(4)
    matrix[:3, :3] = rows[:3].T
    matrix[:3, 3] = rows[3]
    return matrix


def parse_transform(text: str | None) -> np.ndarray:
    """Accept a 12-value 3MF transform or 16 row-major matrix values."""
    if not text:
        return np.eye(4)
    values = np.array([float(x) for x in text.replace(",", " ").split()])
    if len(values) == 12:
        return transform_from_3mf(text)
    if len(values) == 16:
        return values.reshape(4, 4)
    raise ValueError("Transforms must contain 12 3MF values or 16 row-major matrix values")


# -- STL / OBJ / PLY ---------------------------------------------------------------------
def _read_stl(data: bytes) -> Mesh:
    if len(data) >= 84:
        count = struct.unpack("<I", data[80:84])[0]
        if len(data) == 84 + 50 * count:
            rec = np.frombuffer(
                data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=count, offset=84
            )
            return Mesh(rec["v"].reshape(-1, 3).astype(np.float64), np.arange(count * 3).reshape(-1, 3))
    text = data.decode("utf-8", errors="replace")
    nums = re.findall(r"vertex\s+(\S+)\s+(\S+)\s+(\S+)", text)
    if not nums:
        raise ValueError("no STL facets found")
    vertices = np.array(nums, dtype=np.float64)
    if len(vertices) % 3:
        raise ValueError("ASCII STL vertex count is not a multiple of 3")
    return Mesh(vertices, np.arange(len(vertices)).reshape(-1, 3))


def _read_obj(data: bytes) -> Mesh:
    verts, faces = [], []
    for line in data.decode("utf-8", errors="replace").splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v":
            verts.append([float(x) for x in parts[1:4]])
        elif parts[0] == "f":
            idx = []
            for token in parts[1:]:
                i = int(token.split("/")[0])
                idx.append(i - 1 if i > 0 else len(verts) + i)
            for k in range(1, len(idx) - 1):
                faces.append([idx[0], idx[k], idx[k + 1]])
    return Mesh(np.array(verts).reshape(-1, 3), np.array(faces, dtype=np.int64).reshape(-1, 3))


_PLY_TYPES = {"char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2", "int": "i4", "uint": "u4",
              "float": "f4", "double": "f8", "int8": "i1", "uint8": "u1", "int16": "i2", "uint16": "u2",
              "int32": "i4", "uint32": "u4", "float32": "f4", "float64": "f8"}


def _read_ply(data: bytes) -> Mesh:
    end = data.index(b"end_header") + len(b"end_header")
    while data[end:end + 1] in (b"\r", b"\n"):
        end += 1
        if data[end - 1:end] == b"\n":
            break
    header = data[:end].decode("ascii", errors="replace").splitlines()
    fmt, elements = "ascii", []
    for line in header:
        p = line.split()
        if not p:
            continue
        if p[0] == "format":
            fmt = p[1]
        elif p[0] == "element":
            elements.append({"name": p[1], "count": int(p[2]), "props": []})
        elif p[0] == "property" and elements:
            elements[-1]["props"].append(p[1:])
    body = data[end:]
    verts = faces = None
    if fmt == "ascii":
        rows = body.decode("ascii", errors="replace").split("\n")
        cursor = 0
        for el in elements:
            chunk = [r.split() for r in rows[cursor:cursor + el["count"]]]
            cursor += el["count"]
            if el["name"] == "vertex":
                names = [p[-1] for p in el["props"]]
                verts = np.array([[float(r[names.index(a)]) for a in "xyz"] for r in chunk])
            elif el["name"] == "face":
                faces = []
                for r in chunk:
                    n = int(r[0]); idx = [int(x) for x in r[1:1 + n]]
                    faces += [[idx[0], idx[k], idx[k + 1]] for k in range(1, n - 1)]
    elif fmt.startswith("binary_little_endian"):
        cursor = 0
        for el in elements:
            if all(p[0] != "list" for p in el["props"]):
                dt = np.dtype([(p[-1], "<" + _PLY_TYPES[p[0]]) for p in el["props"]])
                arr = np.frombuffer(body, dtype=dt, count=el["count"], offset=cursor)
                cursor += dt.itemsize * el["count"]
                if el["name"] == "vertex":
                    verts = np.stack([arr[a].astype(np.float64) for a in "xyz"], axis=1)
            else:
                faces = []
                for _ in range(el["count"]):
                    for p in el["props"]:
                        if p[0] == "list":
                            ct, it = "<" + _PLY_TYPES[p[1]], "<" + _PLY_TYPES[p[2]]
                            n = int(np.frombuffer(body, dtype=ct, count=1, offset=cursor)[0])
                            cursor += np.dtype(ct).itemsize
                            idx = np.frombuffer(body, dtype=it, count=n, offset=cursor).tolist()
                            cursor += np.dtype(it).itemsize * n
                            if el["name"] == "face":
                                faces += [[idx[0], idx[k], idx[k + 1]] for k in range(1, n - 1)]
                        else:
                            cursor += np.dtype("<" + _PLY_TYPES[p[0]]).itemsize
    else:
        raise UnsupportedFormat(f"PLY format {fmt!r} is not supported natively")
    if verts is None:
        raise ValueError("PLY has no vertex element")
    return Mesh(verts, np.array(faces if faces else [], dtype=np.int64).reshape(-1, 3))


# -- 3MF ---------------------------------------------------------------------------------
PROD_PATH = "{http://schemas.microsoft.com/3dmanufacturing/production/2015/06}path"


def _member_of(el, member: str) -> str:
    """The model member an item or component's object lives in (production p:path, else `member`)."""
    return el.attrib.get(PROD_PATH, member)


def _in_mm(matrix: np.ndarray, unit: float) -> np.ndarray:
    """A transform written in a model member's unit, made to act on millimetres."""
    if unit == 1.0:
        return matrix
    matrix = matrix.copy()
    matrix[:3, 3] *= unit
    return matrix


def _read_3mf(path: Path) -> list[Part]:
    parts: list[Part] = []
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        root_member = "3D/3dmodel.model"
        if "_rels/.rels" in names:
            for rel in ET.fromstring(z.read("_rels/.rels")):
                if rel.attrib.get("Type", "").endswith("/3dmodel"):
                    root_member = rel.attrib["Target"].lstrip("/")
        cache: dict[str, tuple[dict, float]] = {}

        def load_model(member: str):
            member = posixpath.normpath(member.lstrip("/"))
            if member not in cache:
                root = ET.fromstring(z.read(member))
                unit = UNIT_TO_MM.get(root.attrib.get("unit", "millimeter"), 1.0)
                objs = {}
                for res in root:
                    if _local(res.tag) == "resources":
                        for obj in res:
                            if _local(obj.tag) == "object":
                                objs[obj.attrib["id"]] = obj
                cache[member] = (objs, unit, root)
            return cache[member]

        def mesh_of(obj) -> Mesh | None:
            for child in obj:
                if _local(child.tag) == "mesh":
                    vs, ts = [], []
                    for sect in child:
                        if _local(sect.tag) == "vertices":
                            vs = [[float(v.attrib["x"]), float(v.attrib["y"]), float(v.attrib["z"])] for v in sect]
                        elif _local(sect.tag) == "triangles":
                            ts = [[int(t.attrib["v1"]), int(t.attrib["v2"]), int(t.attrib["v3"])] for t in sect]
                    return Mesh(np.array(vs), np.array(ts, dtype=np.int64))
            return None

        def expand(member: str, object_id: str, matrix: np.ndarray, label: str, depth=0):
            objs, unit, _ = load_model(member)
            obj = objs[object_id]
            name = obj.attrib.get("name") or f"object{object_id}"
            label = f"{label}/{name}" if label else name
            mesh = mesh_of(obj)
            if mesh is not None and len(mesh.faces):
                m = mesh.copy()
                m.vertices = m.vertices * unit          # a new array: identity-keyed mesh caches stay valid
                m.apply_transform(matrix)               # `matrix` acts on millimetres
                parts.append(Part(label, m))
            for child in obj:
                if _local(child.tag) == "components":
                    for comp in child:
                        sub_member = _member_of(comp, member)
                        if depth > 16:
                            raise ValueError("3MF component nesting too deep")
                        expand(sub_member, comp.attrib["objectid"],
                               matrix @ _in_mm(transform_from_3mf(comp.attrib.get("transform")), unit), label,
                               depth + 1)

        objs, unit, root = load_model(root_member)
        for res in root:
            if _local(res.tag) == "build":
                for item in res:
                    if _local(item.tag) == "item":
                        expand(_member_of(item, root_member), item.attrib["objectid"],
                               _in_mm(transform_from_3mf(item.attrib.get("transform")), unit), "")
    return parts


# -- public entry points -------------------------------------------------------------------
# -- glTF 2.0 / GLB ----------------------------------------------------------------------
GLTF_COMPONENTS = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
GLTF_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _gltf_accessor(doc: dict, buffers: list[bytes], index: int) -> np.ndarray:
    acc = doc["accessors"][index]
    if "bufferView" not in acc or acc.get("sparse"):
        raise UnsupportedFormat("glTF sparse or buffer-less accessors are not supported")
    view = doc["bufferViews"][acc["bufferView"]]
    dtype = np.dtype(GLTF_COMPONENTS[acc["componentType"]])
    width = GLTF_WIDTH[acc["type"]]
    data = buffers[view["buffer"]]
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = view.get("byteStride") or dtype.itemsize * width
    count = acc["count"]
    raw = np.frombuffer(data, dtype=np.uint8, count=stride * (count - 1) + dtype.itemsize * width, offset=start)
    rows = np.lib.stride_tricks.as_strided(raw, shape=(count, dtype.itemsize * width), strides=(stride, 1))
    return np.ascontiguousarray(rows).view(dtype).reshape(count, width).astype(np.float64 if dtype.kind == "f" else np.int64)


def _gltf_node_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=float).reshape(4, 4).T  # glTF stores column-major
    m = np.eye(4)
    x, y, z, w = node.get("rotation", [0, 0, 0, 1])
    rot = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m[:3, :3] = rot * np.array(node.get("scale", [1, 1, 1]), dtype=float)
    m[:3, 3] = node.get("translation", [0, 0, 0])
    return m


def _read_gltf(doc: dict, buffers: list[bytes], stem: str) -> list[Part]:
    parts: list[Part] = []

    def visit(ni: int, parent: np.ndarray, depth: int = 0):
        if depth > 64:
            raise ValueError("glTF node hierarchy too deep or cyclic")
        node = doc["nodes"][ni]
        world = parent @ _gltf_node_matrix(node)
        if "mesh" in node:
            mesh = doc["meshes"][node["mesh"]]
            for k, prim in enumerate(mesh.get("primitives", [])):
                if prim.get("mode", 4) != 4:
                    continue  # points/lines/strips carry no printable solid
                v = _gltf_accessor(doc, buffers, prim["attributes"]["POSITION"])
                f = (_gltf_accessor(doc, buffers, prim["indices"]).reshape(-1) if "indices" in prim
                     else np.arange(len(v)))
                name = node.get("name") or mesh.get("name") or f"{stem}-mesh{node['mesh']}"
                label = name if len(mesh.get("primitives", [])) == 1 else f"{name}#{k}"
                parts.append(Part(label, Mesh(v, f.reshape(-1, 3)).apply_transform(world)))
        for child in node.get("children", []):
            visit(child, world, depth + 1)

    scenes = doc.get("scenes") or [{"nodes": list(range(len(doc.get("nodes", []))))}]
    for root in scenes[doc.get("scene", 0)].get("nodes", []):
        visit(root, np.eye(4))
    return parts


def _gltf_buffers(doc: dict, base: Path, glb_bin: bytes | None) -> list[bytes]:
    out = []
    for i, buf in enumerate(doc.get("buffers", [])):
        uri = buf.get("uri")
        if uri is None:
            if glb_bin is None:
                raise ValueError(f"glTF buffer {i} has no data")
            out.append(glb_bin)
        elif uri.startswith("data:"):
            out.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            target = (base / uri).resolve()
            if base.resolve() not in target.parents:
                raise ValueError(f"glTF buffer {uri!r} points outside the model's directory")
            out.append(target.read_bytes())
    return out


def _read_glb(path: Path) -> list[Part]:
    data = path.read_bytes()
    if len(data) < 20:
        raise ValueError(f"{path.name}: truncated GLB")
    magic, version, _ = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF" or version != 2:
        raise UnsupportedFormat("only binary glTF 2.0 (.glb) is supported")
    offset, doc, binary = 12, None, None
    while offset + 8 <= len(data):
        length, kind = struct.unpack_from("<I4s", data, offset)
        chunk = data[offset + 8: offset + 8 + length]
        if kind == b"JSON":
            doc = json.loads(chunk)
        elif kind == b"BIN\x00":
            binary = chunk
        offset += 8 + length
    if doc is None:
        raise ValueError("GLB has no JSON chunk")
    return _read_gltf(doc, _gltf_buffers(doc, path.parent, binary), path.stem)


def load_parts(path) -> list[Part]:
    """Load every mesh in a file with all transforms applied (world/build frame)."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".3mf":
        parts = _read_3mf(p)
    elif ext == ".stl":
        parts = [Part(p.name, _read_stl(p.read_bytes()))]
    elif ext == ".obj":
        parts = [Part(p.name, _read_obj(p.read_bytes()))]
    elif ext == ".ply":
        parts = [Part(p.name, _read_ply(p.read_bytes()))]
    elif ext == ".glb":
        parts = _read_glb(p)
    elif ext == ".gltf":
        doc = json.loads(p.read_text(encoding="utf-8"))
        parts = _read_gltf(doc, _gltf_buffers(doc, p.parent, None), p.stem)
    else:
        raise UnsupportedFormat(
            f"{ext or 'this file type'} is not readable natively (STL, OBJ, PLY, 3MF, GLB/glTF are). "
            "Convert it first, for example with OpenSCAD import/export."
        )
    if not parts:
        raise ValueError(f"No mesh geometry found in {path}")
    return parts


def load_combined(path) -> Mesh:
    return Mesh.concatenate([p.mesh for p in load_parts(path)])


def write_stl(mesh: Mesh, path, name: str = "p3d") -> None:
    """Binary STL writer (used for tests and derived comparison artifacts only)."""
    t = mesh.triangles.astype("<f4")
    n = mesh.face_normals.astype("<f4")
    rec = np.zeros(len(t), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["n"], rec["v"] = n, t
    with open(path, "wb") as fh:
        fh.write(name.encode()[:80].ljust(80, b"\0"))
        fh.write(struct.pack("<I", len(t)))
        fh.write(rec.tobytes())
