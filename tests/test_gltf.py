import base64
import json
import struct
import unittest
from pathlib import Path

import numpy as np

from p3d.mesh.io import load_parts
from tests.helpers import box, temp_dir


def gltf_doc(mesh, nodes, uri=None):
    v = mesh.vertices.astype("<f4").tobytes()
    i = mesh.faces.astype("<u2").tobytes()
    blob = v + i
    buf = {"byteLength": len(blob)} | ({"uri": uri(blob)} if uri else {})
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": nodes,
           "meshes": [{"name": "cube", "primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
           "buffers": [buf],
           "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(v)},
                           {"buffer": 0, "byteOffset": len(v), "byteLength": len(i)}],
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(mesh.vertices), "type": "VEC3"},
                         {"bufferView": 1, "componentType": 5123, "count": mesh.faces.size, "type": "SCALAR"}]}
    return doc, blob


def write_glb(path, doc, blob):
    js = json.dumps(doc).encode()
    js += b" " * (-len(js) % 4)
    blob += b"\0" * (-len(blob) % 4)
    body = struct.pack("<I4s", len(js), b"JSON") + js + struct.pack("<I4s", len(blob), b"BIN\0") + blob
    Path(path).write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body)


class GltfTests(unittest.TestCase):
    def test_glb_with_node_hierarchy(self):
        m = box((10, 20, 30))
        nodes = [{"name": "root", "translation": [100, 0, 0], "children": [1]},
                 {"name": "part", "mesh": 0, "scale": [2, 2, 2], "rotation": [0, 0, 0.7071067811865476, 0.7071067811865476]}]
        doc, blob = gltf_doc(m, nodes)
        path = temp_dir(self) / "m.glb"
        write_glb(path, doc, blob)
        parts = load_parts(path)
        self.assertEqual([p.name for p in parts], ["part"])
        lo, hi = parts[0].mesh.bounds
        np.testing.assert_allclose(hi - lo, [40, 20, 60], atol=1e-4)   # 90 deg about Z swaps X/Y, then x2
        np.testing.assert_allclose(lo[0], 100 - 40, atol=1e-4)
        self.assertTrue(parts[0].mesh.topology()["is_watertight"])

    def test_gltf_with_embedded_buffer(self):
        m = box((5, 5, 5))
        doc, _ = gltf_doc(m, [{"mesh": 0}], uri=lambda b: "data:application/octet-stream;base64," + base64.b64encode(b).decode())
        path = temp_dir(self) / "m.gltf"
        path.write_text(json.dumps(doc))
        self.assertAlmostEqual(float(load_parts(path)[0].mesh.volume), 125.0, places=3)

    def test_external_buffer_cannot_escape_directory(self):
        m = box((5, 5, 5))
        doc, _ = gltf_doc(m, [{"mesh": 0}], uri=lambda b: "../../etc/passwd")
        path = temp_dir(self) / "m.gltf"
        path.write_text(json.dumps(doc))
        with self.assertRaises(ValueError):
            load_parts(path)


if __name__ == "__main__":
    unittest.main()
