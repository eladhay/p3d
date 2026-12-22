import hashlib
import tempfile
import tracemalloc
import unittest
import zipfile
from pathlib import Path

from p3d.threemf.report import compare, inspect

NS = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"


def big_model(triangles: int) -> bytes:
    """One object of ``triangles`` triangles (a fan), as a 3MF model member."""
    verts = "".join(f'<vertex x="{i}" y="{i % 7}" z="0"/>' for i in range(triangles + 2))
    tris = "".join(f'<triangle v1="0" v2="{i + 1}" v3="{i + 2}"/>' for i in range(triangles))
    return (f'<?xml version="1.0" encoding="UTF-8"?><model xmlns="{NS}"><resources><object id="1" type="model">'
            f'<mesh><vertices>{verts}</vertices><triangles>{tris}</triangles></mesh></object></resources>'
            f'<build><item objectid="1"/></build></model>').encode()


class InspectTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def archive(self, name, members: dict) -> Path:
        path = self.root / name
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for k, v in members.items():
                z.writestr(k, v)
        return path

    def test_a_large_model_is_counted_and_hashed_without_holding_it(self):
        data = big_model(300_000)
        path = self.archive("big.3mf", {"3D/3dmodel.model": data, "Metadata/a.config": b"x"})
        tracemalloc.start()
        try:
            r = inspect(path)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertEqual(r["models"]["3D/3dmodel.model"], {"objects": 1, "vertices": 300_002, "triangles": 300_000,
                                                           "components": 0, "build_items": 1})
        self.assertEqual(r["members"]["3D/3dmodel.model"]["sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(r["zip_integrity"], "ok")
        # the member is over 20 MB (its parsed tree, over 300 MB); streaming holds a few chunks of it at a time
        self.assertGreater(len(data), 20 * 2 ** 20)
        self.assertLess(peak, len(data) / 2)

    def test_a_malformed_model_is_reported_not_raised(self):
        path = self.archive("bad.3mf", {"3D/3dmodel.model": b"<model><object></model>", "3D/b.model": b""})
        r = inspect(path)
        self.assertIn("mismatched tag", r["models"]["3D/3dmodel.model"]["xml_error"])
        self.assertIn("no element found", r["models"]["3D/b.model"]["xml_error"])

    def test_an_entity_the_parser_does_not_expand_is_an_error_not_a_lower_count(self):
        external = (b'<?xml version="1.0"?><!DOCTYPE model [<!ENTITY e SYSTEM "more.xml">]>'
                    b'<model><object/>&e;</model>')
        text = b'<model><object name="a &amp; b"/>x &lt; y &#65;</model>'      # predefined and numeric: fine
        r = inspect(self.archive("ent.3mf", {"3D/a.model": external, "3D/b.model": text}))
        self.assertIn("undefined entity &e;", r["models"]["3D/a.model"]["xml_error"])
        self.assertEqual(r["models"]["3D/b.model"]["objects"], 1)

    def test_comparison_names_changed_members(self):
        a = self.archive("a.3mf", {"3D/3dmodel.model": big_model(3), "Metadata/s.config": b"1"})
        b = self.archive("b.3mf", {"3D/3dmodel.model": big_model(3), "Metadata/s.config": b"2"})
        c = compare(inspect(a), inspect(b), [])
        self.assertEqual((c["changed"], c["unchanged_count"], c["same_member_set"]),
                         (["Metadata/s.config"], 1, True))
        self.assertEqual(c["metadata_changed_unallowed"], ["Metadata/s.config"])


if __name__ == "__main__":
    unittest.main()
