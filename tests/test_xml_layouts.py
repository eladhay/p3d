"""3MF XML spellings and layouts: each loads the same mesh, or fails with a clear reason."""
import unittest
import zipfile

import numpy as np

from p3d.mesh.io import load_parts
from p3d.threemf.assembly import analyze
from p3d.threemf.bambu_project import BambuProject
from p3d.threemf.fastmesh import read_member_meshes
from tests.helpers import temp_dir

CORE = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
PROD = "http://schemas.microsoft.com/3dmanufacturing/production/2015/06"
# a unit tetrahedron
VERTS = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
TRIS = [(0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)]


def mesh_xml(oid, p="", q='"', eq="="):
    v = "".join(f"<{p}vertex x{eq}{q}{x}{q} y{eq}{q}{y}{q} z{eq}{q}{z}{q}/>" for x, y, z in VERTS)
    t = "".join(f"<{p}triangle v1{eq}{q}{a}{q} v2{eq}{q}{b}{q} v3{eq}{q}{c}{q}/>" for a, b, c in TRIS)
    return (f"<{p}object id{eq}{q}{oid}{q} type={q}model{q}><{p}mesh><{p}vertices>{v}</{p}vertices>"
            f"<{p}triangles>{t}</{p}triangles></{p}mesh></{p}object>")


def write(path, main, members=()):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("[Content_Types].xml", "<Types/>")
        z.writestr("3D/3dmodel.model", main)
        for name, text in members:
            z.writestr(name, text)
    return path


def model(resources, build, ns=f'xmlns="{CORE}" xmlns:p="{PROD}"'):
    return f'<?xml version="1.0"?><model unit="millimeter" {ns}><resources>{resources}</resources><build>{build}</build></model>'


class XmlLayoutTests(unittest.TestCase):
    def test_every_spelling_of_one_mesh_reads_the_same(self):
        root = temp_dir(self)
        spellings = {"plain": mesh_xml(1), "prefixed": mesh_xml(1, p="m:"), "single quotes": mesh_xml(1, q="'"),
                     "spaced equals": mesh_xml(1, eq=" = ")}
        for name, obj in spellings.items():
            ns = f'xmlns:m="{CORE}"' if name == "prefixed" else f'xmlns="{CORE}"'
            path = write(root / f"{name}.3mf", "x", [("3D/Objects/o.model", f"<model {ns}><resources>{obj}</resources></model>")])
            with zipfile.ZipFile(path) as z:
                m = read_member_meshes(z, "3D/Objects/o.model")[1]
            np.testing.assert_array_equal(m.vertices, np.array(VERTS, float), err_msg=name)
            np.testing.assert_array_equal(m.faces, np.array(TRIS), err_msg=name)

    def test_a_prefixed_container_around_unprefixed_elements_reads_the_same(self):
        obj = mesh_xml(1).replace("<vertices>", "<m:vertices>").replace("</vertices>", "</m:vertices>") \
            .replace("<triangles>", "<m:triangles>").replace("</triangles>", "</m:triangles>")
        path = write(temp_dir(self) / "mixed.3mf", "x", [("3D/Objects/o.model",
                     f'<model xmlns="{CORE}" xmlns:m="{CORE}"><resources>{obj}</resources></model>')])
        with zipfile.ZipFile(path) as z:
            m = read_member_meshes(z, "3D/Objects/o.model")[1]
        np.testing.assert_array_equal(m.vertices, np.array(VERTS, float))
        np.testing.assert_array_equal(m.faces, np.array(TRIS))

    def test_comments_naming_mesh_elements_are_not_read_as_them(self):
        # comments after the real containers, holding container and object tags
        obj = mesh_xml(1).replace("</triangles>", "</triangles><!-- <vertices><triangles> -->") \
            .replace("</vertices>", '</vertices><![CDATA[<triangles> <object id="9">]]>')
        path = write(temp_dir(self) / "commented.3mf", "x", [("3D/Objects/o.model",
                     f'<model xmlns="{CORE}"><resources>{obj}<!-- <object id="2"><mesh><vertices> --></resources></model>')])
        with zipfile.ZipFile(path) as z:
            meshes = read_member_meshes(z, "3D/Objects/o.model")
        self.assertEqual(sorted(meshes), [1])
        # an unused entity in the doctype whose text is a whole mesh object is not one either
        doctype = f'<!DOCTYPE model [<!ENTITY spare \'{mesh_xml(2)}\'>]><model xmlns="{CORE}"><resources>{obj}</resources></model>'
        with zipfile.ZipFile(write(temp_dir(self) / "entity.3mf", "x", [("3D/Objects/o.model", doctype)])) as z:
            self.assertEqual(sorted(read_member_meshes(z, "3D/Objects/o.model")), [1])
        np.testing.assert_array_equal(meshes[1].vertices, np.array(VERTS, float))
        np.testing.assert_array_equal(meshes[1].faces, np.array(TRIS))

    def test_a_model_in_another_unit_is_refused(self):
        root = temp_dir(self)
        main = model(mesh_xml(1), '<item objectid="1"/>').replace('unit="millimeter"', 'unit="inch"')
        with self.assertRaisesRegex(ValueError, "unsupported layout: 3D/3dmodel.model is in unit 'inch'"):
            BambuProject(str(write(root / "inch.3mf", main)))
        many = " ".join(f'xmlns:n{i}="urn:n{i}"' for i in range(400))            # the unit past the first 4 KiB
        with self.assertRaisesRegex(ValueError, "in unit 'inch'"):
            BambuProject(str(write(root / "late.3mf", main.replace("<model ", f"<model {many} ", 1))))
        quoted = main.replace("<model ", """<model xmlns:e="urn:e" e:note='a > b, unit="millimeter"' """, 1)
        with self.assertRaisesRegex(ValueError, "in unit 'inch'"):   # a '>' and a unit inside another value
            BambuProject(str(write(root / "quoted.3mf", quoted)))
        # a doctype with an internal subset holding '>' and ']' in its declarations
        subset = main.replace("<model ", '<!DOCTYPE model [<!ENTITY x "a > b ] c"><!-- ]> -->]><model ', 1)
        with self.assertRaisesRegex(ValueError, "in unit 'inch'"):
            BambuProject(str(write(root / "subset.3mf", subset)))
        with self.assertRaisesRegex(ValueError, "no <model> root element"):
            BambuProject(str(write(root / "rootless.3mf", main.replace("<model ", "<other ", 1))))
        decoy = main.replace("<model ", '<!-- <model unit="millimeter"> --><model ', 1)  # a commented-out tag first
        with self.assertRaisesRegex(ValueError, "in unit 'inch'"):
            BambuProject(str(write(root / "decoy.3mf", decoy)))
        member = f'<model unit="centimeter" xmlns="{CORE}"><resources>{mesh_xml(2)}</resources></model>'
        path = write(root / "cm.3mf", "x", [("3D/Objects/o.model", member)])
        with zipfile.ZipFile(path) as z, self.assertRaisesRegex(ValueError, "in unit 'centimeter'"):
            read_member_meshes(z, "3D/Objects/o.model")

    def test_a_plain_3mf_object_on_the_build_loads_as_a_volume_of_itself(self):
        path = write(temp_dir(self) / "plain.3mf", model(mesh_xml(1), '<item objectid="1" transform="1 0 0 0 1 0 0 0 1 5 6 7"/>'))
        p = BambuProject(str(path))
        self.assertEqual([(v.object_id, v.part_id, len(v.mesh.faces)) for v in p.volumes], [(1, 1, 4)])
        np.testing.assert_allclose(p.volumes[0].build_matrix[:3, 3], [5, 6, 7])

    def test_a_build_item_can_point_into_another_member(self):
        # a build item's p:path names the member holding its object, and that member's ids are its own
        big = mesh_xml(2).replace('x="1"', 'x="3"')
        member = f'<model xmlns="{CORE}"><resources>{big}</resources></model>'
        main = model(mesh_xml(1) + mesh_xml(2), '<item objectid="1"/>'
                     '<item p:path="/3D/Objects/o.model" objectid="2" transform="1 0 0 0 1 0 0 0 1 5 6 7"/>')
        path = write(temp_dir(self) / "member.3mf", main, [("3D/Objects/o.model", member)])
        p = BambuProject(str(path))
        self.assertEqual([(v.object_id, v.member) for v in p.volumes], [(1, "3D/3dmodel.model"), (2, "3D/Objects/o.model")])
        np.testing.assert_allclose(p.volumes[1].build_matrix[:3, 3], [5, 6, 7])
        self.assertEqual(p.volumes[1].mesh.vertices[:, 0].max(), 3)
        parts = load_parts(path)
        self.assertEqual(len(parts), 2)
        self.assertEqual(sorted(round(float(q.mesh.vertices[:, 0].max()), 6) for q in parts), [1, 8])
        report = analyze(path, 0.5)
        self.assertEqual([(o["top_object_id"], o["extents_mm"][0]) for o in report["objects"]], [(1, 1), (2, 3)])

    def test_an_object_in_another_member_keeps_its_own_identity(self):
        # a root object 2 on the build too, with Studio settings and a modifier part: none of it is the other's
        big = mesh_xml(2).replace('x="1"', 'x="3"')
        member = f'<model xmlns="{CORE}"><resources>{big}</resources></model>'
        main = model(mesh_xml(1) + mesh_xml(2), '<item objectid="2"/><item p:path="/3D/Objects/o.model" objectid="2"/>')
        settings = ('<config><object id="2"><metadata key="name" value="root two"/><part id="2" subtype="modifier_part">'
                    '<metadata key="name" value="root part"/></part></object></config>')
        path = write(temp_dir(self) / "same.3mf", main, [("3D/Objects/o.model", member),
                                                           ("Metadata/model_settings.config", settings)])
        p = BambuProject(str(path), include_modifiers=True)
        root, other = p.volumes
        self.assertEqual((root.object_id, root.subtype, root.object_name), (2, "modifier_part", "root two"))
        self.assertNotIn(other.object_id, (1, 2))
        self.assertEqual((other.member, other.subtype, other.object_name, other.plate),
                         ("3D/Objects/o.model", "normal_part", "object2", None))
        self.assertEqual(other.mesh.vertices[:, 0].max(), 3)
        self.assertEqual([v.member for v in BambuProject(str(path)).volumes], ["3D/Objects/o.model"])

    def test_only_the_production_path_names_a_member_and_units_stay_in_their_member(self):
        inch = f'<model unit="inch" xmlns="{CORE}"><resources>{mesh_xml(2)}</resources></model>'
        main = model(mesh_xml(1), '<item xmlns:v="urn:vendor" v:path="/nowhere.model" objectid="1"/>'
                     '<item p:path="/3D/Objects/o.model" objectid="2" transform="1 0 0 0 1 0 0 0 1 5 0 0"/>')
        path = write(temp_dir(self) / "units.3mf", main, [("3D/Objects/o.model", inch)])
        one, two = load_parts(path)
        self.assertEqual(float(one.mesh.vertices[:, 0].max()), 1)
        np.testing.assert_allclose(two.mesh.vertices[:, 0].min(), 5)          # 5 mm from the root's build item
        np.testing.assert_allclose(two.mesh.vertices[:, 0].max(), 5 + 25.4)  # a 1 inch tetrahedron
        with self.assertRaisesRegex(ValueError, "unsupported layout: 3D/Objects/o.model is in unit 'inch'"):
            analyze(path, 0.5)
        # a container member in inches whose object's components live in a millimetre member is refused too
        container = (f'<model unit="inch" xmlns="{CORE}" xmlns:p="{PROD}"><resources><object id="2" type="model">'
                     '<components><component p:path="/3D/Objects/m.model" objectid="1" transform="1 0 0 0 1 0 0 0 1 5 0 0"/>'
                     '</components></object></resources></model>')
        mm = f'<model xmlns="{CORE}"><resources>{mesh_xml(1)}</resources></model>'
        path = write(temp_dir(self) / "container.3mf", model("", '<item p:path="/3D/Objects/o.model" objectid="2"/>'),
                     [("3D/Objects/o.model", container), ("3D/Objects/m.model", mm)])
        for load_meshes in (True, False):
            with self.assertRaisesRegex(ValueError, "unsupported layout: 3D/Objects/o.model is in unit 'inch'"):
                BambuProject(str(path), load_meshes=load_meshes)

    def test_nested_components_and_a_cycle_fail_with_a_clear_reason(self):
        root = temp_dir(self)
        member = ('<model xmlns="{c}"><resources><object id="1" type="model"><components>'
                  '<component objectid="2"/></components></object>{m}</resources></model>').format(c=CORE, m=mesh_xml(2))
        main = model('<object id="10" type="model"><components><component p:path="/3D/Objects/o.model" objectid="1"/>'
                     '</components></object>', '<item objectid="10"/>')
        with self.assertRaisesRegex(ValueError, "unsupported layout: .*component 1 .*nested components"):
            BambuProject(str(write(root / "nested.3mf", main, [("3D/Objects/o.model", member)])))
        cycle = ('<model xmlns="{c}"><resources><object id="1" type="model"><components><component objectid="1"/>'
                 '</components></object></resources></model>').format(c=CORE)
        with self.assertRaisesRegex(ValueError, "unsupported layout: .*nested components"):
            BambuProject(str(write(root / "cycle.3mf", main, [("3D/Objects/o.model", cycle)])))
        missing = '<model xmlns="{c}"><resources>{m}</resources></model>'.format(c=CORE, m=mesh_xml(2))
        with self.assertRaisesRegex(ValueError, "unsupported layout: .*is not a mesh object there"):
            BambuProject(str(write(root / "missing.3mf", main, [("3D/Objects/o.model", missing)])))


if __name__ == "__main__":
    unittest.main()
