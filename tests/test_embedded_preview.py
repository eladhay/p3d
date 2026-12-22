"""Generic embedded 3MF resources must survive assembled-preview export."""
import tempfile
import unittest
import zipfile
from pathlib import Path
import numpy as np
from p3d.threemf.bambu_project import BambuProject
from p3d.threemf.assembled_writer import write_assembled
from tests.helpers import box, _model_xml


class EmbeddedPreviewTests(unittest.TestCase):
    def test_main_member_mesh_survives_and_ids_do_not_collide(self):
        with tempfile.TemporaryDirectory() as temp:
            source, target = Path(temp)/'source.3mf', Path(temp)/'preview.3mf'
            xml = _model_xml(box(), 1101, 'embedded',
                extra_objects='<object id="101" type="model"><components><component objectid="1101"/></components></object>',
                build='<build><item objectid="101"/></build>')
            with zipfile.ZipFile(source, 'w') as z:
                z.writestr('3D/3dmodel.model', xml)
            project = BambuProject(str(source))
            result = write_assembled(project, {101: np.eye(4)}, str(target), object_level=True)
            reopened = BambuProject(str(target))
            self.assertEqual(len(reopened.volumes), 1)
            np.testing.assert_array_equal(reopened.volumes[0].mesh.vertices, project.volumes[0].mesh.vertices)
            np.testing.assert_array_equal(reopened.volumes[0].mesh.faces, project.volumes[0].mesh.faces)
            self.assertNotEqual(result['object_id'], 1101)
            self.assertTrue(result['mesh_members_byte_identical'])

    def test_embedded_material_definitions_and_resource_ids_survive(self):
        with tempfile.TemporaryDirectory() as temp:
            source, target = Path(temp)/'source.3mf', Path(temp)/'preview.3mf'
            xml = _model_xml(box(), 1101, 'embedded',
                extra_objects='<object id="101" type="model"><components><component objectid="1101"/></components></object>',
                build='<build><item objectid="101"/></build>')
            material = '<basematerials id="2101"><base name="red" displaycolor="#FF0000FF"/></basematerials>'
            xml = xml.replace('<resources>', '<resources>'+material).replace('id="1101" name=', 'id="1101" pid="2101" pindex="0" name=')
            with zipfile.ZipFile(source, 'w') as z:
                z.writestr('3D/3dmodel.model', xml)
            result = write_assembled(BambuProject(str(source)), {101: np.eye(4)}, str(target), object_level=True)
            with zipfile.ZipFile(target) as z:
                output = z.read('3D/3dmodel.model').decode()
            self.assertIn(material, output)
            self.assertIn('pid="2101"', output)
            self.assertNotIn(result['object_id'], (101, 1101, 2101))
            self.assertTrue(result['embedded_mesh_resources_byte_identical'])
            self.assertTrue(result['mesh_resources_byte_identical'])

    def test_whitespace_around_retained_resource_id_reserves_id(self):
        with tempfile.TemporaryDirectory() as temp:
            source, target = Path(temp)/'source.3mf', Path(temp)/'preview.3mf'
            xml = _model_xml(box(), 1101, 'embedded',
                extra_objects='<object id="101" type="model"><components><component objectid="1101"/></components></object>',
                build='<build><item objectid="101"/></build>')
            material = '<basematerials id = "2101"><base name="red" displaycolor="#FF0000FF"/></basematerials>'
            xml = xml.replace('<resources>', '<resources>'+material)
            with zipfile.ZipFile(source, 'w') as z:
                z.writestr('3D/3dmodel.model', xml)
            result = write_assembled(BambuProject(str(source)), {101: np.eye(4)}, str(target), object_level=True)
            self.assertNotEqual(result['object_id'], 2101)
            with zipfile.ZipFile(target) as z:
                self.assertIn(material, z.read('3D/3dmodel.model').decode())

    def test_namespace_qualified_mesh_is_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            source, target = Path(temp)/'source.3mf', Path(temp)/'preview.3mf'
            xml = _model_xml(box(), 1101, 'embedded',
                extra_objects='<object id="101" type="model"><components><component objectid="1101"/></components></object>',
                build='<build><item objectid="101"/></build>')
            xml = xml.replace('<mesh>', '<c:mesh xmlns:c="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">').replace('</mesh>', '</c:mesh>')
            with zipfile.ZipFile(source, 'w') as z:
                z.writestr('3D/3dmodel.model', xml)
            project = BambuProject(str(source))
            result = write_assembled(project, {101: np.eye(4)}, str(target), object_level=True)
            reopened = BambuProject(str(target))
            np.testing.assert_array_equal(reopened.volumes[0].mesh.vertices, project.volumes[0].mesh.vertices)
            self.assertTrue(result['embedded_mesh_resources_byte_identical'])

    def test_resource_namespace_scope_survives(self):
        with tempfile.TemporaryDirectory() as temp:
            source, target = Path(temp)/'source.3mf', Path(temp)/'preview.3mf'
            xml = _model_xml(box(), 1101, 'embedded',
                extra_objects='<object id="101" type="model"><components><component objectid="1101"/></components></object>',
                build='<build><item objectid="101"/></build>')
            opening = '<resources xmlns:c="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
            xml = xml.replace('<resources>', opening).replace('<mesh>', '<c:mesh>').replace('</mesh>', '</c:mesh>')
            with zipfile.ZipFile(source, 'w') as z:
                z.writestr('3D/3dmodel.model', xml)
            project = BambuProject(str(source))
            result = write_assembled(project, {101: np.eye(4)}, str(target), object_level=True)
            reopened = BambuProject(str(target))
            np.testing.assert_array_equal(reopened.volumes[0].mesh.vertices, project.volumes[0].mesh.vertices)
            self.assertTrue(result['mesh_resources_byte_identical'])
            with zipfile.ZipFile(target) as z:
                self.assertIn(opening, z.read('3D/3dmodel.model').decode())

    def test_generated_elements_use_core_namespace_with_prefixed_root(self):
        import xml.etree.ElementTree as ET
        import re
        with tempfile.TemporaryDirectory() as temp:
            source, target = Path(temp)/'source.3mf', Path(temp)/'preview.3mf'
            xml = _model_xml(box(), 1101, 'embedded',
                extra_objects='<object id="101" type="model"><components><component objectid="1101"/></components></object>',
                build='<build><item objectid="101"/></build>')
            with zipfile.ZipFile(source, 'w') as z:
                z.writestr('3D/3dmodel.model', xml)
            project = BambuProject(str(source))
            xml = xml.replace('xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"', 'xmlns:c="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"')
            xml = re.sub(r'<(/?)([A-Za-z]+)(?=[\s/>])', r'<\1c:\2', xml)
            with zipfile.ZipFile(source, 'w') as z:
                z.writestr('3D/3dmodel.model', xml)
            result = write_assembled(project, {101: np.eye(4)}, str(target), object_level=True)
            with zipfile.ZipFile(target) as z:
                root = ET.fromstring(z.read('3D/3dmodel.model'))
            ns = '{http://schemas.microsoft.com/3dmanufacturing/core/2015/02}'
            self.assertIsNotNone(root.find(ns+'build/'+ns+'item'))
            self.assertIsNotNone(root.find(ns+'resources/'+ns+f'object[@id="{result["object_id"]}"]/'+ns+'components'))
            self.assertTrue(result['mesh_resources_byte_identical'])

    def test_xml_sensitive_preview_title_is_text(self):
        import xml.etree.ElementTree as ET
        with tempfile.TemporaryDirectory() as temp:
            source, target = Path(temp)/'source.3mf', Path(temp)/'preview.3mf'
            xml = _model_xml(box(), 1101, 'embedded', extra_objects='<object id="101" type="model"><components><component objectid="1101"/></components></object>', build='<build><item objectid="101"/></build>')
            xml = xml.replace('<resources>', '<metadata name="Title">Original</metadata><resources>')
            with zipfile.ZipFile(source, 'w') as z:
                z.writestr('3D/3dmodel.model', xml)
            title='A & B <diagnostic>'
            write_assembled(BambuProject(str(source)), {101: np.eye(4)}, str(target), title=title, object_level=True)
            with zipfile.ZipFile(target) as z:
                root=ET.fromstring(z.read('3D/3dmodel.model'))
            self.assertEqual(root.find('{*}metadata[@name="Title"]').text, 'Original ('+title+')')

    def test_resource_id_allocation_uses_available_positive_id(self):
        with tempfile.TemporaryDirectory() as temp:
            source, target = Path(temp)/'source.3mf', Path(temp)/'preview.3mf'
            xml = _model_xml(box(), 1101, 'embedded',
                extra_objects='<object id="101" type="model"><components><component objectid="1101"/></components></object>',
                build='<build><item objectid="101"/></build>')
            xml=xml.replace('<resources>', '<resources><basematerials id="2147483647"><base name="red" displaycolor="#FF0000FF"/></basematerials><basematerials id="1"><base name="blue" displaycolor="#0000FFFF"/></basematerials>')
            with zipfile.ZipFile(source,'w') as z:
                z.writestr('3D/3dmodel.model',xml)
            result=write_assembled(BambuProject(str(source)),{101:np.eye(4)},str(target),object_level=True)
            self.assertEqual(result['object_id'],2)
            self.assertEqual(len(BambuProject(str(target)).volumes),1)


def studio_resolves(path) -> list:
    """Each component of the preview's assembly object, looked up as Bambu Studio's importer does: a main-member
    mesh is stored under an empty path, so a component naming the main member by path finds nothing.
    Returns the components that do not resolve to a mesh object."""
    import re
    import xml.etree.ElementTree as ET
    prod = "{http://schemas.microsoft.com/3dmanufacturing/production/2015/06}path"

    def meshes(root):
        return {o.get("id") for o in root.iter() if o.tag.endswith("}object")
                and any(c.tag.endswith("}mesh") for c in o)}
    with zipfile.ZipFile(path) as z:
        main = ET.fromstring(z.read("3D/3dmodel.model"))
        found = {"": meshes(main)}
        bad = []
        for comp in (c for c in main.iter() if c.tag.endswith("}component")):
            key = comp.get(prod) or ""
            if key and key not in found:
                member = key.lstrip("/")
                found[key] = set() if member == "3D/3dmodel.model" or member not in z.namelist() \
                    else meshes(ET.fromstring(z.read(member)))
            if comp.get("objectid") not in found[key]:
                bad.append((key, comp.get("objectid")))
        return bad


class ComponentReferenceTests(unittest.TestCase):
    def test_main_member_meshes_are_referenced_without_a_self_path(self):
        with tempfile.TemporaryDirectory() as temp:
            source, target = Path(temp) / 'source.3mf', Path(temp) / 'preview.3mf'
            xml = _model_xml(box(), 1101, 'embedded',
                extra_objects='<object id="101" type="model"><components><component objectid="1101"/></components></object>',
                build='<build><item objectid="101"/></build>')
            with zipfile.ZipFile(source, 'w') as z:
                z.writestr('3D/3dmodel.model', xml)
            self.assertEqual(studio_resolves(source), [])
            result = write_assembled(BambuProject(str(source)), {101: np.eye(4)}, str(target), object_level=True)
            self.assertEqual(studio_resolves(target), [])          # a self-path would import with no geometry
            self.assertEqual(result['component_references'], {'main_member': 1, 'external_members': 0})
            self.assertEqual(len(BambuProject(str(target)).volumes[0].mesh.faces), len(box().faces))

    def test_external_member_meshes_keep_their_path(self):
        from tests.helpers import write_bambu_like_3mf
        with tempfile.TemporaryDirectory() as temp:
            source = write_bambu_like_3mf(Path(temp) / 'source.3mf')
            project = BambuProject(str(source))
            result = write_assembled(project, {v.object_id: np.eye(4) for v in project.volumes},
                                     str(Path(temp) / 'preview.3mf'), object_level=True)
            self.assertEqual(studio_resolves(Path(temp) / 'preview.3mf'), [])
            with zipfile.ZipFile(Path(temp) / 'preview.3mf') as z:
                self.assertEqual(z.read('3D/3dmodel.model').count(b'p:path="/3D/Objects/'), len(project.volumes))
            self.assertEqual(result['component_references']['main_member'], 0)

    def test_the_old_self_path_is_what_the_check_rejects(self):
        with tempfile.TemporaryDirectory() as temp:
            bad = Path(temp) / 'bad.3mf'
            xml = _model_xml(box(), 1101, 'embedded',
                extra_objects='<object id="101" type="model" xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06">'
                              '<components><component p:path="/3D/3dmodel.model" objectid="1101"/></components></object>',
                build='<build><item objectid="101"/></build>')
            with zipfile.ZipFile(bad, 'w') as z:
                z.writestr('3D/3dmodel.model', xml)
            self.assertEqual(studio_resolves(bad), [('/3D/3dmodel.model', '1101')])
