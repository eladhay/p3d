"""Kit plates: an object whose one mesh holds several parts laid out apart on the bed is split into parts."""
import re
import unittest
import zipfile
from unittest.mock import patch

import numpy as np

from p3d.assembly.plates import plate_parts, split_plates
from p3d.mesh.model import Mesh
from p3d.threemf import assembled_writer
from p3d.threemf.assembled_writer import write_assembled
from p3d.threemf.bambu_project import BambuProject
from tests.helpers import _model_xml, box, temp_dir, write_bambu_like_3mf


def _project(test, mesh):
    """A two-object project whose first object's mesh is ``mesh`` (in its own frame, which the build item puts
    on the bed: its lowest point at z = 0)."""
    path = write_bambu_like_3mf(temp_dir(test) / "kit.3mf")
    p = BambuProject(str(path), include_modifiers=True)
    v = p.volumes[0]
    v.mesh = mesh
    v.build_matrix = np.eye(4)
    v.component_matrix = np.eye(4)
    return p


class PlateTests(unittest.TestCase):
    def test_parts_laid_apart_on_the_bed_become_objects_of_their_own(self):
        # a wheel pair either side of a body, all on the bed
        mesh = Mesh.concatenate([box((10, 10, 4), (0, 0, 0)), box((30, 20, 8), (15, 0, 0)), box((10, 10, 4), (50, 0, 0))])
        p = _project(self, mesh)
        old = p.volumes[0].object_id
        p.saved_assembly = {**(p.saved_assembly or {}), old: object()}
        out = split_plates(p)
        self.assertEqual(list(out), [old])
        parts = [v for v in p.volumes if v.own_mesh]
        self.assertEqual(len(parts), 3)
        self.assertEqual(sorted(len(v.mesh.faces) for v in parts), [12, 12, 12])
        self.assertTrue(all(v.source_offset is None and v.object_id == v.part_id for v in parts))
        self.assertEqual(len({v.object_id for v in p.volumes}), len(p.volumes))
        self.assertNotIn(old, p.saved_assembly)
        self.assertEqual([v.name.rsplit(" ", 1)[1] for v in parts], ["#1", "#2", "#3"])

    def test_the_preview_reads_back_every_split_part(self):
        mesh = Mesh.concatenate([box((10, 10, 4), (0, 0, 0)), box((10, 10, 4), (20, 0, 0))])
        p = _project(self, mesh)
        plate = p.volumes[0].name
        split_plates(p)
        out = temp_dir(self) / "out.3mf"
        refs = write_assembled(p, {v.object_id: np.eye(4) for v in p.volumes}, str(out),
                               object_level=True)["component_references"]
        self.assertEqual(refs, {"main_member": 2, "external_members": 1})     # the parts are main-member meshes
        back = BambuProject(str(out))
        self.assertEqual(sum(len(v.mesh.faces) for v in back.volumes),
                         sum(len(v.mesh.faces) for v in p.volumes if v.is_model))
        self.assertEqual(sorted(v.name for v in back.volumes if "#" in v.name), [f"{plate} #1", f"{plate} #2"])

    def test_pieces_that_meet_or_do_not_all_rest_on_the_bed_stay_one_part(self):
        # boxes within the gap of each other (a hub inside its tyre, links of a chain) are one part
        close = Mesh.concatenate([box((10, 10, 4), (0, 0, 0)), box((10, 10, 4), (10.3, 0, 0))])
        self.assertIsNone(plate_parts(_project(self, close).volumes[0]))
        # a piece held up off the bed (an eye above a face) is part of the model, not of a plate
        raised = Mesh.concatenate([box((10, 10, 4), (0, 0, 0)), box((4, 4, 4), (20, 0, 6))])
        self.assertIsNone(plate_parts(_project(self, raised).volumes[0]))
        # and one shell is one part
        self.assertIsNone(plate_parts(_project(self, box((10, 10, 4))).volumes[0]))
        self.assertEqual(split_plates(_project(self, box((10, 10, 4)))), {})

    def test_a_stray_triangle_goes_with_the_nearest_part(self):
        tri = Mesh(np.array([[21.0, 1, 0], [22, 1, 0], [21, 2, 0]]), np.array([[0, 1, 2]]))
        mesh = Mesh.concatenate([box((10, 10, 4), (0, 0, 0)), box((10, 10, 4), (20, 0, 0)), tri])
        parts = plate_parts(_project(self, mesh).volumes[0])
        self.assertEqual(sorted(len(f) for f in parts), [12, 13])
        self.assertEqual(sorted(np.concatenate(parts).tolist()), list(range(len(mesh.faces))))
        self.assertIn(24, parts[1])                                   # with the box it lies on

    def test_open_sheets_laid_apart_stay_one_part(self):
        # two cups, each open at its top: surfaces of one model, not two printed parts
        cups = [box((10, 10, 4), (0, 0, 0)), box((10, 10, 4), (20, 0, 0))]
        mesh = Mesh.concatenate([Mesh(c.vertices, c.faces[[0, 1] + list(range(4, 12))]) for c in cups])
        self.assertIsNone(plate_parts(_project(self, mesh).volumes[0]))

    def test_split_parts_keep_their_painting_and_are_written_a_chunk_at_a_time(self):
        root = temp_dir(self)
        src = write_bambu_like_3mf(root / "src.3mf")
        mesh = Mesh.concatenate([box((10, 10, 4), (0, 0, 0)), box((10, 10, 4), (20, 0, 0))])
        mesh.vertices = mesh.vertices - [15, 5, 2]                 # locally centred, as Bambu stores it
        xml = _model_xml(mesh, 1, "plate")
        tags = iter(range(len(mesh.faces)))                        # every face painted with its own number
        xml = re.sub(r'(<triangle [^>]*?)/>', lambda m: f'{m.group(1)} paint_color="{next(tags)}"/>', xml)
        kit = root / "kit.3mf"
        with zipfile.ZipFile(src) as zin, zipfile.ZipFile(kit, "w") as zout:
            for info in zin.infolist():
                zout.writestr(info, xml if info.filename == "3D/Objects/object_1.model" else zin.read(info))
        p = BambuProject(str(kit))
        split_plates(p)
        parts = [v for v in p.volumes if v.own_mesh]
        self.assertEqual(len(parts), 2)
        out = root / "out.3mf"
        with patch.object(assembled_writer, "MESH_ROWS", 5):        # 12 triangles a part: three chunks each
            write_assembled(p, {v.object_id: np.eye(4) for v in p.volumes}, str(out), object_level=True)
        with zipfile.ZipFile(out) as z:
            text = z.read("3D/3dmodel.model").decode()
        painted = [int(c) for c in re.findall(r'<triangle v1="\d+" v2="\d+" v3="\d+" paint_color="(\d+)"/>', text)]
        self.assertEqual(sorted(painted), list(range(len(mesh.faces))))   # each face once, its own colour kept
        self.assertEqual(painted, [int(i) for v in parts for i in v.plate_faces[2]])
        back = BambuProject(str(out))
        self.assertEqual(sum(len(v.mesh.faces) for v in back.volumes), sum(len(v.mesh.faces) for v in p.volumes))


if __name__ == "__main__":
    unittest.main()
