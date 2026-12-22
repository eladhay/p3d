"""Read generated 3MF references without solving or repairing their saved poses."""

import unittest

import numpy as np

from p3d.assembly.saved import _material_components, _volume_within
from p3d.threemf.bambu_project import BambuProject
from tests.helpers import box, temp_dir, write_saved_assembly_3mf


def translation(x, y, z):
    pose = np.eye(4)
    pose[:3, 3] = x, y, z
    return pose


class ReferenceGeometry(unittest.TestCase):
    def read_pair(self, separation, *, socket=False):
        # The assembly origin and the component origins differ from the plate layout.
        host = [(box((10, 10, 10)), translation(0, 0, 1), "normal_part")]
        if socket:
            host.append((box((4, 4, 5)), translation(3, 3, 7), "negative_part"))
        insert = [(box((4, 4, 4)), translation(3, 3, 1), "normal_part")]
        objects = [
            dict(id=1, parts=host, saved=translation(20, 15, -1), offset=np.zeros(3)),
            dict(id=2, parts=insert, saved=translation(20, 15, separation - 1), offset=np.zeros(3)),
        ]
        source = write_saved_assembly_3mf(temp_dir(self) / "pair.3mf", objects)
        original = source.read_bytes()
        project = BambuProject(str(source), include_modifiers=True)
        self.assertEqual(set(project.saved_assembly), {1, 2})
        solids, cuts = {}, {}
        for volume in project.volumes:
            position, _ = project.saved_assembly[volume.object_id]
            mesh = volume.mesh.copy().apply_transform(position @ volume.component_matrix)
            if volume.is_model:
                solids[volume.object_id] = mesh
            else:
                cuts.setdefault(volume.object_id, []).append(mesh)
        self.assertEqual(set(solids), {1, 2})
        np.testing.assert_array_equal(solids[1].bounds, [[20, 15, 0], [30, 25, 10]])
        np.testing.assert_array_equal(solids[2].bounds, [[23, 18, separation], [27, 22, separation + 4]])
        self.assertEqual(source.read_bytes(), original)
        return solids, cuts

    def test_contact_and_overlap_are_independent(self):
        for bottom, expected_components, expected_inside in [(10, 1, 0.0), (15, 2, 0.0), (6, 1, 1.0)]:
            with self.subTest(bottom=bottom):
                solids, cuts = self.read_pair(bottom)
                self.assertEqual(_material_components(solids, cuts), expected_components)
                self.assertEqual(_volume_within(solids[2], [solids[1]]), expected_inside)

    def test_socket_relief_changes_material_without_moving_the_insert(self):
        solids, cuts = self.read_pair(6, socket=True)
        self.assertEqual(_material_components(solids, cuts), 1)
        self.assertEqual(_volume_within(solids[2], [solids[1]], [cuts[1]]), 0.0)
        self.assertEqual(_volume_within(solids[2], [solids[1]]), 1.0)
