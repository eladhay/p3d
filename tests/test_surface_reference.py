"""Keep a precise reference for evaluating changes to sampled surface distances."""

import unittest

import numpy as np

from p3d.mesh.distance import SurfaceDistance
from p3d.mesh.sdf import SDF
from tests.helpers import box


class SurfaceReferenceTests(unittest.TestCase):
    def test_sampled_cube_faces_stay_within_one_voxel(self):
        cube = box((12, 12, 12))
        points = np.array([[0, 6, 6], [12, 6, 6], [6, 0, 6],
                           [6, 12, 6], [6, 6, 0], [6, 6, 12]], float)
        exact = SurfaceDistance(cube)(points)
        np.testing.assert_array_equal(exact, np.zeros(len(points)))
        # This is a regression ceiling for this cube. A corrected field can reach zero.
        for voxel in (0.25, 0.5, 1.0):
            for phase in (0.0, 0.25, 0.5, 0.75):
                with self.subTest(voxel=voxel, phase=phase):
                    field = SDF(cube, voxel=voxel, pad=2 + phase * voxel)
                    measured = field(points)
                    np.testing.assert_array_equal(measured, np.concatenate(field.reads(points, 2)))
                    self.assertLessEqual(float(np.max(np.abs(measured - exact))), voxel)
