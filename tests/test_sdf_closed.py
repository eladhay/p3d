"""Which signed-distance fields are signed (``SDF.closed``): closed and open surfaces."""
import unittest

import numpy as np

from p3d.mesh.model import Mesh
from p3d.mesh.sdf import SDF
from tests.helpers import box


def open_box(size, origin):
    """A box with its top face left out: a cup, open to the outside."""
    m = box(size, origin)
    return Mesh(m.vertices, m.faces[[0, 1] + list(range(4, 12))])


def pinholed(size, origin, hole):
    """A box whose top face has a square hole ``hole`` mm wide at its centre (a pinhole when under a voxel)."""
    sx, sy, sz = size
    ox, oy, oz = origin
    m = open_box(size, origin)
    c, h, z = np.array([ox + sx / 2, oy + sy / 2]), hole / 2, oz + sz
    outer = [(ox, oy), (ox + sx, oy), (ox + sx, oy + sy), (ox, oy + sy)]
    inner = [(c[0] - h, c[1] - h), (c[0] + h, c[1] - h), (c[0] + h, c[1] + h), (c[0] - h, c[1] + h)]
    v = np.array([(x, y, z) for x, y in outer + inner], float)
    f = []
    for i in range(4):                                  # the ring between the outer and inner squares, facing up
        j = (i + 1) % 4
        f += [(i, j, 4 + j), (i, 4 + j, 4 + i)]
    return Mesh.concatenate([m, Mesh(v, np.array(f))])


class ClosedFlagTests(unittest.TestCase):
    def test_one_closed_shell_signs_the_whole_mesh_and_an_open_cup_stays_outside(self):
        # a closed box and an open cup far from it, in one mesh: the box's inside makes the field signed; the cup's
        # inside leaks to the outside and reads positive (only its walls' band may carry a sign)
        f = SDF(Mesh.concatenate([box((10, 10, 10), (0, 0, 0)), open_box((10, 10, 10), (30, 0, 0))]), voxel=0.5)
        self.assertTrue(f.closed)
        self.assertLess(float(f(np.array([[5.0, 5, 5]]))[0]), -4)          # inside the box
        self.assertGreater(float(f(np.array([[35.0, 5, 5]]))[0]), 0)      # inside the cup: outside the material

    def test_a_pinhole_under_a_voxel_keeps_a_box_signed(self):
        f = SDF(pinholed((10, 10, 10), (0, 0, 0), 0.2), voxel=0.5)
        self.assertTrue(f.closed)
        self.assertLess(float(f(np.array([[5.0, 5, 5]]))[0]), -4)
        # a hole wider than a few voxels lets the flood in: the cup reads outside throughout
        f = SDF(pinholed((10, 10, 10), (0, 0, 0), 6.0), voxel=0.5)
        self.assertGreater(float(f(np.array([[5.0, 5, 5]]))[0]), 0)

    def test_a_watertight_wall_thinner_than_two_voxels_stays_signed(self):
        f = SDF(box((10, 10, 0.6), (0, 0, 0)), voxel=0.5)
        self.assertTrue(f.closed)
        self.assertLessEqual(float(f(np.array([[5.0, 5, 0.3]]))[0]), 0)


if __name__ == "__main__":
    unittest.main()
