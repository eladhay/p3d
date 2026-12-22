import unittest
from pathlib import Path

import numpy as np

from p3d.assembly.solver import AssemblySolver
from p3d.config import Config
from p3d.mesh.report import mesh_metrics
from p3d.tools import bambu_studio
from p3d.tools.base import ToolUnavailable
from tests.helpers import grid_box, temp_dir


class SolverTests(unittest.TestCase):
    def test_outlier_is_seated_in_a_corner_socket_and_attaches_a_floater(self):
        world = np.array([100.0, 100.0, 0.0])
        scene = {  # world-frame parts, as the designer authored them
            "floor": grid_box((40, 40, 5), world + [0, 0, 0], 10),
            "wx": grid_box((5, 40, 25), world + [0, 0, 5], 10),
            "wy": grid_box((35, 5, 25), world + [5, 0, 5], 10),
            "pin": grid_box((4, 4, 4), world + [20, 10.5, 10.5], 4),      # sits on the cube's +X face
        }
        meshes, offsets = {}, {}
        for k, m in scene.items():                                        # store them the way Bambu does
            c = m.bounds.mean(axis=0)
            meshes[k] = m.copy().apply_translation(-c)
            offsets[k] = c
        meshes["cube"] = grid_box((15, 15, 15), (-7.5, -7.5, -7.5), 10)  # exported separately at the origin
        offsets["cube"] = np.array([0.2, -0.1, 0.0])
        self.assertTrue(mesh_metrics(meshes["cube"], "c")["is_volume"])
        sol = AssemblySolver(meshes, offsets, {k: np.eye(4) for k in meshes}).solve()
        r = sol.outliers["cube"]
        self.assertEqual(r["status"], "solved")
        np.testing.assert_allclose(r["translation"], world + [12.5, 12.5, 12.5], atol=0.2)
        self.assertEqual(sol.graph["after"]["components"], 1)                # the pin is attached too


class ContainerSlicerTests(unittest.TestCase):
    def test_container_command_is_offline_confined_and_pinned(self):
        root = temp_dir(self)
        c = Config.load(); c.workspace_root = str(root); c.docker_bin = "/x/docker"; c.bambu_runtime = "container"
        cmd = bambu_studio.container_command(["--slice", "0", str(root / "m.3mf")], str(root / "work/d"), c, cwd=str(root))
        self.assertEqual(cmd[cmd.index("--network") + 1], "none")
        self.assertIn(c.bambu_image, cmd)
        self.assertEqual(cmd[cmd.index(c.bambu_image) + 1], "--datadir")
        with self.assertRaises(ToolUnavailable):
            bambu_studio.container_command(["--slice", "0", "/etc/passwd.3mf"], str(root / "d"), c, cwd=str(root))
        with self.assertRaises(ToolUnavailable):
            bambu_studio.container_command([], str(root / "d"), c, cwd=str(root))
        self.assertEqual(bambu_studio.select_runtime(c), "container")


if __name__ == "__main__":
    unittest.main()
