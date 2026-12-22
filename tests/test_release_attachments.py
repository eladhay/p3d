"""Synthetic attachment graphs for uncertainty reporting."""

import time
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from p3d.assembly import graph, pipeline


def attachment(child, parent, source="joint", score=3.0, **evidence):
    return dict(child=child, parent=parent, source=source, score=score, evidence=evidence)


class AttachmentReports(unittest.TestCase):
    def test_only_members_that_lose_their_last_path_to_a_root(self):
        hinge = attachment(2, 1)
        leaf = attachment(6, 5)
        edges = [
            hinge,
            attachment(3, 2),
            attachment(4, 3),
            attachment(5, 2),
            leaf,
            attachment(7, 5),
            attachment(8, 9),  # unrelated disconnected component
            attachment(3, 4),  # another path between the same two parts
        ]
        self.assertEqual(graph.riders(edges, [1], hinge), [3, 5, 4, 6, 7])
        self.assertEqual(graph.riders(edges, [1, 4], hinge), [])
        self.assertEqual(graph.riders(edges, [1], leaf), [])
        self.assertEqual(graph.riders(edges + [attachment(7, 1)], [1], hinge), [])
        self.assertEqual(graph.riders(edges, [], hinge), [])

    def test_warning_preserves_poses_verdict_and_ranking(self):
        for connector, expected, rank in [
            (attachment(2, 1, score=1.5), "joint 1.50", "solved"),
            (attachment(2, 1, source="contact", score=0.5), "contact 0.50", "needs_judgment"),
            (attachment(2, 1, source="bridge", meets=None), "no pocket", "needs_judgment"),
        ]:
            with self.subTest(connector=connector):
                edges = [connector, attachment(2, 3, "bridge", meets="pocket"), attachment(4, 3)]
                before = deepcopy(edges)
                poses = {i: np.eye(4) for i in range(1, 5)}
                for i, matrix in poses.items():
                    matrix[0, 3] = i
                result = dict(root=[1], world=poses, root_report={}, edges=edges,
                              components=[[1, 2, 3, 4]], collisions=[], unattached=[])
                with patch.object(graph, "assemble_graph", return_value=result):
                    report, preview = pipeline._graph_stage(
                        SimpleNamespace(record={}), "example.3mf", None, time.monotonic(), None)
                self.assertEqual(report["status"], "needs_judgment")
                self.assertFalse(report["accepted"])
                self.assertEqual(pipeline._choice_rank(report), pipeline.STATUS_RANK[rank])
                self.assertEqual(len(report["judgment_items"]), 1)
                warning = report["judgment_items"][0]
                self.assertIn(expected, warning)
                self.assertIn("carrying [3, 4]", warning)
                self.assertEqual(report["tree"], before)
                for part in range(1, 5):
                    expected_pose = np.eye(4)
                    expected_pose[0, 3] = part
                    np.testing.assert_array_equal(report["poses"][str(part)], expected_pose)
                    np.testing.assert_array_equal(preview["poses"][part], expected_pose)
