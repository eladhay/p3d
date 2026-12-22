"""Export policy controls with synthetic projects and the real 3MF writer."""
import hashlib
import json
import zipfile
import xml.etree.ElementTree as ET
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from p3d.assembly.pipeline import assemble_project
from p3d.cli import build_parser, main
from p3d.threemf.bambu_project import BambuProject
from tests.helpers import box, write_bambu_like_3mf


def without_graph(case):
    """These checks are of the placement stage's own verdict and export: the graph stage that follows an unaccepted
    placement is held to finding nothing better (it would assemble these stacked boxes by their faces)."""
    nothing = ({"status": "unsolved", "accepted": False, "reason": "not run in this test"}, {"poses": {}})
    patcher = patch("p3d.assembly.pipeline._graph_stage", return_value=nothing)
    patcher.start()
    case.addCleanup(patcher.stop)


class DiagnosticPreviewTests(unittest.TestCase):
    def setUp(self):
        without_graph(self)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.path = write_bambu_like_3mf(self.root/'synthetic.3mf')
        self.digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.project = BambuProject(str(self.path), include_modifiers=True)
        self.poses = {v.object_id: v.build_matrix.copy() for v in self.project.volumes}

    def assert_printable(self, report, expected):
        with zipfile.ZipFile(report['preview']['output']['path']) as z:
            root = ET.fromstring(z.read('3D/3dmodel.model'))
        items = root.findall('{*}build/{*}item')
        self.assertTrue(items)
        self.assertEqual({item.get('printable') for item in items}, {'1' if expected else '0'})

    def grouped(self, status):
        return dict(method='loose parts + rigid placement', status=status, poses=self.poses, volume_poses={}, groups=[],
                    validation={'components': 2}, ambiguous_groups=[], failures=['synthetic rejection'])

    def test_failed_grouped_export_is_opt_in_and_keeps_rejection(self):
        with patch('p3d.assembly.grouped.assemble_grouped', return_value=self.grouped('failed')):
            default = assemble_project(str(self.path), str(self.root/'default'), log=lambda *a: None)
            diagnostic = assemble_project(str(self.path), str(self.root/'diagnostic'),
                                          diagnostic_preview=True, log=lambda *a: None)
        self.assertNotIn('preview', default)
        self.assertFalse(diagnostic['accepted'])
        self.assert_printable(diagnostic, False)
        self.assertEqual(diagnostic['failures'], default['failures'])
        self.assertEqual(diagnostic['poses'], default['poses'])
        self.assertEqual(diagnostic['preview']['purpose'], 'diagnostic_unaccepted')
        self.assertTrue(diagnostic['preview']['mesh_members_byte_identical'])
        self.assertTrue(Path(diagnostic['preview']['output']['path']).name.endswith('-diagnostic-preview.3mf'))
        self.assertEqual(hashlib.sha256(self.path.read_bytes()).hexdigest(), self.digest)
        self.assertEqual(json.loads((self.root/'diagnostic/assembly-report.json').read_text())['accepted'], False)

    def test_rejected_source_frame_export_keeps_engine_poses_and_verdict(self):
        for v in self.project.volumes:
            v.source_offset = np.array([1., 2., 3.])
        sol = SimpleNamespace(graph={'after': {'components': 2}}, frame_evidence={}, outliers={},
                              poses=self.poses, validation={'edges': []})
        with patch('p3d.assembly.pipeline.BambuProject', return_value=self.project), \
             patch('p3d.assembly.grouped.assemble_grouped', return_value=None), \
             patch('p3d.assembly.pipeline.AssemblySolver') as cls:
            cls.return_value.solve.return_value = sol
            r = assemble_project(str(self.path), str(self.root/'source-frame'), audit=False,
                                 diagnostic_preview=True, log=lambda *a: None)
        self.assertFalse(r['accepted'])
        self.assert_printable(r, False)
        self.assertEqual(r['poses'], {str(k): v.tolist() for k, v in self.poses.items()})
        self.assertEqual(r['preview']['purpose'], 'diagnostic_unaccepted')
        self.assertTrue(r['preview']['mesh_members_byte_identical'])

    def test_no_pose_unsolved_result_never_exports(self):
        with patch('p3d.assembly.grouped.assemble_grouped', return_value=None):
            r = assemble_project(str(self.path), str(self.root/'unsolved'), diagnostic_preview=True)
        self.assertEqual(r['status'], 'unsolved')
        self.assertNotIn('preview', r)

    def test_solved_control_is_still_a_regular_preview(self):
        with patch('p3d.assembly.grouped.assemble_grouped', return_value=self.grouped('solved')):
            r = assemble_project(str(self.path), str(self.root/'solved'), diagnostic_preview=True)
        self.assertTrue(r['accepted'])
        self.assert_printable(r, True)
        self.assertTrue(Path(r['preview']['output']['path']).name.endswith('-assembled-preview.3mf'))
        self.assertNotEqual(r['preview'].get('purpose'), 'diagnostic_unaccepted')

    def test_conflicting_preview_options_are_rejected(self):
        with self.assertRaises(SystemExit):
            build_parser().parse_args(['assemble', str(self.path), '--out', str(self.root/'x'),
                                       '--no-preview', '--diagnostic-preview'])
        with self.assertRaises(ValueError):
            assemble_project(str(self.path), str(self.root/'x'), preview=False, diagnostic_preview=True)

    def test_cli_diagnostic_still_returns_rejected_exit_code(self):
        with patch('p3d.assembly.grouped.assemble_grouped', return_value=self.grouped('failed')):
            code = main(['assemble', str(self.path), '--out', str(self.root/'cli'), '--diagnostic-preview'])
        self.assertEqual(code, 2)
        self.assertTrue((self.root/'cli/synthetic-diagnostic-preview.3mf').is_file())

    def test_unresolved_source_frame_volume_suppresses_diagnostic(self):
        for v in self.project.volumes:
            v.source_offset = np.array([1., 2., 3.])
        missing=next(iter(self.poses)); poses={k:v for k,v in self.poses.items() if k != missing}
        sol=SimpleNamespace(graph={'after':{'components':2}}, frame_evidence={},
                            outliers={missing:{'status':'failed'}}, poses=poses, validation={'edges':[]})
        with patch('p3d.assembly.pipeline.BambuProject', return_value=self.project), \
             patch('p3d.assembly.grouped.assemble_grouped', return_value=None), \
             patch('p3d.assembly.pipeline.AssemblySolver') as cls:
            cls.return_value.solve.return_value=sol
            r=assemble_project(str(self.path),str(self.root/'missing-pose'),audit=False,diagnostic_preview=True,log=lambda *a:None)
        self.assertFalse(r['accepted'])
        self.assertNotIn('preview',r)
        self.assertIn(str(missing),r['preview_unavailable_reason'])
        self.assertTrue((self.root/'missing-pose/assembly-report.json').exists())


class SourceFrameVerdictTests(unittest.TestCase):
    """The source-frame path uses placement's overlap rule and names every reason for a rejection."""

    def setUp(self):
        without_graph(self)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.path = write_bambu_like_3mf(self.root/'synthetic.3mf')
        self.project = BambuProject(str(self.path), include_modifiers=True)
        for v in self.project.volumes:
            v.source_offset = np.array([1., 2., 3.])
        self.poses = {v.object_id: v.build_matrix.copy() for v in self.project.volumes}

    def run_with(self, audit_rows, components=1):
        sol = SimpleNamespace(graph={'after': {'components': components}}, frame_evidence={}, outliers={},
                              poses=self.poses, validation={'edges': [(1, 2)]})
        with patch('p3d.assembly.pipeline.BambuProject', return_value=self.project), \
             patch('p3d.assembly.grouped.assemble_grouped', return_value=None), \
             patch('p3d.assembly.pipeline.AssemblySolver') as cls:
            cls.return_value.solve.return_value = sol
            cls.return_value.penetration_audit.return_value = audit_rows
            cls.return_value.closed.return_value = True
            return assemble_project(str(self.path), str(self.root/f'run{len(list(self.root.iterdir()))}'),
                                    log=lambda *a: None)

    def test_overlap_within_three_line_widths_is_judgment_not_rejection(self):
        r = self.run_with([{'part': 'arm#35', 'inside': 'arm#45', 'fraction': 0.002, 'max_depth_mm': 0.5}])
        self.assertEqual(r['status'], 'needs_judgment')
        self.assertFalse(r['accepted'])
        self.assertEqual(r['failures'], [])
        self.assertIn('arm#35 inside arm#45', r['judgment_items'][0])
        self.assertIn('preview', r)                                   # a regular preview, as for grouped judgment

    def test_a_small_contact_patch_on_a_large_member_is_one_component(self):
        from p3d.assembly.saved import _material_components
        big, tiny = box((200, 200, 20)), box((0.5, 0.5, 0.5), origin=(100, 100, 20))   # a crumb on a slab
        self.assertEqual(_material_components({1: big, 2: tiny}, None, n=60), 1)

    def test_a_cavity_wall_inside_another_cavity_connects_nothing(self):
        from p3d.assembly.saved import _material_components
        solid, hollow, inner = box((20, 20, 20)), box((10, 10, 10), origin=(5, 5, 5)), box((2, 2, 2), origin=(9, 9, 9))
        crumb = box((0.4, 0.4, 0.4), origin=(9.8, 9.8, 11.2))         # floats in the hollow, 0.2 mm over inner
        self.assertEqual(_material_components({1: solid, 2: crumb}, {1: [hollow, inner]}), 2)

    def test_a_small_contact_patch_on_a_large_cavity_wall_is_one_component(self):
        from p3d.assembly.saved import _material_components
        shell, hollow = box((200, 200, 40)), box((180, 180, 30), origin=(10, 10, 5))
        crumb = box((0.5, 0.5, 0.5), origin=(100, 100, 5))            # rests on the hollow's floor
        self.assertEqual(_material_components({1: shell, 2: crumb}, {1: [hollow]}, n=60), 1)

    def test_deep_overlap_and_disconnection_are_both_named(self):
        r = self.run_with([{'part': 'a#1', 'inside': 'b#2', 'fraction': 0.03, 'max_depth_mm': 7.4}], components=9)
        self.assertEqual(r['status'], 'failed')
        self.assertEqual(len(r['failures']), 2)
        self.assertIn('9 components', r['rejected_because'])
        self.assertIn('a#1 inside b#2 7.4 mm', r['rejected_because'])
        self.assertNotIn('preview', r)

    def test_clean_audit_is_solved(self):
        r = self.run_with([])
        self.assertEqual((r['status'], r['accepted']), ('solved', True))
