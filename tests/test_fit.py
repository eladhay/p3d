"""Fit search (p3d.assembly.fit): a part placed where its surface lies closest against another's, turned as stored."""
import unittest

import numpy as np

from p3d.assembly import fit, graph
from p3d.assembly.params import DEFAULT, using
from p3d.mesh.sdf import SDF
from tests.helpers import blocks, box


def read(W: dict) -> tuple:
    fields = {o: SDF(m, voxel=0.5) for o, m in W.items()}
    samples = {o: graph.boundary_samples(m, (), 1500, seed=o) for o, m in W.items()}
    return fields, samples


def side(W, fields, o, R=None):
    sample = graph.boundary_samples(W[o], (), fit.FIT.fit_samples, seed=23)
    return fit.Side(fields[o], sample, graph.inner_samples(fields[o], sample, seed=o), R)


def step_and_cube():
    step = np.zeros((20, 10, 20), bool)
    step[:, :, :10] = True
    step[:10, :, 10:] = True
    return {1: blocks(step), 2: box((10, 10, 10), origin=(60, 50, 40))}


class FitTests(unittest.TestCase):
    def test_a_cube_fits_into_the_inside_corner_of_a_step(self):
        # a 10 mm cube lies flat on any face of the step (100 mm2), but in the step's inside corner it meets two
        # faces at once (200 mm2): the fit search finds that place first, wherever the cube was laid
        W = step_and_cube()
        fields, _ = read(W)
        places = fit.pair_places(side(W, fields, 1), side(W, fields, 2))
        self.assertTrue(places)
        t, sc = places[0]
        self.assertGreater(sc, 180.0)
        lo = W[2].bounds[0] + t
        np.testing.assert_allclose(lo[[0, 2]], [10.0, 10.0], atol=0.3)          # in the corner, on the tread
        self.assertTrue(-0.3 <= lo[1] <= 0.3)                                    # flush with the step's sides
        self.assertTrue(all(s < sc for _, s in places[1:]))                      # flat on a face scores less

    def test_a_pair_too_large_for_the_grid_budget_is_gridded_coarser_and_still_found(self):
        W = step_and_cube()
        fields, _ = read(W)
        step, cube = side(W, fields, 1), side(W, fields, 2)
        self.assertEqual(fit.pair_voxel(step, cube), fit.FIT.fit_voxel)
        with using(DEFAULT.with_changes(fit={"fit_max_cells": 20000})):
            v = fit.pair_voxel(step, cube)
            cells = np.prod([a + b - 1 for a, b in zip(fit.Grids.frame(step.pts, v)[1], fit.Grids.frame(cube.pts, v)[1])])
            self.assertGreater(v, 2.4 * fit.FIT.fit_voxel)                      # past 1 mm: refined in halved steps
            self.assertLessEqual(cells, 20000)
            k = np.log(v / fit.FIT.fit_voxel) / np.log(fit.COARSER)                 # a step of the voxel ladder
            self.assertAlmostEqual(k, round(k), places=6)
            t, sc = fit.pair_places(step, cube)[0]
        self.assertGreater(sc, 180.0)                                            # refined on the surfaces as before,
        np.testing.assert_allclose((W[2].bounds[0] + t)[[0, 2]], [10.0, 10.0], atol=0.4)   # within the contact band
        with using(DEFAULT.with_changes(fit={"fit_max_cells": 10})):             # under the padded minimum
            v = fit.pair_voxel(step, cube)
        self.assertTrue(np.ptp(step.pts, 0).max() <= v < fit.COARSER * np.ptp(step.pts, 0).max())

    def test_a_search_over_its_total_budget_grids_every_pair_coarser(self):
        W = step_and_cube()
        fields, _ = read(W)
        step, cube = side(W, fields, 1), side(W, fields, 2)
        plan = [(step.pts, cube.pts)] * 3                                        # three such pairs
        self.assertIsNone(fit.search_cap(plan))
        whole = 3 * fit._cells(step.pts, cube.pts, fit.FIT.fit_voxel)
        with using(DEFAULT.with_changes(fit={"fit_total_cells": int(whole / 4)})):
            cap = fit.search_cap(plan)
            self.assertLess(cap, fit.FIT.fit_max_cells)
            v = fit.pair_voxel(step, cube, cap)
            self.assertGreater(v, fit.FIT.fit_voxel)
            self.assertLessEqual(3 * fit._cells(step.pts, cube.pts, v), whole / 4)
        with using(DEFAULT.with_changes(fit={"fit_total_cells": 10})):           # under the padded minimum
            cap = fit.search_cap(plan)
            self.assertGreaterEqual(fit.pair_voxel(step, cube, cap), np.ptp(step.pts, 0).max())

    def test_a_flat_maximum_gives_one_peak_not_a_row_of_them(self):
        # a small flat face free to slide over a larger one: every cell of the plateau is a maximum of its
        # neighbourhood, but only one place per FIT_APART is screened, so other places still get their turn
        score = np.zeros((40, 40, 10), np.float32)
        score[5:35, 5:35, 5] = 10.0                                              # the plateau, far wider than 3 cells
        score[38, 38, 5] = 4.0                                                   # a lesser place elsewhere
        score[38, 2:5, 5] = 6.0                                                  # and a small flat one
        cells = [tuple(c) for c in np.stack(np.unravel_index(fit._peaks(score, 3, 48), score.shape), 1)]
        self.assertEqual(cells, [(19, 19, 5), (38, 3, 5), (38, 38, 5)])          # best first, one per plateau, its
        self.assertEqual(len(fit._peaks(score, 3, 2)), 2)                        # cell nearest the centre
        self.assertEqual(len(fit._peaks(np.zeros((5, 5, 5)), 1, 48)), 0)

    def test_the_part_with_less_surface_is_the_one_docked(self):
        W = {1: box((40, 40, 10)), 2: box((10, 10, 2), origin=(80, 80, 80))}
        fields, _ = read(W)
        big, small = side(W, fields, 1), side(W, fields, 2)
        self.assertEqual([tuple(np.round(t, 6)) for t, _ in fit.pair_places(small, big)],
                         [tuple(np.round(-t, 6)) for t, _ in fit.pair_places(big, small)])

    def test_candidates_go_both_ways_and_through_a_root_laid_turned(self):
        # a plate free beside a block: offered on the block (and the block on it, were the block free), each pose
        # lying flat with no depth, scored by the area met; with the block laid turned, the plate is read through
        # that turn and every candidate onto the block carries it
        W = {1: box((20, 20, 20)), 2: box((10, 10, 2), origin=(60, 60, 60))}
        fields, samples = read(W)
        seen = []

        def cache(a, b, R, cap, compute):
            seen.append((a, b, R, cap))
            return compute()
        dense = lambda o: graph.boundary_samples(W[o], (), fit.FIT.fit_samples, seed=23)
        found = fit.fit_candidates([2], [1, 2], fields, samples, dense, lambda o: None, cache, log=lambda s: None)
        self.assertTrue(found)
        self.assertEqual({(x.child, x.parent, x.source) for x in found}, {(2, 1, "contact")})
        best = max(found, key=lambda x: x.score)
        np.testing.assert_allclose(best.R, np.eye(3))
        self.assertTrue(best.evidence["fit"])
        self.assertGreater(best.evidence["fit_mm2"], 90.0)                      # a whole 10 x 10 face on the block
        self.assertLess(best.evidence["penetrating"], 0.01)
        a = best.evidence["fit_mm2"]
        self.assertAlmostEqual(best.score, graph.CONTACT.contact_weight * a / (a + fit.FIT.fit_half_mm2), places=1)
        pts, _ = graph._weighted(samples[2])
        d = fields[1](pts @ best.R.T + best.t)
        self.assertGreater(float(np.mean(np.abs(d) <= 0.3)), 0.25)
        self.assertGreater(float(d.min()), -0.3)

        both = fit.fit_candidates([1, 2], [1, 2], fields, samples, dense, lambda o: None, cache, log=lambda s: None)
        self.assertEqual({(x.child, x.parent) for x in both}, {(2, 1), (1, 2)})
        for x in (x for x in both if x.child == 1):                              # the inverse of a plate pose
            inverse = [y for y in both if y.child == 2 and np.allclose(y.R.T @ -y.t, x.t, atol=1e-6)]
            self.assertTrue(inverse)

        turned = graph._about(np.array([1.0, 0, 0]), np.radians(90.0))
        seen.clear()
        found = fit.fit_candidates([2], [1, 2], fields, samples, dense, lambda o: None, cache, turns={1: turned},
                                   log=lambda s: None)
        self.assertTrue(found)
        np.testing.assert_allclose(seen[0][2], turned)                           # the plate read through the turn
        self.assertIsNone(seen[0][3])                                            # within the total budget
        for x in found:
            np.testing.assert_allclose(x.R, turned)
            d = fields[1](pts @ x.R.T + x.t)
            self.assertGreater(float(d.min()), -0.3)


if __name__ == "__main__":
    unittest.main()
