"""Independent small checks, including a sign counterexample."""
from itertools import combinations, product
import unittest

import numpy as np

from pilot import counts, homolog, permute, rectangles, residual
from sources import top_edges
from writer import recover, write_block


class PilotTests(unittest.TestCase):
    def test_orientation_and_rank(self):
        for weights, rank in [((2, 4, 3, 6), 1), ((2, -4, 3, 6), 2),
                              ((-.25, .125, -.50, .25), 1)]:
            record, graph = write_block(weights)
            self.assertEqual(record["rank"], rank)
            out = graph.eval_batch([[2, -5, 1, 0], [2, -5, 0, 1]])
            np.testing.assert_allclose(out, [2, -5] @ np.asarray(weights).reshape(2, 2))

    def test_frobenius_residual(self):
        w = np.array(list(product([-3., -1., 1., 3.], repeat=4)))
        sv = np.linalg.svd(w.reshape(-1, 2, 2), compute_uv=False)
        np.testing.assert_allclose(residual(w), sv[:, 1]/np.linalg.norm(sv, axis=1),
                                   atol=1e-14)
        np.testing.assert_allclose(residual(-.5*w), residual(w))

    def test_rectangles_and_subsets(self):
        a = np.array([[5., 3., 1., 2.], [1., 3., 0., 2.], [0., 2., 1., 3.]])
        ids, rows, cols = rectangles(a)
        expected = [(i, j, k, l) for i, j in combinations(range(3), 2)
                    for k, l in combinations(range(4), 2)
                    if a[np.ix_([i, j], [k, l])].all()]
        np.testing.assert_array_equal(ids, expected)
        self.assertTrue(homolog("AVBL", "AVBR"))
        self.assertFalse(homolog("AVM", "PVR"))
        self.assertFalse(homolog("AVBL", "AVAL"))
        self.assertEqual(len(rectangles(np.eye(3))[0]), 0)
        np.testing.assert_array_equal(counts(np.array([0., .1, .11]),
                                             np.array([0, 1, 1], bool)), [2, 1, 1, 0])

    def test_null_direction_and_overlap(self):
        a = np.tile([1., 3., 7.], (3, 1))
        _, rows, cols = rectangles(a)
        by_col = permute(a, rows, cols, 1, 74, None, draws=101)
        np.testing.assert_array_equal(by_col, np.full((101, 2), 9))
        by_row = permute(a, rows, cols, 0, 74, None, draws=101)
        self.assertLess(by_row[:, 1].mean(), 9)
        np.testing.assert_array_equal(by_row, permute(a.T, rows, cols, 1, 74, None, draws=101))

    def test_threshold_and_sign(self):
        np.testing.assert_array_equal(top_edges(np.array([[-2., .01, 3.]]), 2),
                                      [[-2., 0., 3.]])
        with self.assertRaises(ValueError):
            top_edges(np.array([1., -1.]), 1)

    def test_held_out_relu(self):
        x = np.random.default_rng(74111).normal(size=(96, 2))
        g = recover(x, np.abs(x.sum(1))).graph
        self.assertEqual(g.kind, "operator_dag")
        u = np.array([[2., -2.], [3., -2.], [1., -7.], [-4., -1.]])
        np.testing.assert_allclose(g.eval_batch(u), [0., 1., 6., 5.])


if __name__ == "__main__":
    unittest.main()
