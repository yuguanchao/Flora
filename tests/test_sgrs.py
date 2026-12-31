import unittest

import numpy as np

from run_sgrs import fit_selection, score, selection_weights


class SelectionTest(unittest.TestCase):
    def test_soft_and_hard_directions(self):
        sim = np.array([[.9, .1], [.5, .4], [.3, .8]])
        weights = selection_weights(sim, 1, .1, 12, 42)
        for w in weights.values():
            np.testing.assert_allclose(w.sum(axis=1), 1)
        for name in ("S2", "S4"):
            np.testing.assert_array_equal(weights[name][0].argmax(axis=0), [0, 2])
        for name in ("S3", "S5"):
            np.testing.assert_array_equal(weights[name][0].argmax(axis=0), [2, 0])
        self.assertAlmostEqual(weights["S2"][0, 0, 0] / weights["S2"][0, 1, 0], np.exp(4))

    def test_random_k_reproducible_without_semantics(self):
        sim = np.arange(21).reshape(7, 3)
        draws = selection_weights(sim, 3, .1, 100, 44)["S6"]
        again = selection_weights(-sim, 3, .1, 100, 44)["S6"]
        np.testing.assert_array_equal(draws, again)
        np.testing.assert_array_equal((draws > 0).sum(axis=1), np.full((100, 3), 3))
        self.assertGreater(len(np.unique(draws, axis=0)), 1)

    def test_grouping_and_weighted_error(self):
        # Candidate IDs 2 and 5, seen IDs 0, 3 and 4. Labels are shuffled.
        text = np.array([[1, 0], [0, 0], [1, 0], [1, 1], [0, 1], [0, 1]])
        ids = np.array([2, 5])
        source = np.array([4, 0, 3, 4, 0, 3])
        ref = np.array([[9, 6], [1, 2], [4, 2], [5, 4], [3, 4], [4, 2]])
        offsets, _, _, means = fit_selection(ref, source, ids, text, 42, k=1)
        np.testing.assert_allclose(means, [[2, 3], [4, 2], [7, 5]])
        np.testing.assert_array_equal(offsets["S0"], [[0, 0]])
        np.testing.assert_allclose(offsets["S1"][0], .25*(ref.mean(0)-ref.mean()))
        np.testing.assert_allclose(offsets["S4"], [[-.375, .375]])
        np.testing.assert_allclose(offsets["S5"], [[.5, -.5]])
        with self.assertRaises(ValueError):
            fit_selection(ref, source, np.array([0, 2]), text, 42, k=1)

    def test_random_control_averages_accuracies(self):
        zero = np.zeros((1, 2))
        offsets = {"S0": zero, "S1": zero, "S6": np.array([[2., -2.], [-2., 2.]])}
        rows, _ = score([[0, 1], [1, 0]], np.array([3, 5]), np.array([3, 5]), offsets, 42, 1)
        # Mean offsets would give 100%, each individual draw gives 50%.
        self.assertEqual(rows[2]["acc"], 50)
        self.assertEqual(rows[2]["vs_S1"], -50)
        self.assertEqual(rows[2]["zero_cls"], 1)

    def test_reject_bad_parameters(self):
        for k, t, draws in [(0, .1, 10), (3, .1, 10), (1, 0, 10), (1, .1, 0)]:
            with self.assertRaises(ValueError):
                selection_weights(np.ones((3, 2)), k, t, draws, 42)


if __name__ == "__main__":
    unittest.main()
