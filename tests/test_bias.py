import unittest

import numpy as np

from run_bias import reference_indices, score_variants


class CalibrationTest(unittest.TestCase):
    def test_offsets_and_scale(self):
        e = np.array([[2., 4., 1.], [6., 4., 3.]])
        raw = np.array([[1., 2., 3.], [3., 4., 5.]])
        fused = raw + [1., -1., 0.]
        v = score_variants(e, (fused, raw))
        np.testing.assert_array_equal(v["B0"], e)
        np.testing.assert_allclose(v["B1"], [[-2., 0., -1.], [2., 0., 1.]])
        np.testing.assert_allclose(v["B2"], [[-1., 0., -1.], [1., 0., 1.]])
        np.testing.assert_allclose(v["B3"], e - [3., 2., 4.])
        np.testing.assert_allclose(v["B4"], e - [1., -1., 0.])
        np.testing.assert_array_equal(score_variants(e, (raw, raw))["B4"], e)

    def test_seen_methods_ignore_other_queries(self):
        e = np.array([[1., 2.], [2., 1.]])
        ref = (e, e / 2)
        batch = score_variants(e, ref)
        single = score_variants(e[:1], ref)
        for name in ("B3", "B4"):
            np.testing.assert_array_equal(batch[name][:1], single[name])
        self.assertEqual(set(score_variants(e)), {"B0", "B1", "B2"})

    def test_balanced_and_disjoint(self):
        y = np.repeat([0, 13, 17, 32], [5, 7, 3, 4])
        idx = reference_indices(y, [13, 32], 3, 43)
        self.assertEqual(len(set(idx)), 6)
        np.testing.assert_array_equal(sorted(y[idx]), [13]*3 + [32]*3)
        np.testing.assert_array_equal(idx, reference_indices(y, [13, 32], 3, 43))
        with self.assertRaises(ValueError):
            reference_indices(y, [13, 32], 5, 43)


if __name__ == "__main__":
    unittest.main()
