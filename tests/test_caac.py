import unittest

import numpy as np

from run_caac import measure
from utils.flow_calibration import fit_offsets


class CalibrationAgreementTest(unittest.TestCase):
    def test_per_action_centering_and_sign_agreement(self):
        # Unequal counts must not give class 11 extra weight.
        ref = np.array([[5., 2., 2.], [5., 2., 2.], [8., 10., 6.]])
        offsets, b, r, ratio = fit_offsets(ref, [11, 11, 12])
        np.testing.assert_allclose(b, [1., .5, -1.5])
        np.testing.assert_allclose(r, [1., 1/3, 1.])
        np.testing.assert_allclose(offsets["SRFC"], .25*b)
        raw = .25*b*r
        np.testing.assert_allclose(offsets["CAAC"], raw - raw.mean())
        self.assertTrue(0 < ratio < 1)
        self.assertAlmostEqual(np.linalg.norm(offsets["Matched"]), np.linalg.norm(offsets["CAAC"]))
        np.testing.assert_allclose(offsets["Matched"], ratio*offsets["SRFC"])

    def test_invariance_to_sample_difficulty_and_row_order(self):
        ref = np.array([[1., 2., 5.], [3., 0., 1.], [4., 2., 0.]])
        shifted = ref + np.array([[30.], [9.], [3.]])
        orig = fit_offsets(ref, [5, 5, 3])[0]
        other = fit_offsets(shifted[::-1], [3, 5, 5])[0]
        for method in orig:
            np.testing.assert_allclose(orig[method], other[method], atol=1e-12)

    def test_balanced_reference_matches_previous_sweep(self):
        rng = np.random.default_rng(2026)
        ref = rng.random((12, 3))
        errors = rng.random((35, 3))
        ids = np.array([3, 7, 9])
        labels = np.resize(ids, 35)
        rows, details = measure(errors, labels, ids, ref, np.repeat([0, 1, 2], 4), 43, 1)
        pred = ids[(errors - .25*(ref.mean(0)-ref.mean())).argmin(-1)]
        self.assertEqual(len(details), 12)
        by_name = {r["run"]: r for r in rows}
        self.assertAlmostEqual(by_name["SRFC"]["acc"], 100*(pred == labels).mean())
        self.assertAlmostEqual(by_name["CAAC"]["vs_Matched"],
                               by_name["CAAC"]["acc"] - by_name["Matched"]["acc"])

    def test_neutral_and_invalid_inputs(self):
        offsets, _, r, ratio = fit_offsets([[1., 3.], [3., 1.]], [2, 4])
        self.assertEqual(ratio, 0)
        np.testing.assert_array_equal(r, [0., 0.])
        for values in offsets.values():
            np.testing.assert_array_equal(values, [0., 0.])
        with self.assertRaises(ValueError):
            fit_offsets([[1., 2.], [3., 4.]], [2, 2])
        with self.assertRaises(ValueError):
            fit_offsets([[1., 2.], [3., np.nan]], [2, 4])


if __name__ == "__main__":
    unittest.main()
