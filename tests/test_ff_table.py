import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from run_ff_table import SPLITS, configure, full_mse, gzsl_predict, metrics, report


class FFTableTests(unittest.TestCase):
    def test_config(self):
        for key in SPLITS:
            a = configure(key, 1, Path("unused"), "GZSL")
            self.assertEqual(a.setting, "GZSL")
            self.assertEqual((a.total_iter, a.calibration_factor), (1200, .75))
            self.assertEqual(len(a.mixed_weights), 2)

    def test_mse_and_domain(self):
        # Best seen MSE 1, best unseen MSE 1.25. Removing the common 1
        # before the ratio changes the domain, although argmin is unchanged.
        u = torch.ones(1, 2)
        p = torch.tensor([[[.5, .5], [2.5, 2.5]], [[0., 0.], [2., 2.]]])
        bank = (p.mean(1).T, p.square().mean((1, 2)), None)
        err = full_mse(u, bank)
        torch.testing.assert_close(err, (p-u).square().mean((1, 2))[None])
        self.assertEqual(gzsl_predict(err, [1], [0], .75).item(), 0)
        self.assertEqual(gzsl_predict(err-1, [1], [0], .75).item(), 1)
        self.assertEqual(gzsl_predict(torch.tensor([[4., 3.]]), [1], [0], .75).item(), 1)

    def test_sample_weighting_and_h(self):
        y = np.array([1, 1, 1, 3, 2, 2])
        pred = np.array([1, 1, 1, 2, 1, 2])
        self.assertEqual(metrics(y, pred, [1, 3], "GZSL"), {"S": 75., "U": 50., "H": 60.})
        self.assertEqual(metrics(y, y+1, [1, 3], "GZSL")["H"], 0.)

    def test_per_seed_h_before_averaging(self):
        def record(data):
            return {"step": 1200, "methods": {m: data for m in ("Flora", "Early", "FF")}}
        groups = {}
        for i, s in enumerate([20., 80.], 1):
            groups["55_5", i] = {"ZSL": record({"Acc": 75.}),
                                 "GZSL": record({"S": s, "U": 100-s, "H": 32.})}
        with tempfile.TemporaryDirectory() as tmp:
            report(Path(tmp), groups)
            with (Path(tmp)/"table1.csv").open() as f:
                ff = list(csv.DictReader(f))[-1]
            self.assertEqual((ff["Method"], ff["55_5_S"], ff["55_5_H"]), ("FF", "50.00", "32.00"))
