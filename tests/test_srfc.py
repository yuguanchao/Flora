import unittest
from pathlib import Path

import numpy as np

from run_srfc import BANK_SEED, CONFIGS, PER_CLASS, measure, measure_pair, setup
from utils.utils import task_definition


class SynSETest(unittest.TestCase):
    def fixture(self, protocol):
        args = setup(protocol, 1, Path("unused"))
        _, ids, seen, *_ = task_definition(args.task_name)
        rng = np.random.default_rng(4)
        source = np.repeat(seen, PER_CLASS)
        labels = np.repeat(ids, np.arange(1, len(ids) + 1))
        data = dict(task=args.task_name, seed=1, step=1200, classes=ids, seen=seen,
                    labels=labels, errors=rng.random((len(labels), len(ids))),
                    ref_labels=source, reference=rng.random((len(source), len(ids))),
                    indices=np.arange(len(source)), bank_seed=BANK_SEED)
        return args, data

    def test_official_splits_and_scores(self):
        for protocol in CONFIGS:
            with self.subTest(protocol=protocol):
                args, data = self.fixture(protocol)
                ids = np.array(data["classes"])
                self.assertEqual((len(data["seen"]), len(ids)), tuple(map(int, protocol.split("_"))))
                self.assertFalse(set(data["seen"]) & set(ids))
                row, details = measure(data, args)
                self.assertEqual(len(details), 2*len(ids))
                for method, scale in (("Flora", 0), ("SRFC", .25)):
                    e = data["errors"] - scale*data["reference"].mean(0)
                    correct = ids[e.argmin(1)] == data["labels"]
                    self.assertAlmostEqual(row[method], 100*correct.mean())
                    recalls = [correct[data["labels"] == c].mean() for c in ids]
                    self.assertAlmostEqual(row[method + "_macro"], 100*np.mean(recalls))

    def test_time_pair_uses_time_specific_references(self):
        args, data = self.fixture("55_5")
        with self.assertRaises(ValueError):
            measure_pair(data, args)
        # At 0.5 all references tie. At 0.1 they favor a correction for class 0.
        y = data["labels"]
        mid = np.ones_like(data["errors"])
        mid[:, 1] = 0.9
        early = mid.copy()
        early[:, 2] = 0.8
        ref = np.ones_like(data["reference"])
        other = ref.copy()
        other[:, 0] += 2
        data.update(times=[.5, .1], errors=np.stack([mid, early]), reference=np.stack([ref, other]))
        row, details = measure_pair(data, args)
        expected = [100*(y == c).mean() for c in data["classes"]]
        self.assertAlmostEqual(row["Flora"], expected[1])
        self.assertAlmostEqual(row["SRFC"], expected[1])
        self.assertAlmostEqual(row["early"], expected[2])
        self.assertAlmostEqual(row["early_SRFC"], expected[0])
        self.assertAlmostEqual(row["Sgain"], expected[0]-expected[2])
        self.assertAlmostEqual(row["Tgain"], expected[0]-expected[1])
        self.assertAlmostEqual(row["interaction"], row["Sgain"]-row["delta_pp"])
        self.assertEqual(len(details), 4*len(data["classes"]))
        with self.assertRaises(ValueError):
            measure_pair(dict(data, times=[.1, .5]), args)

    def test_reject_proxy_cache_and_contaminated_bank(self):
        args, data = self.fixture("48_12")
        with self.assertRaises(ValueError):
            measure(dict(data, classes=data["classes"][:8]), args)
        data["ref_labels"][0] = data["classes"][0]
        with self.assertRaises(ValueError):
            measure(data, args)


if __name__ == "__main__":
    unittest.main()
