import unittest
from pathlib import Path

import numpy as np

from run_srfc import BANK_SEED, CONFIGS, PER_CLASS, measure, setup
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

    def test_reject_proxy_cache_and_contaminated_bank(self):
        args, data = self.fixture("48_12")
        with self.assertRaises(ValueError):
            measure(dict(data, classes=data["classes"][:8]), args)
        data["ref_labels"][0] = data["classes"][0]
        with self.assertRaises(ValueError):
            measure(data, args)


if __name__ == "__main__":
    unittest.main()
