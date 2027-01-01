import csv
from pathlib import Path
import subprocess
import tempfile
import unittest

import reproduce as rep


class ReproductionTest(unittest.TestCase):
    def test_upstream(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            rep.export_author(dest, False)
            for name in ["main.py", "trainer.py", "models/fm.py", *rep.CONFIG.values()]:
                original = subprocess.check_output(["git", "show", f"{rep.UPSTREAM}:{name}"],
                                                   cwd=rep.ROOT)
                self.assertEqual((dest/name).read_bytes().replace(b"\r\n", b"\n"),
                                 original.replace(b"\r\n", b"\n"))
            rep.export_author(dest, True)
            for name in ["models/fm.py", "trainer.py"]:
                compile((dest/name).read_bytes(), name, "exec")
            self.assertIn("if not self.args.use_features and", (dest/"models/fm.py").read_text("utf8"))
            self.assertNotIn("self.data_loader['test_gzsl']", (dest/"trainer.py").read_text("utf8"))

    def test_metrics(self):
        log = "INFO Iter 1200: ZSL Accuracy: 51.44% \nINFO Best ZSL Results: 53.00%"
        self.assertEqual(rep.parse_log(log), dict(final_1200=51.44, best_diagnostic=53.0))
        with self.assertRaises(ValueError):
            rep.parse_log(log + "\n" + log)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rep.summarize(root, "official", [("48_12", 1, rep.parse_log(log))])
            self.assertIn("51.440", (root/"report.md").read_text("utf8"))
            base = dict(mid=50., early=51., changes=0, n=4)
            rows = [("48_12", 1, dict(base, zero_mu=52.)), ("48_12", 2, dict(base, zero_mu=50.)),
                    ("pku1", 1, dict(base, FF=49.))]
            rep.summarize(root, "ff", rows)
            with (root/"seeds.csv").open() as f:
                self.assertEqual([float(r["vs_early_pp"]) for r in csv.DictReader(f)], [1., -1., -2.])
            self.assertIn("51.000 ± 1.414", (root/"report.md").read_text("utf8"))
