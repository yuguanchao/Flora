"""Run matched NTU60 48/12 ZSL experiments and summarize fixed-step results."""
import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CCF = ["--ccf", "--ccf-negatives", "3", "--ccf-temperature", "0.5", "--ccf-weight", "0.01"]
V3 = CCF + ["--ccf-keep-conflow"]
V4 = V3 + ["--ccf-sampling", "semantic"]
RECON = {f"r{i}": ["--recon", f"r{i}"] for i in range(6)}
RUNS = {
    **RECON,
    "baseline": [], "pure": ["--lambda-cfm", "0"], "v2": CCF,
    "v3": V3, "v4": V4, "cda": ["--cda"],
    "cda_v3": ["--cda"] + V3, "cda_v4": ["--cda"] + V4,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--reconstruction", action="store_true", help="Run R0 through R5 with original Flow")
    group.add_argument("--runs", nargs="+", choices=RUNS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1])
    parser.add_argument("--out", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    runs = list(RECON) if args.reconstruction else args.runs or ["baseline", "v3", "v4", "cda", "cda_v4"]
    default_dir = "output/recon48" if all(name in RECON for name in runs) else "output/ablation48"
    root = ROOT / (args.out or default_dir)
    summary = root / "summary.csv"
    for seed in args.seeds:
        for name in runs:
            dest = root / f"{name}_seed{seed}"
            cmd = [sys.executable, "main.py", "--config", "configs/synse/ntu60_xsub_unseen12.yaml",
                   "--seed", str(seed), "--out-dir", str(dest), *RUNS[name]]
            print(" ".join(cmd), flush=True)
            if args.dry_run:
                continue
            # Flora appends to run.log. Never mix an interrupted run with a new run.
            dest.mkdir(parents=True, exist_ok=False)
            subprocess.run(cmd, cwd=ROOT, check=True)
            log = (dest / "run.log").read_text(encoding="utf-8")
            acc = {int(i): float(x) for i, x in re.findall(r"Iter (\d+): ZSL Accuracy: ([\d.]+)%", log)}
            tail = [acc[i] for i in range(1150, 1201, 10)]
            header = not summary.exists()
            with summary.open("a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if header:
                    writer.writerow(["run", "seed", "final_1200", "mean_last6", "best_diagnostic"])
                writer.writerow([name, seed, acc[1200], round(sum(tail)/6, 3), max(acc.values())])
            print(f"{name} seed={seed} final={acc[1200]:.2f}% last6={sum(tail)/6:.3f}%", flush=True)


if __name__ == "__main__":
    main()
