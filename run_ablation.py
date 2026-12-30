"""Run matched NTU60 48/12 ZSL experiments and summarize fixed-step results."""
import argparse
import csv
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CCF = ["--ccf", "--ccf-negatives", "3", "--ccf-temperature", "0.5", "--ccf-weight", "0.01"]
V3 = CCF + ["--ccf-keep-conflow"]
V4 = V3 + ["--ccf-sampling", "semantic"]
RECON = {f"r{i}": ["--recon", f"r{i}"] for i in range(6)}
ACR = {f"a{i}": ["--s2t-weight", str(alpha)]
       for i, alpha in enumerate([1., 1.2, 1.4, 1.6, 1.8, 0.6])}
ACR.update({mode: ["--acr", mode] for mode in ("adaptive", "reverse", "shuffle")})
RUNS = {
    **ACR,
    **RECON,
    "baseline": [], "pure": ["--lambda-cfm", "0"], "v2": CCF,
    "v3": V3, "v4": V4, "cda": ["--cda"],
    "cda_v3": ["--cda"] + V3, "cda_v4": ["--cda"] + V4,
}


def report_paired(summary):
    """Report paired differences in percentage points, without selecting test peaks."""
    with summary.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for metric in ("final_1200", "mean_last6"):
        by_seed = {}
        for row in rows:
            by_seed.setdefault(row["seed"], {})[row["run"]] = float(row[metric])
        deltas = {}
        for seed, scores in by_seed.items():
            if {"r0", "r1", "r2", "r3"} <= scores.keys():
                # Average marginal effect with and without the opposite direction.
                both, t, s, neither = (scores[k] for k in ("r0", "r2", "r1", "r3"))
                deltas.setdefault("S2T", []).append((both - t + s - neither) / 2)
                deltas.setdefault("T2S", []).append((both - s + t - neither) / 2)
                deltas.setdefault("S2T minus T2S", []).append(s - t)
            if "a0" in scores:
                for name in ACR:
                    if name != "a0" and name in scores:
                        deltas.setdefault(name + " minus a0", []).append(scores[name] - scores["a0"])
        for key, values in deltas.items():
            sd = f"{statistics.stdev(values):.3f}" if len(values) > 1 else "n/a"
            print(f"{metric} {key}: mean={statistics.mean(values):+.3f} pp, sd={sd}, n={len(values)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--reconstruction", action="store_true", help="Run R0 through R5 with original Flow")
    group.add_argument("--acr-validation", action="store_true", help="Screen nine ACR settings on held-out training classes")
    group.add_argument("--runs", nargs="+", choices=RUNS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1])
    parser.add_argument("--val-classes", type=int, help="Proxy holdout size (default 8 for --acr-validation)")
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--out", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    runs = list(RECON) if args.reconstruction else args.runs or ["baseline", "v3", "v4", "cda", "cda_v4"]
    default_dir = "output/recon48" if all(name in RECON for name in runs) else "output/ablation48"
    if args.acr_validation:
        runs = list(ACR)
    if any(name in ACR for name in runs):
        default_dir = "output/acr48"
    holdout = args.val_classes if args.val_classes is not None else (8 if args.acr_validation else 0)
    if args.acr_validation and not holdout:
        parser.error("--acr-validation requires held-out training classes")
    if holdout and not 2 <= holdout <= 46:
        parser.error("Use 2 to 46 validation classes")
    root = ROOT / (args.out or default_dir)
    if holdout:
        root = root / f"proxy{holdout}_split{args.split_seed}"
    summary = root / "summary.csv"
    for seed in args.seeds:
        for name in runs:
            dest = root / f"{name}_seed{seed}"
            cmd = [sys.executable, "main.py", "--config", "configs/synse/ntu60_xsub_unseen12.yaml",
                   "--seed", str(seed), "--out-dir", str(dest), *RUNS[name]]
            if holdout:
                cmd.extend(["--val-classes", str(holdout), "--split-seed", str(args.split_seed)])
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


    if not args.dry_run:
        report_paired(summary)


if __name__ == "__main__":
    main()
