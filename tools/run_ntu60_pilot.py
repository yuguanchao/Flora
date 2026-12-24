#!/usr/bin/env python3
"""Run the competence-filtered two-expert NTU-60 ZSL pilot.

This is deliberately just two independent Flora runs:
  1. full skeleton  -> error matrix F
  2. upper-body-only expert trained/scored only on upper-competent classes -> U
Then evaluate: restrict F's top-k candidates to U's competent classes, rerank
only those with U, and fall back to full for everything else.

The default output directories are NEW (output/robust_comp/) so the previous
unfiltered upper-only run under output/robust/ is not overwritten.

Example (from the Flora repository root):
    python tools/run_ntu60_pilot.py

Run it in an activated environment that already has torch/CUDA, CLIP,
Shift-GCN weights, and data/ntu60/NTU60_CS.npz prepared.
"""

import argparse
import os
import subprocess
import sys

import numpy as np


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(cmd):
    print("\n>>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/robust/ntu60_xsub_unseen12_raw.yaml")
    parser.add_argument("--full-out", default="output/robust_comp/ntu60_unseen12_full")
    parser.add_argument("--upper-out", default="output/robust_comp/ntu60_unseen12_upper_only")
    parser.add_argument("--report", default="output/robust_comp/ntu60_unseen12_rerank.json")
    parser.add_argument("--skip-full", action="store_true")
    parser.add_argument("--skip-upper", action="store_true")
    parser.add_argument("--ks", nargs="+", type=int, default=[1, 2, 3, 5, 8, 12])
    parser.add_argument("--seed", type=int, default=1,
                        help="random seed passed to both main.py runs (default: 1)")
    args = parser.parse_args()

    py = sys.executable
    if not args.skip_full:
        run([py, "main.py", "--config", args.config,
             "--mask-mode", "none", "--out-dir", args.full_out,
             "--seed", str(args.seed)])
    if not args.skip_upper:
        run([py, "main.py", "--config", args.config,
             "--mask-mode", "upper_only", "--out-dir", args.upper_out,
             "--seed", str(args.seed)])

    full_scores = os.path.join(args.full_out, "zsl_scores.npz")
    upper_scores = os.path.join(args.upper_out, "zsl_scores.npz")
    # Splits with fewer unseen classes (e.g. NTU-60 55/5 has C=5) cannot have
    # a top-8/top-12 column; keep only valid k values instead of crashing after
    # both trainings have already finished.
    with np.load(full_scores) as score_file:
        c_full = len(score_file["classes"])
    ks = [k for k in args.ks if 1 <= k <= c_full]
    ignored = [k for k in args.ks if k not in ks]
    if ignored:
        print("Skipping ks larger than the full candidate count {}: {}".format(c_full, ignored), flush=True)
    if not ks:
        raise ValueError("no valid k in --ks {} for {} candidates".format(args.ks, c_full))
    run([py, "tools/evaluate_rerank.py", "--full", full_scores,
         "--expert", upper_scores, "--ks", *[str(k) for k in ks],
         "--json", args.report])


if __name__ == "__main__":
    main()
