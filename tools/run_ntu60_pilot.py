#!/usr/bin/env python3
"""Run the first two-expert NTU-60 ZSL pilot and its top-k rerank analysis.

This is deliberately just two independent Flora runs:
  1. full skeleton  -> error matrix F
  2. upper-body-only expert -> error matrix U
Then evaluate: take F's top-k candidates and rerank only those with U.

Example (from the Flora repository root):
    python tools/run_ntu60_pilot.py

Run it in an activated environment that already has torch/CUDA, CLIP,
Shift-GCN weights, and data/ntu60/NTU60_CS.npz prepared.
"""

import argparse
import os
import subprocess
import sys


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(cmd):
    print("\n>>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/robust/ntu60_xsub_unseen12_raw.yaml")
    parser.add_argument("--full-out", default="output/robust/ntu60_unseen12_full")
    parser.add_argument("--upper-out", default="output/robust/ntu60_unseen12_upper_only")
    parser.add_argument("--skip-full", action="store_true")
    parser.add_argument("--skip-upper", action="store_true")
    parser.add_argument("--ks", nargs="+", type=int, default=[1, 2, 3, 5, 8, 12])
    args = parser.parse_args()

    py = sys.executable
    if not args.skip_full:
        run([py, "main.py", "--config", args.config,
             "--mask-mode", "none", "--out-dir", args.full_out])
    if not args.skip_upper:
        run([py, "main.py", "--config", args.config,
             "--mask-mode", "upper_only", "--out-dir", args.upper_out])

    full_scores = os.path.join(args.full_out, "zsl_scores.npz")
    upper_scores = os.path.join(args.upper_out, "zsl_scores.npz")
    report = os.path.join("output", "robust", "ntu60_unseen12_rerank.json")
    run([py, "tools/evaluate_rerank.py", "--full", full_scores,
         "--expert", upper_scores, "--ks", *[str(k) for k in args.ks],
         "--json", report])


if __name__ == "__main__":
    main()
