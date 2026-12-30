"""Paired NTU60 proxy graph interventions, with two training jobs per split/seed."""
import argparse
import csv
from pathlib import Path
import re
import statistics
import subprocess
import sys

import numpy as np

from run_diagnostics import ROOT, paired
from utils.diagnosis import analyze, write_rows

GROUPS = {"shared": ("d0", "d3", "d4", "d6", "d7"), "mutual": ("d5",)}


def train(folder, group, split, seed, dry):
    cmd = [sys.executable, "main.py", "--config", "configs/synse/ntu60_xsub_unseen12.yaml",
           "--seed", str(seed), "--val-classes", "8", "--split-seed", str(split),
           "--diagnose", "--graph-eval", group, "--out-dir", str(folder)]
    if dry:
        print(" ".join(cmd))
        return
    files = [folder / run / "diagnostics.npz" for run in GROUPS[group]]
    if (folder / "final.pt").is_file() and all(p.is_file() for p in files):
        print("Using cached", folder.name)
        return
    if folder.exists():
        i = 1
        while folder.with_name(f"{folder.name}_partial{i}").exists():
            i += 1
        folder.rename(folder.with_name(f"{folder.name}_partial{i}"))
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def check_shared(folder):
    # Identity controls: all unmodified columns must be bit-for-bit identical.
    with np.load(folder / "d0/diagnostics.npz") as base:
        ids = base["classes"]
        edges = base["neighbors"].ravel()
        competing = np.isin(edges, ids)
        errors = base["errors"]
        for run in ("d3", "d4", "d6", "d7"):
            with np.load(folder / run / "diagnostics.npz") as data:
                for key in ("classes", "labels", "steps", "raw"):
                    np.testing.assert_array_equal(data[key], base[key])
                if run in ("d3", "d4"):
                    np.testing.assert_array_equal(data["errors"][:, :, ~competing], errors[:, :, ~competing])
                if run == "d3":
                    np.testing.assert_array_equal(data["gate"].ravel(), (~competing).astype(float))
                if run == "d4" and np.isin(data["neighbors"], ids).any():
                    raise ValueError("D4 selected a validation neighbor")
                if run == "d6":
                    np.testing.assert_array_equal(data["raw"], data["attuned"])
    print(f"{folder.name} D3 removed edges: {list(zip(ids[competing].tolist(), edges[competing].tolist()))}")


def report(out, rows, pairs, per_class):
    write_rows(out / "summary.csv", list(rows.values()))
    diffs, changes = paired(rows, pairs)
    write_rows(out / "paired.csv", diffs)
    write_rows(out / "pair_changes.csv", changes)
    write_rows(out / "class_changes.csv", per_class)
    print("\nLast six evaluations | accuracy (%) and paired changes (pp)")
    print("split run  n     acc   vs D0    sd   final delta")
    groups = sorted({(s, r) for s, _, r in rows})
    table = []
    for s, r in groups:
        def scores(key):
            return [row[key] for (split, seed, run), row in rows.items() if split == s and run == r]

        def delta(key):
            return [row[key] - rows[s, seed, "d0"][key]
                    for (split, seed, run), row in rows.items() if split == s and run == r]

        values = delta("mean_last6")
        sd = f"{statistics.stdev(values):.3f}" if len(values) > 1 else "-"
        acc = statistics.mean(scores("mean_last6"))
        change = statistics.mean(values)
        final = statistics.mean(delta("final_1200"))
        print(f"{s:5} {r:3} {len(values):2} {acc:7.3f} {change:+7.3f} {sd:>6} {final:+9.3f}")
        table.append(dict(split=s, run=r, n=len(values), accuracy=round(acc, 4),
                          delta_pp=round(change, 4), sd_pp=sd, final_delta_pp=round(final, 4)))
    write_rows(out / "comparison.csv", table)
    print("\nDrink (0) / eat (1) | recall and directed confusion (%)")
    print("split run   cos  recall0 recall1    0->1    1->0")
    for s, r in groups:
        selected = [p for (split, _, run), group in pairs.items() if split == s and run == r
                    for p in group if {p["true_id"], p["candidate_id"]} == {0, 1}]
        if not selected:
            continue
        recalls = [statistics.mean(x["last6_pct"] for x in per_class
                                  if (x["split"], x["run"], x["class_id"]) == (s, r, i)) for i in (0, 1)]
        rates = [statistics.mean(p["confusion_pct"] for p in selected if p["true_id"] == i) for i in (0, 1)]
        print(f"{s:5} {r:3} {selected[0]['attuned_cos']:.3f} {recalls[0]:7.2f} {recalls[1]:7.2f}"
              f" {rates[0]:7.2f} {rates[1]:7.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", type=int, default=[43, 42, 44])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1])
    parser.add_argument("--out", default="output/graph48")
    parser.add_argument("--plots", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    out = ROOT / args.out
    names = {}
    for i, text in enumerate((ROOT/"semantics/ntu60_llm.txt").read_text(encoding="utf-8").splitlines()):
        match = re.search(r'"([^"]+)"', text)
        names[i] = match.group(1) if match else text[:32]
    rows, pairs, per_class = {}, {}, []
    for split in args.splits:
        for seed in args.seeds:
            baseline = {}
            for group, modes in GROUPS.items():
                folder = out / f"split{split}_seed{seed}_{group}"
                train(folder, group, split, seed, args.dry_run)
                if args.dry_run:
                    continue
                if group == "shared":
                    check_shared(folder)
                for run in modes:
                    key = split, seed, run
                    row, pairs[key] = analyze(folder/run, names, args.plots)
                    if (row["split"], row["seed"], row["mode"]) != key:
                        raise ValueError(f"Wrong cached experiment in {folder/run}")
                    rows[key] = dict(run=run, **row)
                    with (folder/run/"class_accuracy.csv").open(encoding="utf-8") as f:
                        for item in csv.DictReader(f):
                            c, acc = int(item["class_id"]), float(item["last6_pct"])
                            if run == "d0":
                                baseline[c] = acc
                            per_class.append(dict(split=split, seed=seed, run=run, class_id=c,
                                                  action=item["action"], last6_pct=acc,
                                                  delta_pp=acc-baseline[c]))
    if not args.dry_run:
        report(out, rows, pairs, per_class)


if __name__ == "__main__":
    main()
