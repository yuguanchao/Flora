"""D0/D1/D2: paired NTU60 40/8 proxy runs with the original Flow classifier."""
import argparse
from pathlib import Path
import re
import statistics
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

from utils.diagnosis import analyze, write_rows

ROOT = Path(__file__).resolve().parent
MODES = {"d0": "fuse", "d1": "off", "d2": "repel"}


def paired(rows, pairs):
    summary, changes = [], []
    for (split, seed, name), result in rows.items():
        base = (split, seed, "d0")
        if name == "d0" or base not in rows:
            continue
        diff = dict(split=split, seed=seed, comparison=f"{name}-d0")
        for key in ("mean_last6", "final_1200", "macro_last6"):
            diff[key + "_pp"] = round(result[key] - rows[base][key], 4)
        summary.append(diff)
        ref = {(p["true_id"], p["candidate_id"]): p for p in pairs[base]}
        for p in pairs[split, seed, name]:
            a, b = p["true_id"], p["candidate_id"]
            old = ref[a, b]
            changes.append(dict(split=split, seed=seed, comparison=f"{name}-d0",
                                true_id=a, candidate_id=b, true_action=p["true_action"],
                                candidate=p["candidate"], d0_confusion_pct=old["confusion_pct"],
                                confusion_pct=p["confusion_pct"],
                                change_pp=p["confusion_pct"]-old["confusion_pct"],
                                change_cos=p["attuned_cos"]-old["attuned_cos"]))
    changes.sort(key=lambda p: -abs(p["change_pp"]))
    return summary, changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1])
    parser.add_argument("--runs", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--out", default="output/diagnostics48")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    plots = not args.no_plots
    if plots and not args.dry_run:
        try:
            import matplotlib
        except ImportError:
            plots = False
            print("No matplotlib: saving CSV and NPZ. Install matplotlib and rerun to render cached results.")
    names = {}
    for idx, line in enumerate((ROOT/"semantics/ntu60_llm.txt").read_text(encoding="utf-8").splitlines()):
        match = re.search(r'"([^"]+)"', line)
        names[idx] = match.group(1) if match else line[:32]
    out = ROOT / args.out
    rows, pairs, folders = {}, {}, []
    for split in args.splits:
        for seed in args.seeds:
            for run in args.runs:
                dest = out / f"split{split}_{run}_seed{seed}"
                cmd = [sys.executable, "main.py", "--config", "configs/synse/ntu60_xsub_unseen12.yaml",
                       "--seed", str(seed), "--val-classes", "8", "--split-seed", str(split),
                       "--neighbor-mode", MODES[run], "--diagnose", "--out-dir", str(dest)]
                if args.dry_run:
                    print(" ".join(cmd))
                    continue
                if not (dest / "diagnostics.npz").exists():
                    dest.mkdir(parents=True, exist_ok=True)
                    log = dest / "run.log"
                    if log.exists():
                        # Preserve interrupted attempts without appending their metrics.
                        i = 1
                        while (dest / f"interrupted_{i}.log").exists():
                            i += 1
                        log.rename(dest / f"interrupted_{i}.log")
                    print(" ".join(cmd), flush=True)
                    subprocess.run(cmd, check=True, cwd=ROOT)
                key = split, seed, run
                row, pairs[key] = analyze(dest, names, plots)
                if (row["split"], row["seed"], row["mode"]) != (split, seed, MODES[run]):
                    raise ValueError(f"Unexpected cached experiment in {dest}")
                rows[key] = dict(run=run, **row)
                folders.append(dest)
                print(f"{dest.name} final={row['final_1200']:.2f}% mean_last6={row['mean_last6']:.3f}% "
                      f"worst={row['worst_pair']} ({row['worst_pct']:.2f}%)", flush=True)
    if args.dry_run:
        return

    # Include only runs in this invocation. Per-run files are retained.
    write_rows(out / "summary.csv", list(rows.values()))
    diffs, changes = paired(rows, pairs)
    reports = ["summary.csv"]
    if diffs:
        reports.extend(["paired.csv", "pair_changes.csv"])
        write_rows(out / "paired.csv", diffs)
        write_rows(out / "pair_changes.csv", changes)
        for split, comparison in sorted({(r["split"], r["comparison"]) for r in diffs}):
            values = [r["mean_last6_pp"] for r in diffs
                      if r["split"] == split and r["comparison"] == comparison]
            sd = f"{statistics.stdev(values):.3f}" if len(values) > 1 else "n/a"
            print(f"split={split} {comparison} last6={statistics.mean(values):+.3f} pp sd={sd} n={len(values)}")
    with ZipFile(out / "reports.zip", "w", ZIP_DEFLATED) as archive:
        for file in reports:
            archive.write(out / file, file)
        for folder in folders:
            for path in folder.iterdir():
                if path.suffix == ".csv" or (plots and path.suffix == ".png"):
                    archive.write(path, path.relative_to(out))
    print(out / "reports.zip")


if __name__ == "__main__":
    main()
