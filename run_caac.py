"""Compare SRFC, CAAC and a strength-matched control on final proxy snapshots."""
import argparse
from pathlib import Path

import numpy as np

from run_bias import ROOT, reference_indices, seen_reference
from run_graph import train
from utils.diagnosis import write_rows
from utils.flow_calibration import fit_offsets

STRENGTH = 0.25


def load_reference(path, data, features, per_class):
    with np.load(path, allow_pickle=False) as ref:
        ids, seen, idx = ref["classes"], ref["seen"], ref["indices"]
        split = int(data["split"])
        if (ref["split"] != split or ref["seed"] != data["seed"]
                or ref["step"] != data["steps"][-1] or not np.array_equal(ids, data["classes"])
                or len(np.unique(seen)) != 40 or len(seen) != 40 or np.intersect1d(seen, ids).size
                or ref["fused"].shape != (len(seen)*per_class, len(ids))):
            raise ValueError(f"Wrong reference bank, snapshot or per-class count in {path}")
        # Existing B3 banks saved the shuffled training indices, not their labels.
        feature_path = ROOT / (features or str(ref["features"]))
        with np.load(feature_path, allow_pickle=False) as npz:
            labels = npz["train_label"].reshape(-1)
        expected = reference_indices(labels, seen, per_class, split)
        if not np.array_equal(expected, idx):
            raise ValueError(f"Reference ordering does not match {feature_path}")
        return ref["fused"], labels[idx]


def measure(errors, labels, ids, ref, source_labels, split, seed):
    offsets, bias, agreement, ratio = fit_offsets(ref, source_labels, STRENGTH)
    rows, details = [], []
    if (errors.shape != (len(labels), len(ids)) or not np.isfinite(errors).all()
            or labels.ndim != 1 or not np.array_equal(np.unique(labels), ids)):
        raise ValueError("Incompatible validation scores, classes or labels")
    scores = np.asarray(errors, dtype=np.float64)
    for name, offset in offsets.items():
        pred = ids[(scores - offset).argmin(1)]
        recalls = []
        for j, c in enumerate(ids):
            mask = labels == c
            recall = 100 * (pred[mask] == c).mean()
            recalls.append(recall)
            details.append(dict(split=split, seed=seed, run=name, class_id=c, recall=recall,
                                predicted_pct=100*(pred == c).mean(), true_pct=100*mask.mean(),
                                bias=bias[j], agreement=agreement[j], offset=offset[j]))
        rows.append(dict(split=split, seed=seed, run=name, acc=100*(pred == labels).mean(),
                         macro=np.mean(recalls), zero_cls=recalls.count(0),
                         strength=STRENGTH, matched_strength=STRENGTH*ratio,
                         mean_agreement=agreement.mean()))
    by_name = {row["run"]: row["acc"] for row in rows}
    for row in rows:
        for control in ("Flora", "SRFC", "Matched"):
            row["vs_" + control] = row["acc"] - by_name[control]
    return rows, details


def experiment(opts, out, split, seed):
    folder = ROOT / opts.graph / f"split{split}_seed{seed}_shared"
    cache = folder / "d0/diagnostics.npz"
    if opts.holdout and (not cache.exists() or not (folder / "final.pt").exists()):
        train(folder, "shared", split, seed, False)
    if not cache.exists():
        raise FileNotFoundError(f"Missing D0 cache {cache}. Run run_graph.py for this split and seed.")
    with np.load(cache, allow_pickle=False) as f:
        data = dict(f)
    if ((int(data["split"]), int(data["seed"]), str(data["mode"])) != (split, seed, "d0")
            or len(data["classes"]) != 8 or data["errors"].shape[0] != 6
            or len(data["steps"]) != 6 or not np.all(np.diff(data["steps"]) > 0)):
        raise ValueError(f"Invalid D0 cache {cache}")

    filename = f"split{split}_seed{seed}_reference.npz"
    # Reuse existing banks first. If needed, restore only the final D0 model.
    snapshot = folder / "final.pt"
    min_time = snapshot.stat().st_mtime_ns if snapshot.exists() else 0
    for bank in (ROOT / opts.refs / filename, out / filename):
        if bank.is_file() and bank.stat().st_mtime_ns >= min_time:
            break
    else:
        seen_reference(folder, data, opts, out)
        bank = out / filename
    ref, source = load_reference(bank, data, opts.features, opts.per_class)
    return measure(data["errors"][-1], data["labels"], data["classes"], ref, source, split, seed)


def report(rows, details, out):
    write_rows(out / "summary.csv", rows)
    write_rows(out / "classes.csv", details)
    summary = []
    print("\nFinal step | paired accuracy changes (pp) | CAAC includes SRFC")
    print("split run     n    acc vsFlora     sd vsSRFC vsMatch   macro zeroCls")
    for split in sorted({r["split"] for r in rows}) + ["all"]:
        for name in ("Flora", "SRFC", "CAAC", "Matched"):
            group = [r for r in rows if r["run"] == name and split in ("all", r["split"])]
            avg = {k: np.mean([r[k] for r in group]) for k in
                   ("acc", "vs_Flora", "vs_SRFC", "vs_Matched", "macro", "zero_cls",
                    "matched_strength", "mean_agreement")}
            sd = "-" if split == "all" or len(group) < 2 else f"{np.std([r['vs_Flora'] for r in group], ddof=1):.3f}"
            summary.append(dict(split=split, run=name, n=len(group), sd_pp=sd, **avg))
            print(f"{split!s:>5} {name:7} {len(group)} {avg['acc']:6.2f} {avg['vs_Flora']:+7.3f}"
                  f" {sd:>6} {avg['vs_SRFC']:+6.2f} {avg['vs_Matched']:+7.2f}"
                  f" {avg['macro']:7.2f} {avg['zero_cls']:7.2f}")
    write_rows(out / "comparison.csv", summary)
    print("\nCAAC paired changes by seed (pp)")
    print("split seed vsFlora vsSRFC vsMatch mean_r matched_lambda")
    for r in rows:
        if r["run"] == "CAAC":
            print(f"{r['split']:5} {r['seed']:4} {r['vs_Flora']:+7.2f} {r['vs_SRFC']:+6.2f}"
                  f" {r['vs_Matched']:+7.2f} {r['mean_agreement']:6.3f} {r['matched_strength']:14.3f}")
    print(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", action="store_true",
                        help="Use splits 45-47 and train one shared D0 per missing split/seed")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--graph", type=Path, default=Path("output/graph48"))
    parser.add_argument("--refs", type=Path, default=Path("output/bias48"))
    parser.add_argument("--features", type=Path, help="Relocated training feature NPZ for scoring")
    parser.add_argument("--per-class", type=int, default=32)
    parser.add_argument("--device", help="Reference inference only, defaults to CUDA if available")
    parser.add_argument("--out", type=Path)
    opts = parser.parse_args()
    if opts.per_class < 1 or len(set(opts.seeds)) != len(opts.seeds):
        parser.error("Use positive --per-class and distinct seeds")
    splits = (45, 46, 47) if opts.holdout else (42, 43, 44)
    phase = "holdout" if opts.holdout else "development"
    out = ROOT / (opts.out or Path("output/caac48") / phase)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{phase} | fixed lambda={STRENGTH} | {opts.per_class} per seen class")
    rows, details = [], []
    for split in splits:
        for seed in opts.seeds:
            print(f"split={split} seed={seed}", flush=True)
            result, classes = experiment(opts, out, split, seed)
            rows.extend(result)
            details.extend(classes)
    report(rows, details, out)


if __name__ == "__main__":
    main()
