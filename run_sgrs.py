"""S0-S6 reference selection on cached final-step SynSE proxy scores."""
import argparse
from pathlib import Path

import numpy as np

from run_caac import ROOT, STRENGTH, load_reference
from utils.diagnosis import cosine, write_rows
from utils.flow_calibration import fit_offsets


def selection_weights(sim, k, temperature, draws, split):
    """Matrices indexed by draw, seen action, candidate action."""
    sim = np.asarray(sim, dtype=np.float64)
    if (sim.ndim != 2 or not np.isfinite(sim).all() or not 1 <= k < len(sim)
            or not 0 < temperature < np.inf or draws < 1):
        raise ValueError("Check similarity matrix, K, temperature and draw count")

    def soft(x):
        w = np.exp((x - x.max(axis=0)) / temperature)
        return (w / w.sum(axis=0))[None]

    def select(order):
        w = np.zeros(order.shape, dtype=np.float64)
        np.put_along_axis(w, order[:, :k], 1.0/k, axis=1)
        return w

    # Deterministic ties in ascending seen-ID order. Share random subsets
    # between training seeds, with independent draws per candidate.
    rng = np.random.default_rng(split)
    random = rng.random((draws, *sim.shape))
    return {"S2": soft(sim), "S3": soft(-sim),
            "S4": select(np.argsort(-sim, axis=0, kind="stable")[None]),
            "S5": select(np.argsort(sim, axis=0, kind="stable")[None]),
            "S6": select(np.argsort(random, axis=1))}


def fit_selection(ref, source, ids, text, split, k=5, temperature=0.1, draws=100):
    """Fit offsets using training actions and raw text only."""
    source, ids = np.asarray(source), np.asarray(ids)
    ref = np.asarray(ref, dtype=np.float64)
    seen = np.unique(source)
    if (ids.ndim != 1 or not np.array_equal(np.unique(ids), ids)
            or ref.shape != (len(source), len(ids)) or np.intersect1d(ids, seen).size):
        raise ValueError("Invalid or overlapping reference and candidate actions")
    base = fit_offsets(ref, source, STRENGTH)[0]
    offsets = {"S0": base["Flora"][None], "S1": base["SRFC"][None]}
    active = np.concatenate((seen, ids))
    sim = cosine(text[active])[:len(seen), len(seen):]
    means = np.stack([ref[source == c].mean(axis=0) for c in seen])
    weights = selection_weights(sim, k, temperature, draws, split)
    for name, weight in weights.items():
        # Each candidate uses a different reference distribution. Center only
        # after aggregation, preserving the weighted mean of the raw errors.
        bias = (weight * means).sum(axis=1)
        offsets[name] = STRENGTH * (bias - bias.mean(axis=1, keepdims=True))
    return offsets, weights, sim, means


def score(errors, labels, ids, offsets, split, seed):
    """Average metrics over random draws, never logits or offsets."""
    errors = np.asarray(errors, dtype=np.float64)
    if (errors.shape != (len(labels), len(ids)) or labels.ndim != 1
            or not np.array_equal(np.unique(labels), ids) or not np.isfinite(errors).all()):
        raise ValueError("Invalid proxy query scores or labels")
    rows, details = [], []
    for name, offset in offsets.items():
        pred = ids[(errors[None] - offset[:, None, :]).argmin(axis=-1)]
        acc = 100 * (pred == labels).mean(axis=1)
        recalls = []
        for j, c in enumerate(ids):
            recall = 100*(pred[:, labels == c] == c).mean(axis=1)
            recalls.append(recall)
            details.append(dict(split=split, seed=seed, run=name, class_id=c,
                                recall=recall.mean(), predicted_pct=100*(pred == c).mean(),
                                mean_offset=offset[:, j].mean()))
        rows.append(dict(split=split, seed=seed, run=name, acc=acc.mean(),
                         macro=np.mean(recalls), zero_cls=np.mean(np.sum(np.asarray(recalls) == 0, axis=0)),
                         draws=len(acc), draw_sd=acc.std(ddof=1) if len(acc) > 1 else 0.0))
    baseline = {row["run"]: row["acc"] for row in rows}
    for row in rows:
        for method in ("S0", "S1", "S6"):
            row["vs_" + method] = row["acc"] - baseline[method]
    return rows, details


def experiment(opts, split, seed):
    import torch
    from utils.utils import task_definition

    key = f"split{split}_seed{seed}"
    folder = ROOT / opts.graph / (key + "_shared")
    filename = key + "_reference.npz"
    banks = [ROOT / p / filename for p in opts.refs]
    bank = next((p for p in banks if p.is_file()), None)
    if bank is None:
        raise FileNotFoundError(f"{filename} missing in {opts.refs}. Use --refs to specify the bank directory.")
    with np.load(folder / "d0/diagnostics.npz", allow_pickle=False) as f:
        data = dict(f)
    ids = data["classes"]
    ref, source = load_reference(bank, data, opts.features, opts.per_class)
    snap = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
    args = snap["args"]
    eligible = task_definition("ntu60_xsub_seen48_unseen12")[2]
    expected = np.sort(np.random.default_rng(split).choice(eligible, 8, replace=False))
    if ((int(data["split"]), int(data["seed"]), str(data["mode"])) != (split, seed, "d0")
            or args["task_name"] != "ntu60_xsub_seen48_unseen12" or args["graph_eval"] != "shared"
            or (args["split_seed"], args["seed"], snap["step"]) != (split, seed, data["steps"][-1])
            or not np.array_equal(expected, ids) or not np.array_equal(snap["classes"], ids)
            or set(snap["seen"]) != set(eligible) - set(ids) or set(source) != set(snap["seen"])):
        raise ValueError(f"Snapshot, bank or split mismatch for {key}")
    text = snap["raw_text"].float().mean(dim=1).numpy()
    np.testing.assert_allclose(text[ids], data["raw"], atol=1e-5, rtol=1e-5)
    del snap

    offsets, weights, sim, means = fit_selection(
        ref, source, ids, text, split, opts.k, opts.temperature, opts.draws)
    rows, details = score(data["errors"][-1], data["labels"], ids, offsets, split, seed)
    weights = {name: w.mean(0) for name, w in weights.items()}
    pairs = [dict(split=split, seed=seed, seen_id=s, candidate_id=c, cosine=sim[i, j],
                  reference_mse=means[i, j], **{name: w[i, j] for name, w in weights.items()})
             for i, s in enumerate(np.unique(source)) for j, c in enumerate(ids)]
    for row in rows:
        row.update(step=int(data["steps"][-1]), k=opts.k, temperature=opts.temperature,
                   per_class=opts.per_class, strength=STRENGTH)
    return rows, details, pairs


def report(out, splits, rows, details, pairs):
    out.mkdir(parents=True, exist_ok=True)
    write_rows(out / "summary.csv", rows)
    write_rows(out / "classes.csv", details)
    write_rows(out / "weights.csv", pairs)
    summary = []
    print("\nFinal step | accuracy (%) and paired deltas (pp)")
    print("run       acc    vsS0    vsS1    vsS6  macro wins/S1    " +
          " ".join(f"vs1_{s:02d}" for s in splits))
    for name in sorted({r["run"] for r in rows}):
        selected = [r for r in rows if r["run"] == name]
        by_split = []
        for s in (*splits, "all"):
            group = [r for r in selected if s == "all" or r["split"] == s]
            avg = {key: np.mean([r[key] for r in group])
                   for key in ("acc", "vs_S0", "vs_S1", "vs_S6", "macro", "zero_cls")}
            delta = [r["vs_S1"] for r in group]
            wins = sum(d > 1e-10 for d in delta)
            sd = np.std(delta, ddof=1) if s != "all" and len(group) > 1 else ""
            summary.append(dict(split=s, run=name, n=len(group), wins_vs_S1=wins, sd_vs_S1=sd, **avg))
            if s != "all":
                by_split.append(avg["vs_S1"])
        total = summary[-1]
        print(f"{name:4} {total['acc']:8.3f} {total['vs_S0']:+7.3f} {total['vs_S1']:+7.3f}"
              f" {total['vs_S6']:+7.3f} {total['macro']:6.2f} {total['wins_vs_S1']:4}/{len(selected)}  ",
              *(f"{d:+7.3f}" for d in by_split))
    write_rows(out / "comparison.csv", summary)
    print(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", action="store_true", help="Use existing split 45-47 banks")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--graph", type=Path, default=Path("output/graph48"))
    parser.add_argument("--refs", type=Path, nargs="+", help="Existing bank directories in priority order")
    parser.add_argument("--features", type=Path, help="Relocated training feature NPZ")
    parser.add_argument("--per-class", type=int, default=32)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--draws", type=int, default=100)
    parser.add_argument("--out", type=Path)
    opts = parser.parse_args()
    if (len(set(opts.seeds)) != len(opts.seeds) or opts.per_class < 1 or not 1 <= opts.k < 40
            or not 0 < opts.temperature < np.inf or opts.draws < 1):
        parser.error("Expected unique seeds, positive counts, 1 <= k < 40 and positive finite temperature")
    phase = "holdout" if opts.holdout else "development"
    splits = (45, 46, 47) if opts.holdout else (42, 43, 44)
    opts.refs = opts.refs or [Path("output/bias48"), Path("output/caac48") / phase]
    out = ROOT / (opts.out or Path("output/sgrs48") / phase)
    print(f"{phase} | lambda={STRENGTH} K={opts.k} tau={opts.temperature} random draws={opts.draws}")
    print("S0 Flora | S1 SRFC | S2/S3 soft near/far | S4/S5 top-K near/far | S6 random K", flush=True)
    rows, details, pairs = [], [], []
    for split in splits:
        for seed in opts.seeds:
            results, classes, weights = experiment(opts, split, seed)
            rows.extend(results)
            details.extend(classes)
            pairs.extend(weights)
    report(out, splits, rows, details, pairs)


if __name__ == "__main__":
    main()
