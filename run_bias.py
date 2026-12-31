"""Paired B0-B4 calibration on saved Flora proxy graphs. Never invokes training."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from utils.diagnosis import write_rows

ROOT = Path(__file__).resolve().parent
SOURCE = {"B0": "none", "B1": "proxy", "B2": "proxy", "B3": "seen", "B4": "seen"}


def score_variants(errors, reference=None):
    """No labels. Rows are examples, columns are candidates. Smaller wins."""
    e = np.asarray(errors, dtype=np.float64)
    if e.ndim != 2 or not np.isfinite(e).all():
        raise ValueError("Expected a finite example x candidate matrix")
    centered = e - e.mean(0)
    scores = {"B0": e, "B1": centered, "B2": centered / e.std(0).clip(min=1e-12)}
    if reference is not None:
        fused, raw = (np.asarray(x, dtype=np.float64) for x in reference)
        if (fused.ndim != 2 or fused.shape != raw.shape or not len(fused)
                or fused.shape[1] != e.shape[1] or not np.isfinite(fused).all()
                or not np.isfinite(raw).all()):
            raise ValueError("Invalid pair of seen reference matrices")
        scores["B3"] = e - fused.mean(0)
        scores["B4"] = e - (fused - raw).mean(0)
    return scores


def reference_indices(labels, seen, per_class, split):
    """Sample the same balanced training subset across model seeds."""
    rng = np.random.default_rng(split)
    rows = []
    for c in seen:
        pool = np.flatnonzero(labels == c)
        if pool.size < per_class:
            raise ValueError(f"Class {c} only has {pool.size} training examples")
        rows.append(rng.choice(pool, per_class, replace=False))
    return rng.permutation(np.concatenate(rows))


def restore_proxy(folder, data, opts):
    """Restore the shared D0 encoders, velocity model and unmodified top-1 graph."""
    import torch
    from models.fm import MappingNet
    from utils.neighbor_graph import Graph
    from utils.utils import task_definition

    saved = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
    args = SimpleNamespace(**saved["args"])
    ids = data["classes"].tolist()
    seen = saved["seen"]
    split, seed = int(data["split"]), int(data["seed"])
    eligible = task_definition(args.task_name)[2]
    expected = sorted(np.random.default_rng(split).choice(eligible, 8, replace=False).tolist())
    if (str(data["mode"]) != "d0" or args.task_name != "ntu60_xsub_seen48_unseen12" or args.graph_eval != "shared"
            or args.low_shot or not args.use_features or args.topk != 1
            or (args.split_seed, args.seed, saved["step"]) != (split, seed, data["steps"][-1])
            or ids != saved["classes"] or ids != expected
            or sorted(seen) != sorted(set(eligible) - set(ids))):
        raise ValueError(f"Snapshot / proxy split mismatch at {folder}")

    device = opts.device or ("cuda" if torch.cuda.is_available() else "cpu")
    raw = saved["raw_text"].to(device)
    model = MappingNet(args, raw_text=raw)
    for name in ("motion_encoder", "semantic_encoder", "velocity_predictor"):
        getattr(model, name).load_state_dict(saved["weights"][name])
    model.to(device).eval()

    # Reconstruct the exact D0 candidate tokens from the stored top-1 graph.
    edges = torch.as_tensor(data["neighbors"], device=device)
    sim = torch.as_tensor(data["similarity"], device=device)
    gate = torch.as_tensor(data["gate"], device=device)
    if edges.shape != (len(ids), 1) or not torch.all(gate == 1):
        raise ValueError(f"Expected unmodified D0 top-1 graph at {folder}")
    if not np.isin(data["neighbors"], eligible).all():
        raise ValueError(f"Excluded class in proxy graph at {folder}")
    fused = raw.clone()
    fused[ids] = raw[ids] + args.mixed_weights * (sim[:, :, None] * raw[edges[:, 0]])
    for text, key in ((raw, "raw"), (fused, "attuned")):
        np.testing.assert_allclose(text[ids].mean(1).cpu().numpy(), data[key], atol=1e-5, rtol=1e-5)
    alternative = Graph(raw, edges, sim, torch.zeros_like(gate), list(range(len(ids))))
    return model, fused, seen, alternative


def seen_reference(folder, data, opts, out):
    import torch

    model, fused, seen, alternative = restore_proxy(folder, data, opts)
    args, device = model.args, fused.device
    ids = data["classes"].tolist()
    split, seed = int(data["split"]), int(data["seed"])
    path = ROOT / (opts.features or args.data_path)
    with np.load(path, allow_pickle=False) as features:
        labels = features["train_label"].reshape(-1)
        idx = reference_indices(labels, seen, opts.per_class, split)
        x = features["train_data"][idx]
    if x.shape != (len(idx), args.ske_dim) or not np.isfinite(x).all():
        raise ValueError(f"Invalid reference features in {path}")

    # predict_zsl shares both the skeleton latent and the text noise within a pair.
    torch.manual_seed(seed)
    batches = []
    with torch.no_grad():
        for batch in torch.as_tensor(x, dtype=torch.float32).split(args.test_batch_size):
            result = model.predict_zsl(batch.to(device), ids, fused, None, {"raw": alternative})
            batches.append([result[key].cpu().numpy() for key in ("candidate_mse", "raw")])
    ref = np.concatenate(batches, axis=1)
    target = out / f"split{split}_seed{seed}_reference.npz"
    tmp = target.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,
                        indices=idx, classes=ids, seen=seen, fused=ref[0], raw=ref[1],
                        step=int(data["steps"][-1]), seed=seed, split=split, features=str(path))
    tmp.replace(target)
    return ref


def evaluate(scores, ids, labels, split, seed, window, details):
    rows = []
    for run, values in scores.items():
        pred = ids[values.argmin(-1)]
        acc = 100 * (pred == labels).mean()
        if run == "B0":
            baseline = acc
        recalls = []
        for c in ids:
            mask = labels == c
            recall = 100 * (pred[:, mask] == c).mean()
            recalls.append(recall)
            details.append(dict(split=split, seed=seed, window=window, run=run, class_id=c,
                                recall=recall, predicted_pct=100*(pred == c).mean(),
                                true_pct=100*mask.mean()))
        rows.append(dict(split=split, seed=seed, window=window, run=run, source=SOURCE[run],
                         acc=acc, delta_pp=acc-baseline, macro=np.mean(recalls),
                         zero_recall=recalls.count(0)))
    return rows


def experiment(opts, out, split, seed, details):
    folder = ROOT / opts.graph / f"split{split}_seed{seed}_shared"
    with np.load(folder / "d0/diagnostics.npz", allow_pickle=False) as f:
        data = dict(f)
    ids, labels, errors = data["classes"], data["labels"], data["errors"]
    if ((int(data["split"]), int(data["seed"]), str(data["mode"])) != (split, seed, "d0")
            or errors.shape != (6, len(labels), len(ids)) or labels.ndim != 1
            or not np.array_equal(np.unique(labels), ids)
            or not np.all(np.diff(data["steps"]) > 0)):
        raise ValueError(f"Unexpected D0 cache at {folder}")
    # The five earlier checkpoints have errors only, so never backfill their references.
    ref = None if opts.cache_only else seen_reference(folder, data, opts, out)
    steps = [score_variants(e, ref if i == len(errors)-1 else None) for i, e in enumerate(errors)]
    six = {run: np.stack([s[run] for s in steps]) for run in steps[0]}
    final = {run: values[None] for run, values in steps[-1].items()}
    return (evaluate(six, ids, labels, split, seed, "last6", details)
            + evaluate(final, ids, labels, split, seed, "final", details))


def report(rows, details, out):
    write_rows(out / "summary.csv", rows)
    write_rows(out / "classes.csv", details)
    comparison = []
    for window in ("last6", "final"):
        selected = [r for r in rows if r["window"] == window]
        print(f"\n{window} | proxy = transductive, seen = training references")
        print("split run source n    acc    vsB0     sd  macro zeroCls")
        for split, run in sorted({(r["split"], r["run"]) for r in selected}):
            group = [r for r in selected if (r["split"], r["run"]) == (split, run)]
            n = len(group)
            avg = {k: np.mean([r[k] for r in group]) for k in ("acc", "delta_pp", "macro", "zero_recall")}
            sd = f"{np.std([r['delta_pp'] for r in group], ddof=1):.3f}" if n > 1 else "-"
            comparison.append(dict(window=window, split=split, run=run, source=SOURCE[run],
                                   n=n, sd_pp=sd, **avg))
            print(f"{split:5} {run:3} {SOURCE[run]:6} {n} {avg['acc']:6.2f} {avg['delta_pp']:+7.3f}"
                  f" {sd:>6} {avg['macro']:6.2f} {avg['zero_recall']:7.2f}")
    write_rows(out / "comparison.csv", comparison)
    print("\nFinal recall (%) for drink / eat when both are candidates")
    for row in comparison:
        if row["window"] != "final":
            continue
        group = [r for r in details if r["window"] == "final" and r["split"] == row["split"]
                 and r["run"] == row["run"]]
        if {0, 1} <= {r["class_id"] for r in group}:
            rates = [np.mean([r["recall"] for r in group if r["class_id"] == c]) for c in (0, 1)]
            print(f"{row['split']:5} {row['run']:3} {rates[0]:6.2f} {rates[1]:6.2f}")
    print(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=Path("output/graph48"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--splits", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--features", type=Path, help="Override the snapshot's training feature path")
    parser.add_argument("--per-class", type=int, default=32)
    parser.add_argument("--device", help="Default: CUDA if available, CPU otherwise")
    parser.add_argument("--cache-only", action="store_true", help="B0-B2 only, requires just NumPy")
    opts = parser.parse_args()
    if opts.per_class < 1 or any(len(set(v)) != len(v) for v in (opts.splits, opts.seeds)):
        parser.error("Use positive --per-class and unique splits and seeds")
    out = ROOT / (opts.out or ("output/bias48_cache" if opts.cache_only else "output/bias48"))
    out.mkdir(parents=True, exist_ok=True)
    rows, details = [], []
    for split in opts.splits:
        for seed in opts.seeds:
            print(f"Scoring split={split} seed={seed}", flush=True)
            rows.extend(experiment(opts, out, split, seed, details))
    report(rows, details, out)


if __name__ == "__main__":
    main()
