"""Paired timestep diagnostics from existing Flora 40/8 proxy snapshots. No training."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from run_bias import ROOT, reference_indices, restore_proxy
from utils.diagnosis import write_rows
from utils.flow_calibration import fit_offsets

TIMES = (0.1, 0.3, 0.5, 0.7, 0.9)
MID = TIMES.index(0.5)
STRENGTH = 0.25


def score_batches(model, fused, ids, features, rng_seed):
    """Time full forward passes on resident features, including both encoders."""
    import torch

    device = fused.device
    batches = torch.as_tensor(features, dtype=torch.float32, device=device).split(model.args.test_batch_size)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def run(times, reps):
        torch.manual_seed(rng_seed)
        sync()
        start = perf_counter()
        result = []
        for _ in range(reps):
            pieces = []
            for x in batches:
                out = model.predict_zsl(x, ids, fused, None, path_times=times)
                pieces.append(out["path_mse"] if times else out["candidate_mse"])
            result.append(torch.cat(pieces, dim=1 if times else 0))
            sync()
            if len(result) == 1:
                first = perf_counter() - start
        return result, first, perf_counter() - start

    # Warm up before resetting the stream. Neither evaluation consumes the other's draws.
    model.predict_zsl(batches[0], ids, fused, None, path_times=TIMES)
    (path,), _, t_path = run(TIMES, 1)
    draws, t0, t_mc = run((), len(TIMES))
    torch.testing.assert_close(path[MID], draws[0], rtol=1e-5, atol=1e-7)
    return path.cpu().numpy(), torch.stack(draws).cpu().numpy(), np.array([t0, t_path, t_mc])


def compute(folder, data, opts):
    model, fused, seen, _ = restore_proxy(folder, data, opts)
    args = model.args
    if args.step_ratio != TIMES[MID]:
        raise ValueError("Expected the original midpoint classifier")
    ids = data["classes"].tolist()
    split, seed = int(data["split"]), int(data["seed"])
    path = ROOT / (opts.features or args.data_path)
    with np.load(path, allow_pickle=False) as npz:
        x = npz["train_data"]
        y = npz["train_label"].reshape(-1)
    select = np.isin(y, ids)
    idx = reference_indices(y, seen, opts.per_class, split)
    if (select[idx].any() or x.shape != (len(y), args.ske_dim)
            or not np.array_equal(y[select], data["labels"]) or not np.isfinite(x).all()):
        raise ValueError(f"Proxy order or feature mismatch in {path}")
    centers = np.stack([x[y == c].mean(0) for c in ids])
    np.testing.assert_allclose(centers, data["centers"], rtol=1e-5, atol=1e-6)
    query, q_mc, q_time = score_batches(model, fused, ids, x[select], 100000 + seed)
    ref, r_mc, r_time = score_batches(model, fused, ids, x[idx], seed)
    return dict(query=query, ref=ref, query_mc=q_mc, ref_mc=r_mc, source=y[idx], indices=idx,
                query_seconds=q_time, ref_seconds=r_time, device=str(fused.device),
                features=str(path), batch_size=args.test_batch_size)


def get_scores(opts, out, split, seed):
    key = f"split{split}_seed{seed}"
    folder = ROOT / opts.graph / (key + "_shared")
    diag = folder / "d0/diagnostics.npz"
    snap = folder / "final.pt"
    cache = out / (key + ".npz")
    with np.load(diag, allow_pickle=False) as npz:
        data = dict(npz)
    if ((int(data["split"]), int(data["seed"]), str(data["mode"])) != (split, seed, "d0")
            or data["errors"].shape != (6, len(data["labels"]), 8)
            or len(data["classes"]) != 8 or not np.all(np.diff(data["steps"]) > 0)):
        raise ValueError(f"Bad D0 cache in {folder}")
    if not opts.refresh and cache.is_file() and cache.stat().st_mtime_ns >= max(
            diag.stat().st_mtime_ns, snap.stat().st_mtime_ns):
        with np.load(cache, allow_pickle=False) as npz:
            d = dict(npz)
        if (d["split"] != split or d["seed"] != seed or d["step"] != data["steps"][-1]
                or not np.array_equal(d["times"], TIMES) or d["per_class"] != opts.per_class
                or not np.array_equal(d["ids"], data["classes"])
                or not np.array_equal(d["labels"], data["labels"])
                or (opts.features and str(ROOT / opts.features) != str(d["features"]))
                or (opts.device and not str(d["device"]).startswith(opts.device))):
            raise ValueError(f"Incompatible {cache}. Use --refresh or a fresh --out.")
        print(key, "cached")
    else:
        print(key, "scoring", flush=True)
        d = compute(folder, data, opts)
        d.update(split=split, seed=seed, step=data["steps"][-1], ids=data["classes"],
                 labels=data["labels"], times=TIMES, per_class=opts.per_class)
        temp = cache.with_suffix(".tmp.npz")
        np.savez_compressed(temp, **d)
        temp.replace(cache)
    return d, data["errors"][-1]


def variants(query, ref, query_mc, ref_mc, source):
    """Every method takes argmin over its returned scores. No query labels used."""
    q, r, mq, mr = [np.asarray(x, dtype=np.float64) for x in (query, ref, query_mc, ref_mc)]
    if (q.ndim != 3 or q.shape[0] != len(TIMES) or q.shape != mq.shape
            or r.shape != (len(TIMES), len(source), q.shape[-1]) or r.shape != mr.shape
            or not all(np.isfinite(x).all() for x in (q, r, mq, mr))):
        raise ValueError("Invalid timestep score tensors")
    for a, b in ((q, mq), (r, mr)):
        np.testing.assert_allclose(a[MID], b[0], rtol=1e-5, atol=1e-7)

    def calibrated(scores, reference):
        offsets = fit_offsets(reference, source, STRENGTH)[0]
        return scores - offsets["SRFC"]

    mean = q.mean(0)
    winners = q.argmin(-1)
    votes = np.eye(q.shape[-1], dtype=int)[winners].sum(0)
    # T3 uses majority/plurality voting. Among tied leaders use lowest mean MSE.
    vote_scores = np.where(votes == votes.max(1, keepdims=True), mean, np.inf)
    methods = {"T0": q[MID], "T0+S": calibrated(q[MID], r[MID])}
    for i, t in enumerate(TIMES):
        if i != MID:
            methods[f"T1_{t}"] = q[i]
    methods.update(T2=mean, T3=vote_scores, T4=calibrated(mean, r.mean(0)),
                   MC5=mq.mean(0))
    methods["MC5+S"] = calibrated(mq.mean(0), mr.mean(0))
    return methods


def evaluate(d, old):
    ids, y, source = d["ids"], d["labels"], d["source"]
    seen, counts = np.unique(source, return_counts=True)
    if (not np.array_equal(np.unique(y), ids) or len(seen) != 40 or np.intersect1d(ids, seen).size
            or not np.all(counts == d["per_class"]) or d["query"].shape[1:] != (len(y), len(ids))):
        raise ValueError("Invalid query or training reference labels")
    methods = variants(d["query"], d["ref"], d["query_mc"], d["ref_mc"], source)
    prefix = dict(split=int(d["split"]), seed=int(d["seed"]), step=int(d["step"]))
    pred = {name: ids[x.argmin(1)] for name, x in methods.items()}
    acc = {name: 100*(p == y).mean() for name, p in pred.items()}
    rows = []
    for name, p in pred.items():
        recalls = [100*(p[y == c] == c).mean() for c in ids]
        rows.append(dict(**prefix, run=name, acc=acc[name], macro=np.mean(recalls),
                         vs_T0=acc[name]-acc["T0"], vs_SRFC=acc[name]-acc["T0+S"],
                         vs_T2=acc[name]-acc["T2"], vs_MC5=acc[name]-acc["MC5"],
                         vs_MC5_SRFC=acc[name]-acc["MC5+S"], zero_cls=recalls.count(0)))
    q = d["query"]
    winners = ids[q.argmin(-1)]
    consensus = (winners == winners[MID]).all(axis=0)
    per_time = []
    for t, errors, p in zip(TIMES, q, winners):
        right = errors[np.arange(len(y)), np.searchsorted(ids, y)]
        wrong = np.where(ids == y[:, None], np.inf, errors).min(1)
        per_time.append(dict(**prefix, time=t, acc=100*(p == y).mean(), mean_mse=errors.mean(),
                             true_mse=right.mean(), mean_margin=(wrong-right).mean(),
                             agree_mid_pct=100*(p == pred["T0"]).mean()))
    timing = dict(**prefix, device=str(d["device"]), batch_size=int(d["batch_size"]),
                  old_D0=100*(ids[old.argmin(1)] == y).mean(), fresh_T0=acc["T0"],
                  unanimous_pct=100*consensus.mean(), queries=len(y), refs=len(source))
    for group in ("query", "ref"):
        for method, seconds in zip(("T0", "path", "MC5"), d[group + "_seconds"]):
            timing[f"{group}_{method}_s"] = seconds
    return rows, per_time, timing


def report(out, rows, curves, timings, splits):
    for name, values in (("summary", rows), ("timesteps", curves), ("timing", timings)):
        write_rows(out / f"{name}.csv", values)
    table = []
    print("\nFinal step (%) | paired changes (pp) | +S = SRFC")
    print("method      acc  macro   vsT0   vsT0+S  sd(vsT0)   vsT0 per split", *splits)
    for run in dict.fromkeys(row["run"] for row in rows):
        by_split = []
        for split in (*splits, "all"):
            group = [r for r in rows if r["run"] == run and split in (r["split"], "all")]
            avg = {k: np.mean([r[k] for r in group]) for k in
                   ("acc", "macro", "vs_T0", "vs_SRFC", "vs_T2", "vs_MC5", "vs_MC5_SRFC")}
            sd = np.std([r["vs_T0"] for r in group], ddof=1) if len(group) > 1 else None
            table.append(dict(split=split, run=run, n=len(group), sd_vs_T0=sd, **avg))
            if split != "all":
                by_split.append(avg["vs_T0"])
        sd_text = "-" if sd is None else f"{sd:.3f}"
        print(f"{run:8} {avg['acc']:6.2f} {avg['macro']:6.2f} {avg['vs_T0']:+7.3f}"
              f" {avg['vs_SRFC']:+8.3f} {sd_text:>8}   ", *(f"{v:+7.3f}" for v in by_split))
    write_rows(out / "comparison.csv", table)
    print("\nPaired changes vs controls (pp) | by split", *splits)
    for run, col, base in (("T2", "vs_MC5", "MC5"), ("T4", "vs_MC5_SRFC", "MC5+S"),
                           ("T4", "vs_T2", "T2"), ("T4", "vs_SRFC", "T0+S")):
        delta = np.array([r[col] for r in rows if r["run"] == run])
        by_split = [np.mean([r[col] for r in rows if r["run"] == run and r["split"] == s])
                    for s in splits]
        print(f"{run} - {base:5} {delta.mean():+7.3f}    wins {sum(delta > 0)}/{len(delta)}   ",
              *(f"{v:+7.3f}" for v in by_split))

    def avg_time(k):
        return np.mean([t[k] for t in timings])
    print(f"Old D0 {avg_time('old_D0'):.3f}% | fresh T0 {avg_time('fresh_T0'):.3f}%"
          f" | unanimous {avg_time('unanimous_pct'):.2f}%")
    devices = sorted({t["device"] for t in timings})
    print("Mean forward time per run (s) | T0 / path / MC5 |", ", ".join(devices))
    for group in ("query", "ref"):
        seconds = [avg_time(f"{group}_{m}_s") for m in ("T0", "path", "MC5")]
        print(f"{group:5}", *(f"{s:7.3f}" for s in seconds), f"  path/T0 {seconds[1]/seconds[0]:.2f}x")
    print(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--holdout", action="store_true", help="Use proxy splits 45-47")
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--graph", type=Path, default=Path("output/graph48"))
    p.add_argument("--features", type=Path)
    p.add_argument("--per-class", type=int, default=32)
    p.add_argument("--device", help="Default: CUDA when available, otherwise CPU")
    p.add_argument("--out", type=Path)
    p.add_argument("--refresh", action="store_true", help="Recompute existing score caches")
    opts = p.parse_args()
    if len(set(opts.seeds)) != len(opts.seeds) or opts.per_class < 1:
        p.error("Use distinct seeds and a positive reference count")
    phase = "holdout" if opts.holdout else "development"
    splits = (45, 46, 47) if opts.holdout else (42, 43, 44)
    out = ROOT / (opts.out or Path("output/time48") / phase)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{phase} | t={TIMES} | lambda={STRENGTH} | refs/class={opts.per_class}")
    rows, curves, timings = [], [], []
    for split in splits:
        for seed in opts.seeds:
            data, old = get_scores(opts, out, split, seed)
            result, per_time, timing = evaluate(data, old)
            rows.extend(result)
            curves.extend(per_time)
            timings.append(timing)
    report(out, rows, curves, timings, splits)


if __name__ == "__main__":
    main()
