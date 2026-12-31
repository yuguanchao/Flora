"""Fixed-protocol paired Flora / SRFC evaluation on the official SynSE ZSL splits."""
import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np
import yaml

from run_bias import ROOT, reference_indices
from utils.diagnosis import write_rows
from utils.flow_calibration import fit_offsets

CONFIGS = {"48_12": "ntu60_xsub_unseen12", "55_5": "ntu60_xsub_unseen5",
           "110_10": "ntu120_xsub_unseen10", "96_24": "ntu120_xsub_unseen24"}
STRENGTH = 0.25
PER_CLASS = 32
BANK_SEED = 42
PAIR = (0.5, 0.1)


def setup(protocol, seed, folder):
    import options
    config = ROOT / "configs/synse" / (CONFIGS[protocol] + ".yaml")
    parser = options.get_args_parser()
    parser.set_defaults(**yaml.safe_load(config.read_text(encoding="utf-8")))
    args = parser.parse_args(["--config", str(config), "--seed", str(seed), "--out-dir", str(folder)])
    if (args.val_classes or args.low_shot or args.setting != "ZSL" or not args.use_features
            or args.total_iter % args.eval_iter or args.total_iter != 1200):
        raise ValueError(f"Unexpected SynSE settings in {config}")
    return args


def train_once(args, target, *, time_pair=False):
    import torch
    import utils.utils as utils
    from trainer import Trainer

    if time_pair and args.step_ratio != PAIR[0]:
        raise ValueError("Time-pair mode expects Flora's original t=0.5")
    times = PAIR if time_pair else ()
    key = "path_mse" if time_pair else "candidate_mse"
    batch_axis = 1 if time_pair else 0

    class PairedTrainer(Trainer):
        @torch.no_grad()
        def test_zsl(self, nb_iter):
            # Keep the original evaluation schedule and VAE draws. Score labels only at the end.
            self.mapping_model.eval()
            final = nb_iter == self.args.total_iter
            errors, labels = [], []
            for batch, y, *_ in self.zsl_loader:
                result = self.mapping_model.predict_zsl(
                    batch.cuda().float(), self.unseen_classes, self.attuned_semantics, None,
                    path_times=times if final else ())
                if final:
                    errors.append(result[key].cpu().numpy())
                    labels.append(y.cpu().numpy().reshape(-1))
            if final:
                self.query = np.concatenate(errors, axis=batch_axis)
                self.labels = np.concatenate(labels)
            self.mapping_model.train()

        def print_best_accuracy(self):
            self.logger.info("Reporting only the fixed final step.")

    target.parent.mkdir(parents=True, exist_ok=True)
    utils.init_seed(args.seed)
    t = PairedTrainer(args)
    ds = t.data_loader["train"].dataset
    y = np.asarray(ds.label).reshape(-1)
    if set(y) != set(t.seen_classes) or set(t.seen_classes) & set(t.unseen_classes):
        raise ValueError("The training feature labels do not match the official seen split")
    idx = reference_indices(y, t.seen_classes, PER_CLASS, BANK_SEED)
    t.train()
    t.mapping_model.eval()
    torch.manual_seed(args.seed)
    refs = []
    with torch.no_grad():
        for batch in torch.as_tensor(ds.data[idx], dtype=torch.float32).split(args.test_batch_size):
            result = t.mapping_model.predict_zsl(batch.cuda(), t.unseen_classes, t.attuned_semantics,
                                                 None, path_times=times)
            refs.append(result[key].cpu().numpy())
    if time_pair:
        model = t.mapping_model
        weights = {k: getattr(model, k).state_dict() for k in
                   ("motion_encoder", "semantic_encoder", "velocity_predictor")}
        snapshot = target.parent / "final.pt"
        pending = snapshot.with_suffix(".tmp.pt")
        torch.save(dict(weights=weights, args=vars(args), step=args.total_iter,
                        classes=t.unseen_classes, seen=t.seen_classes, times=PAIR,
                        raw_text=model.class_embeddings.cpu(), fused=t.attuned_semantics.cpu()), pending)
        pending.replace(snapshot)
    tmp = target.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, task=args.task_name, step=args.total_iter, seed=args.seed,
                        classes=t.unseen_classes, seen=t.seen_classes, errors=t.query, labels=t.labels,
                        reference=np.concatenate(refs, axis=batch_axis), ref_labels=y[idx],
                        indices=idx, bank_seed=BANK_SEED, times=times)
    tmp.replace(target)


def measure(data, args):
    from utils.utils import task_definition
    _, ids, seen, *_ = task_definition(args.task_name)
    ids = np.asarray(ids)
    labels, scores = data["labels"], data["errors"]
    ref, source = data["reference"], data["ref_labels"]
    classes, counts = np.unique(source, return_counts=True)
    if (str(data["task"]) != args.task_name or data["step"] != args.total_iter
            or data["seed"] != args.seed or data["bank_seed"] != BANK_SEED
            or not np.array_equal(data["classes"], ids) or set(data["seen"]) != set(seen)
            or labels.ndim != 1 or set(labels) != set(ids) or set(classes) != set(seen)
            or not np.all(counts == PER_CLASS) or len(np.unique(data["indices"])) != len(source)
            or scores.shape != (len(labels), len(ids)) or not np.isfinite(scores).all()
            or ref.shape != (len(source), len(ids))):
        raise ValueError("Wrong split, seed, labels, reference subset or scores in cache")
    offsets = fit_offsets(ref, source, STRENGTH)[0]
    row = dict(task=args.task_name, seed=args.seed, step=args.total_iter, strength=STRENGTH)
    details = []
    for method in ("Flora", "SRFC"):
        pred = ids[(scores - offsets[method]).argmin(1)]
        recalls = []
        for i, c in enumerate(ids):
            mask = labels == c
            recall = 100*(pred[mask] == c).mean()
            recalls.append(recall)
            details.append(dict(task=args.task_name, seed=args.seed, run=method, class_id=c,
                                count=mask.sum(), recall=recall, predicted_pct=100*(pred == c).mean(),
                                offset=offsets[method][i]))
        row[method] = 100*(pred == labels).mean()
        row[method + "_macro"] = np.mean(recalls)
    row["delta_pp"] = row["SRFC"] - row["Flora"]
    row["macro_delta_pp"] = row["SRFC_macro"] - row["Flora_macro"]
    return row, details


def measure_pair(data, args):
    """Recompute SRFC from the matching time's references for each arm."""
    if ("times" not in data or not np.array_equal(data["times"], PAIR)
            or data["errors"].ndim != 3 or data["reference"].ndim != 3
            or len(data["errors"]) != 2 or len(data["reference"]) != 2):
        raise ValueError("Expected a paired 0.5/0.1 score cache")
    results, details = [], []
    for i, time in enumerate(PAIR):
        arm = dict(data)
        arm.update(errors=data["errors"][i], reference=data["reference"][i])
        row, classes = measure(arm, args)
        results.append(row)
        details.extend(dict(item, time=time) for item in classes)
    mid, early = results
    row = dict(mid, early=early["Flora"], early_SRFC=early["SRFC"],
               early_macro=early["Flora_macro"], early_SRFC_macro=early["SRFC_macro"],
               vs_Flora=early["SRFC"]-mid["Flora"], Sgain=early["delta_pp"],
               Tgain=early["SRFC"]-mid["SRFC"],
               interaction=early["delta_pp"]-mid["delta_pp"],
               macro_vs_Flora=early["SRFC_macro"]-mid["Flora_macro"])
    return row, details


def print_pairs(results):
    keys = ("Flora", "SRFC", "early", "early_SRFC", "vs_Flora", "Sgain", "Tgain", "interaction")
    print(f"\nSynSE | step 1200 | lambda={STRENGTH} | {PER_CLASS} per seen class")
    print("protocol seed      .5    .5+S      .1    .1+S vsFlora   Sgain   Tgain   inter")
    for protocol, rows in results.items():
        for r in rows:
            print(f"{protocol:8} {r['seed']:4}", *(f"{r[k]:7.3f}" for k in keys))
        print(f"{protocol:8} mean", *(f"{np.mean([r[k] for r in rows]):7.3f}" for k in keys))
        print("  paired wins (.1+S):", " | ".join(
            f"vs {name} {sum(r[k] > 0 for r in rows)}/{len(rows)}"
            for name, k in ((".5", "vs_Flora"), (".1", "Sgain"), (".5+S", "Tgain"))))


def run_protocol(opts, protocol):
    out = ROOT / opts.out / protocol
    rows, details = [], []
    for seed in opts.seeds:
        folder = out / f"seed{seed}"
        args = setup(protocol, seed, folder)
        target = folder / ("time_pair.npz" if opts.time_pair else "scores.npz")
        if opts.dry_run:
            print(args.task_name, seed, args.data_path, "cached" if target.is_file() else "train")
            continue
        if not target.is_file():
            if not (ROOT / args.data_path).is_file():
                raise FileNotFoundError(f"Missing SynSE feature file: {ROOT / args.data_path}")
            if opts.worker:
                train_once(args, target, time_pair=opts.time_pair)
                return
            cmd = [sys.executable, str(Path(__file__).resolve()), "--worker",
                   "--protocol", protocol, "--seeds", str(seed), "--out", str(opts.out)]
            if opts.time_pair:
                cmd.append("--time-pair")
            subprocess.run(cmd, cwd=ROOT, check=True)
        with np.load(target, allow_pickle=False) as data:
            if opts.time_pair:
                row, classes = measure_pair(dict(data), args)
            else:
                row, classes = measure(data, args)
        rows.append(row)
        details.extend(classes)
        write_rows(out / "summary.csv", rows)
        write_rows(out / "classes.csv", details)
    if opts.time_pair or opts.dry_run:
        return rows
    print(f"\nSynSE {protocol} | step 1200 | lambda={STRENGTH} | {PER_CLASS} per seen class")
    print("seed   Flora    SRFC    delta   macro_F macro_S macro_delta")
    keys = ("Flora", "SRFC", "delta_pp", "Flora_macro", "SRFC_macro", "macro_delta_pp")
    for r in rows:
        print(f"{r['seed']:4}", *(f"{r[k]:7.3f}" for k in keys))
    print("mean", *(f"{np.mean([r[k] for r in rows]):7.3f}" for k in keys))
    if len(rows) > 1:
        print(f"Paired delta SD: {np.std([r['delta_pp'] for r in rows], ddof=1):.3f} pp")
    print(out)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=[*CONFIGS, "all"], default="48_12")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--time-pair", action="store_true",
                        help="Evaluate 0.5 and 0.1 with shared latent draws, each with and without SRFC")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    opts = parser.parse_args()
    if len(set(opts.seeds)) != len(opts.seeds):
        parser.error("Duplicate seeds")
    if opts.out is None:
        opts.out = Path("output/time_pair_synse" if opts.time_pair else "output/srfc_synse")
    protocols = list(CONFIGS) if opts.protocol == "all" else [opts.protocol]
    results = {p: run_protocol(opts, p) for p in protocols}
    if opts.time_pair and not opts.dry_run and not opts.worker:
        print_pairs(results)
        print(ROOT / opts.out)


if __name__ == "__main__":
    main()
