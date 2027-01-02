"""SynSE Xsub Table 1: paired Flora / Early / FF at a fixed training step."""
import argparse
import gc
import json
import logging
import os
from pathlib import Path
import re
import statistics

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from reproduce import ROOT, find, git, save_csv
from run_srfc import setup
from trainer import Trainer
from utils import utils

SPLITS = ("55_5", "48_12", "110_10", "96_24")
METHODS = ("Flora", "Early", "FF")
METRICS = ("Acc", "S", "U", "H")


def mu(encoder, x):
    return encoder.proj_mu(encoder.backbone(x))


def build_bank(model, text):
    h = mu(model.semantic_encoder, text)
    p = (1 - model.sigma_min / model.sigma_max) * h + model.velocity_predictor(h, h.new_zeros(len(h)))
    return p.mean(1).T.contiguous(), p.square().mean((1, 2)), h


def full_mse(u, bank):
    w, bias, _ = bank
    # The common query term cancels in argmin, but NOT in a ratio of two minima.
    return u.square().mean(1, keepdim=True) + (bias - (2 / u.shape[1]) * (u @ w))


def gzsl_predict(errors, seen, unseen, factor):
    # Columns are global NTU class IDs. Match MappingNet.predict_gzsl including ties.
    ratio = errors[:, seen].amin(1) / errors[:, unseen].amin(1)
    choose_unseen = ratio > factor
    is_seen = torch.zeros(errors.size(1), dtype=torch.bool, device=errors.device)
    is_seen[seen] = True
    return errors.masked_fill(choose_unseen[:, None] == is_seen[None, :], 1e6).argmin(1)


def metrics(labels, predictions, seen, setting):
    correct = labels == predictions
    if setting == "ZSL":
        return {"Acc": float(100 * correct.mean())}
    mask = np.isin(labels, seen)
    if not mask.any() or mask.all():
        raise ValueError("GZSL requires both seen and unseen examples")
    s, u = (float(100 * correct[m].mean()) for m in (mask, ~mask))
    return {"S": s, "U": u, "H": 2*s*u/(s+u) if s+u else 0.0}


def verify_bank(model, u, bank, errors):
    # Direct deterministic token-level flow error, independent of the affine expansion.
    h = bank[2]
    source = h[None].expand(len(u), -1, -1, -1).flatten(0, 1)
    dest = u[:, None, None, :].expand(-1, len(h), h.shape[1], -1).flatten(0, 1)
    t = source.new_zeros(len(source))
    pred = model.velocity_predictor(model.psi(t, source, dest), t)
    direct = (pred - model.Dt_psi(t, source, dest)).square().mean((1, 2)).reshape_as(errors)
    torch.testing.assert_close(errors, direct, rtol=3e-4, atol=2e-5)
    return (errors-direct).abs().max().item()


class TableTrainer(Trainer):
    def load_data(self):
        super().load_data()
        # No negative sampling or contrastive pairs are needed at evaluation.
        loader = self.zsl_loader if self.args.setting == "ZSL" else self.gzsl_loader
        ds = loader.dataset
        self.eval_loader = DataLoader(TensorDataset(torch.as_tensor(ds.data),
                                                   torch.as_tensor(ds.label).reshape(-1)),
                                      batch_size=self.args.test_batch_size, shuffle=False)

    @torch.no_grad()
    def evaluate(self, step):
        model = self.mapping_model
        model.eval()
        a = self.args
        general = a.setting == "GZSL"
        seen, unseen = self.seen_classes, self.unseen_classes
        ids = list(range(self.num_classes)) if general else unseen
        text = self.attuned_semantics
        final = step == a.total_iter
        if final:
            bank = build_bank(model, text[ids])
            labels, predictions = [], []
            classes = torch.as_tensor(ids, device=text.device)
        for i, (x, y) in enumerate(self.eval_loader):
            x = x.to(text.device, dtype=torch.float32)
            if not final:
                # Retain the two VAE draws from each scheduled evaluation. Skip
                # deterministic velocity calls and do not select on test labels.
                model.motion_encoder(x[:, None].expand(-1, a.max_length+1, -1))
                model.semantic_encoder(text[ids])
                continue
            if i == 0 and general:
                # Use identical RNG for the native and paired implementations.
                with torch.random.fork_rng(devices=[x.device.index] if x.is_cuda else []):
                    native = model.predict_gzsl(x, seen, unseen, text)["predictions_idx"]
            pair = model.predict_zsl(x, ids, text, None, path_times=(0.5, 0.1))["path_mse"]
            u = mu(model.motion_encoder, x)
            ff = full_mse(u, bank)
            if i == 0:
                self.check_error = verify_bank(model, u[:2], bank, ff[:2])
            errors = torch.cat([pair, ff[None]], dim=0)
            if not torch.isfinite(errors).all() or (ff < -2e-5).any():
                raise ValueError("Invalid candidate scores")
            if general:
                pred = torch.stack([gzsl_predict(e, seen, unseen, a.calibration_factor) for e in errors])
                if i == 0:
                    torch.testing.assert_close(native, pred[0])
            else:
                pred = classes[errors.argmin(2)]
            predictions.append(pred.cpu().numpy())
            labels.append(y.numpy())
        if final:
            y = np.concatenate(labels)
            pred = np.concatenate(predictions, axis=1)
            self.result = {key: metrics(y, p, seen, a.setting) for key, p in zip(METHODS, pred)}
            self.logger.info("%s final step %s: %s", a.setting, step, self.result)
            folder = Path(a.out_dir)
            np.savez_compressed(folder/"predictions.npz", labels=y, predictions=pred,
                                methods=METHODS, seen=seen, unseen=unseen)
            weights = {k: getattr(model, k).state_dict() for k in
                       ("motion_encoder", "semantic_encoder", "velocity_predictor")}
            torch.save(dict(weights=weights, args=vars(a), step=step, classes=unseen,
                            seen=seen, fused=text.cpu(), raw_text=model.class_embeddings.cpu()),
                       folder/"final.pt")
        model.train()

    test_zsl = evaluate
    test_gzsl = evaluate

    def print_best_accuracy(self):
        self.logger.info("Reporting only the fixed final step.")


def resolve(path):
    local = find(path)
    return local if local.exists() else (ROOT.parent/"flora1"/path).resolve()


def configure(split, seed, folder, setting):
    a = setup(split, seed, folder)
    if (a.ccf or a.cda or a.recon != "r0" or a.neighbor_mode != "fuse" or
            a.step_ratio != .5 or len(a.mixed_weights) != 2 or a.calibration_factor != .75):
        raise ValueError("Expected the standard SynSE configuration")
    a.setting = setting
    a.data_path = str(resolve(a.data_path))
    a.clip_checkpoint_path = str(resolve(a.clip_checkpoint_path))
    return a


def check(split, a):
    clip = Path(a.clip_checkpoint_path)
    if not (clip/"config.json").is_file():
        raise FileNotFoundError(f"Missing local CLIP model: {clip}")
    n, unseen, seen, *_ = utils.task_definition(a.task_name)
    print(split, a.data_path, "CLIP", clip, "weights", a.mixed_weights, "factor", a.calibration_factor)
    with np.load(a.data_path, allow_pickle=False) as data:
        for prefix, classes in (("train", seen), ("zsl", unseen), ("gzsl", range(n))):
            x, y = data[prefix+"_data"], data[prefix+"_label"].reshape(-1)
            if (x.shape != (len(y), a.ske_dim) or set(y) != set(classes)
                    or not np.isfinite(x).all()):
                raise ValueError(f"{split}: check {prefix} features and labels, shape {x.shape}")
            print(" ", prefix, x.shape, len(classes), "classes")


def train_job(a):
    folder = Path(a.out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("Exp")
    before = set(logger.handlers)
    try:
        utils.init_seed(a.seed)
        trainer = TableTrainer(a)
        trainer.train()
        return dict(methods=trainer.result, step=a.total_iter, setting=a.setting, seed=a.seed,
                    task=a.task_name, mixed_weight=a.mixed_weights, factor=a.calibration_factor,
                    direct_sample_max_error=trainer.check_error)
    finally:
        for h in set(logger.handlers) - before:
            logger.removeHandler(h)
            h.close()


def report(out, records):
    # Include only complete (ZSL, GZSL) pairs in the displayed table.
    rows = []
    for (p, seed), pair in records.items():
        if set(pair) != {"ZSL", "GZSL"}:
            continue
        for method in METHODS:
            if pair["ZSL"]["step"] != pair["GZSL"]["step"]:
                raise ValueError("Inconsistent training steps")
            row = dict(split=p, seed=seed, method=method, step=pair["ZSL"]["step"])
            for track in ("ZSL", "GZSL"):
                row.update(pair[track]["methods"][method])
            rows.append(row)
    if not rows:
        return
    save_csv(out/"seeds.csv", rows)
    stats = []
    wide = {method: {"Method": method} for method in METHODS}
    for p in SPLITS:
        for method in METHODS:
            group = [r for r in rows if r["split"] == p and r["method"] == method]
            if not group:
                continue
            item = dict(split=p, method=method, seeds=len(group))
            for key in METRICS:
                v = [r[key] for r in group]
                item[key] = statistics.mean(v)
                item[key+"_sd"] = statistics.stdev(v) if len(v)>1 else ""
                wide[method][p+"_"+key] = f"{item[key]:.2f}"
            stats.append(item)
    save_csv(out/"summary.csv", stats)
    save_csv(out/"table1.csv", list(wide.values()))
    header = ["Split", "Method", "Seeds", *METRICS]
    lines = [f"# NTU Xsub · SynSE · final step {rows[0]['step']} · mean (%)", "",
             "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in stats:
        cells = [r["split"], r["method"], str(r["seeds"])] + [f"{r[k]:.2f}" for k in METRICS]
        lines.append("| " + " | ".join(cells) + " |")
    (out/"table1.md").write_text("\n".join(lines)+"\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--run", default="table1")
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", opts.run):
        parser.error("Use a simple experiment name")
    if len(set(opts.seeds)) != len(opts.seeds) or len(set(opts.splits)) != len(opts.splits):
        parser.error("Duplicate seed or split")
    out = ROOT/"output/ff_table"/opts.run
    torch.set_float32_matmul_precision("highest")
    print("Torch", torch.__version__, "CUDA available", torch.cuda.is_available())
    for p in opts.splits:
        check(p, configure(p, opts.seeds[0], out, "ZSL"))
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required for training")
    if opts.check:
        print("Preflight passed. No training started.")
        return
    records = {}
    revision = git("rev-parse", "HEAD")
    for p in opts.splits:
        for seed in opts.seeds:
            pair = records[p, seed] = {}
            for setting in ("ZSL", "GZSL"):
                folder = out/p/f"seed{seed}"/setting
                a = configure(p, seed, folder, setting)
                path = folder/"result.json"
                spec = dict(git=revision, args=vars(a).copy())
                if path.exists():
                    record = json.loads(path.read_text(encoding="utf8"))
                    if record["spec"] != spec:
                        raise ValueError(f"Cache mismatch in {path}. Choose a new --run.")
                    print("Reuse", path, flush=True)
                else:
                    print("Train", p, seed, setting, flush=True)
                    record = dict(spec=spec, **train_job(a))
                    pending = path.with_suffix(".tmp")
                    pending.write_text(json.dumps(record, indent=2), encoding="utf8")
                    pending.replace(path)
                    gc.collect()
                    torch.cuda.empty_cache()
                pair[setting] = record
            report(out, records)
    print((out/"table1.md").read_text(encoding="utf8"), out, sep="\n")


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
