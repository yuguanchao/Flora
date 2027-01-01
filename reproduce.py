"""Run fixed-step FF comparisons or a separate pinned upstream Flora checkout."""
import argparse
import csv
import gc
import json
import logging
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import yaml

ROOT = Path(__file__).resolve().parent
UPSTREAM = "5ce56fdafd58a5cdd144554b2b381c19855e52d7"
SYN = {"48_12": "ntu60_xsub_unseen12", "55_5": "ntu60_xsub_unseen5",
       "110_10": "ntu120_xsub_unseen10", "96_24": "ntu120_xsub_unseen24"}
CONFIG = {p: f"configs/synse/{name}.yaml" for p, name in SYN.items()}
CONFIG.update({f"pku{i}": f"configs/sadave_random_split/pku51_xsub_unseen5_split{i}.yaml"
               for i in (1, 2, 3)})


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, encoding="utf8").strip()


def find(path):
    for base in (ROOT, ROOT/"pretrain_skeleton", ROOT.parent/"Flora",
                 ROOT.parent/"Flora"/"pretrain_skeleton"):
        if (base/path).exists():
            return (base/path).resolve()
    return ROOT/path


def assets(protocol):
    cfg = yaml.safe_load((ROOT/CONFIG[protocol]).read_text(encoding="utf8"))
    assert cfg["use_features"] and cfg["total_iter"] == 1200 and cfg["setting"] == "ZSL"
    paths = {"data": find(cfg["data_path"]), "clip": find(cfg["clip_checkpoint_path"])}
    if cfg["shiftgcn_checkpoint_path"]:
        paths["shift"] = find(cfg["shiftgcn_checkpoint_path"])
    return paths


def has_shift():
    return subprocess.run([sys.executable, "-c", "import torch, shift_cuda"],
                          stderr=subprocess.DEVNULL).returncode == 0


def preflight(protocols, track):
    import numpy as np
    import torch
    print("Python", sys.version.split()[0], "torch", torch.__version__, "CUDA", torch.cuda.is_available())
    missing = set()
    for p in protocols:
        for kind, path in assets(p).items():
            if kind == "shift" and track not in ("check", "official"):
                continue
            ok = (path/"config.json").is_file() if kind == "clip" else path.is_file()
            print(p, kind, "OK" if ok else "MISSING", path)
            if not ok:
                missing.add(kind)
            elif kind == "data":
                with np.load(path, allow_pickle=False) as data:
                    keys = set(data.files)
                required = {"train_data", "train_label", "zsl_data", "zsl_label"}
                if track in ("official", "check") or (track == "ff" and p in SYN):
                    required.update(("gzsl_data", "gzsl_label"))
                if required - keys:
                    print(p, "missing arrays", sorted(required - keys))
                    missing.update(required - keys)
    if track in ("official", "check", "compat"):
        git("cat-file", "-e", UPSTREAM + "^{commit}")
    if track == "check":
        print("shift_cuda import", has_shift(), "nvcc", shutil.which("nvcc"))
        print("Only official needs shift_cuda and the listed shift weights. Check includes official GZSL keys.")
        return
    if missing or not torch.cuda.is_available():
        raise SystemExit(f"Training requires CUDA and local files. Missing assets: {sorted(missing)}")


def export_author(dest, compat):
    archive = dest/"source.zip"
    git("archive", "--format=zip", "--output="+str(archive), UPSTREAM, "configs", "main.py",
        "options.py", "trainer.py", "feeders", "graph", "models", "utils", "semantics")
    with ZipFile(archive) as z:
        z.extractall(dest)
    if compat:
        fm = dest/"models/fm.py"
        src = fm.read_text(encoding="utf8")
        imp = "from .shiftgcn.shiftgcn import Model as ShiftGCNModel"
        cond = "if self.args.shiftgcn_checkpoint_path is not None:"
        if src.count(imp) != 1 or src.count(cond) != 1:
            raise ValueError("Unexpected upstream Shift-GCN code")
        src = src.replace(imp, "").replace(cond, "if not self.args.use_features and " +
                                           cond[3:] + "\n            " + imp)
        fm.write_text(src, encoding="utf8")
        # Feature-only ZSL compatibility for archives without the unused GZSL arrays.
        trainer = dest/"trainer.py"
        lines = trainer.read_text(encoding="utf8").splitlines(keepends=True)
        skip = ("self.data_loader['test_gzsl'] =", "self.gzsl_loader = self.data_loader['test_gzsl']",
                "self.logger.info(f'Loading GZSL Testing dataloader done.')")
        kept = [line for line in lines if not line.strip().startswith(skip)]
        if len(lines) - len(kept) != len(skip):
            raise ValueError("Unexpected upstream GZSL setup")
        trainer.write_text("".join(kept), encoding="utf8")


def author_env(dest, compat):
    env = os.environ.copy()
    if not compat and not has_shift():
        cuda = dest/"models/shiftgcn/Temporal_shift/cuda"
        print("Building the upstream shift_cuda extension in a temporary directory.", flush=True)
        subprocess.run([sys.executable, "setup.py", "build_ext", "--inplace", "--force"],
                       cwd=cuda, check=True)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(cuda), env.get("PYTHONPATH")]))
        subprocess.run([sys.executable, "-c", "import torch, shift_cuda"], cwd=dest, env=env, check=True)
    return env


def parse_log(log):
    scores = re.findall(r"Iter 1200: ZSL Accuracy: ([\d.]+)%", log)
    peaks = re.findall(r"Best ZSL Results: ([\d.]+)%", log)
    if len(scores) != 1 or len(peaks) != 1:
        raise ValueError("Expected one complete upstream ZSL run")
    return {"final_1200": float(scores[0]), "best_diagnostic": float(peaks[0])}


def author_run(dest, env, out, p, seed, compat):
    paths = assets(p)
    folder = out/p/f"seed{seed}"
    if folder.exists():
        folder = out/p/f"seed{seed}_retry{len(list((out/p).glob(f'seed{seed}*')))}"
    folder.mkdir(parents=True)
    cmd = [sys.executable, "main.py", "--config", CONFIG[p], "--seed", str(seed),
           "--out-dir", str(folder), "--data-path", str(paths["data"]),
           "--clip-checkpoint-path", str(paths["clip"])]
    if "shift" in paths and not compat:
        cmd += ["--shiftgcn-checkpoint-path", str(paths["shift"])]
    subprocess.run(cmd, cwd=dest, env=env, check=True)
    return parse_log((folder/"run.log").read_text(encoding="utf8"))


def ff_run(out, p, seed):
    import torch
    torch.set_float32_matmul_precision("highest")
    paths = assets(p)
    if p in SYN:
        import run_srfc as sr
        import run_zero_synse as syn
        syn.SOURCE = out/"time_pair_synse"
        folder = syn.SOURCE/p/f"seed{seed}"
        a = sr.setup(p, seed, folder)
    else:
        import run_zero_pku as pku
        pku.OUT = out/"zero_pku"
        a = pku.setup(int(p[-1]), seed)
    a.data_path = str(paths["data"])
    a.clip_checkpoint_path = str(paths["clip"])
    if p not in SYN:
        pku.preflight(a)
        return pku.one(int(p[-1]), a)
    target = folder/"time_pair.npz"
    if not target.exists():
        log = logging.getLogger("Exp")
        before = set(log.handlers)
        try:
            sr.train_once(a, target, time_pair=True)
        finally:
            for h in set(log.handlers)-before:
                log.removeHandler(h)
                h.close()
        gc.collect()
        torch.cuda.empty_cache()
    row, details = syn.evaluate(p, seed)
    save_csv(folder/"classes.csv", details)
    return row


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def summarize(out, track, records):
    rows = []
    if track == "ff":
        for group, name in ((True, "zero_flow_synse"), (False, "zero_pku")):
            subset = [r for p, _, r in records if (p in SYN) == group]
            if subset:
                save_csv(out/name/"summary.csv", subset)
    for p, seed, r in records:
        if track == "ff":
            ff = r["zero_mu" if p in SYN else "FF"]
            values = dict(mid=r["mid"], early=r["early"], FF=ff, vs_mid_pp=ff-r["mid"],
                          vs_early_pp=ff-r["early"], changes=r["changes"], n=r["n"])
        else:
            values = r
        rows.append(dict(track=track, protocol=p, seed=seed, **values))
    save_csv(out/"seeds.csv", rows)
    cols = [k for k in values if k not in ("changes", "n")]
    lines = [f"# {track} | ZSL (%) | step 1200", "", "Mean ± sample SD across seeds. Deltas in pp.",
             "", "| protocol | seeds | " + " | ".join(cols) + " |", "|---|---|" + "---|"*len(cols)]
    for p in dict.fromkeys(r["protocol"] for r in rows):
        rs = [r for r in rows if r["protocol"] == p]
        cells = [p, str(len(rs))]
        for k in cols:
            v = [r[k] for r in rs]
            cells.append(f"{statistics.mean(v):.3f}" +
                         (f" ± {statistics.stdev(v):.3f}" if len(v)>1 else ""))
        lines.append("| " + " | ".join(cells) + " |")
    (out/"report.md").write_text("\n".join(lines)+"\n", encoding="utf8")


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("track", choices=["check", "ff", "official", "compat", "latency"])
    parser.add_argument("--protocol", choices=[*CONFIG, "all"], default="48_12")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--run", default="mentor1")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use a simple run name and distinct seeds")
    protocols = list(CONFIG) if args.protocol == "all" else [args.protocol]
    base = ROOT/"output/reproduce"/args.run
    if args.track == "latency":
        import run_zero_latency as ntu
        import run_zero_paper as paper
        for module, name in ((ntu, "zero_latency"), (paper, "zero_paper")):
            module.ROOT = base/"ff"
            module.OUT = module.ROOT/name
            module.main()
        return
    preflight(protocols, args.track)
    if args.track == "check":
        return
    out = base/args.track
    spec = dict(track=args.track, protocols=protocols, seeds=args.seeds, git=git("rev-parse", "HEAD"),
                upstream=UPSTREAM, paths={p: {k: str(v) for k, v in assets(p).items()} for p in protocols})
    manifest = out/"manifest.json"
    if args.resume:
        if not manifest.is_file() or json.loads(manifest.read_text(encoding="utf8")) != spec:
            parser.error("Resume requires the original run, revision, paths, protocols and seeds")
    else:
        if out.exists():
            parser.error(f"{out} exists. Choose another --run or explicitly --resume.")
        out.mkdir(parents=True)
        manifest.write_text(json.dumps(spec, indent=2), encoding="utf8")
    records = []
    with TemporaryDirectory() as tmp:
        dest = Path(tmp)
        compat = args.track == "compat"
        if args.track != "ff":
            export_author(dest, compat)
            env = author_env(dest, compat)
        for p in protocols:
            for seed in args.seeds:
                print(args.track, p, "seed", seed, flush=True)
                path = out/f"{p}_seed{seed}.json"
                if not path.exists():
                    row = (ff_run(out, p, seed) if args.track == "ff" else
                           author_run(dest, env, out, p, seed, compat))
                    pending = path.with_suffix(".tmp")
                    pending.write_text(json.dumps(row, default=lambda x: x.item()), encoding="utf8")
                    pending.replace(path)
                records.append((p, seed, json.loads(path.read_text(encoding="utf8"))))
                summarize(out, args.track, records)
    print((out/"report.md").read_text(encoding="utf8"), out, sep="\n")


if __name__ == "__main__":
    main()
