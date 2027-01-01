"""Flora 40/8 proxy evaluation. Run from the repo root with python - or as a file."""
import csv, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))
from run_bias import restore_proxy

root = Path("output")
splits = (45, 46, 47)
dest = root / "zero_flow48" / "holdout"
dest.mkdir(parents=True, exist_ok=True)
methods = ("mid", "early", "raw_mu", "early_mu", "zero_mu", "centroid")
repeats = 3

def mu(enc, x):
    return enc.proj_mu(enc.backbone(x))

@torch.inference_mode()
def evaluate(split, seed):
    name = f"split{split}_seed{seed}"
    folder = root / "graph48" / (name + "_shared")
    with np.load(folder / "d0/diagnostics.npz") as d:
        m, a, *_ = restore_proxy(folder, d, SimpleNamespace(device=None))
        ids, y = d["classes"], d["labels"].reshape(-1)
        assert (int(d["split"]), int(d["seed"])) == (split,seed)
        assert m.args.step_ratio == .5 and np.array_equal(np.unique(y), ids)
        with np.load(m.args.data_path) as z:
            lab = z["train_label"].reshape(-1)
            keep = np.isin(lab, ids)
            assert np.array_equal(lab[keep], y)
            data = z["train_data"][keep]
        centers = np.stack([data[y == c].mean(0) for c in ids])
        np.testing.assert_allclose(centers,d["centers"],rtol=1e-5,atol=1e-6)
    x = torch.as_tensor(data,device=a.device,dtype=torch.float32)
    batches = x.split(m.args.test_batch_size)
    classes = ids.tolist()

    def build():
        h = mu(m.semantic_encoder, a[classes])
        p = (1-m.sigma_min/m.sigma_max)*h + m.velocity_predictor(h,h.new_zeros(len(ids)))
        return p.mean(1).T.contiguous(), p.square().mean((1,2))

    W, bias = build()
    h = mu(m.semantic_encoder, a[classes])
    def score(u, w=W, b=bias):
        return b - (2/u.size(1)) * (u @ w)

    def direct(u, t):
        v = u[:,None].expand(-1,h.size(1),-1)
        timevec = u.new_full((len(u),),t)
        def err(row):
            src = row.expand_as(v)
            pred = m.velocity_predictor(m.psi(timevec,src,v),timevec)
            return (pred-m.Dt_psi(timevec,src,v)).square().mean((1,2))
        return torch.stack([err(row) for row in h],1)

    def sync():
        if a.is_cuda:
            torch.cuda.synchronize(a.device)

    def stock():
        return torch.cat([m.predict_zsl(b,classes,a,None)["predictions_idx"] for b in batches])

    def cached():
        return torch.cat([score(mu(m.motion_encoder,b)).argmin(1) for b in batches])

    def timed(fn):
        sync()
        start = time.perf_counter()
        result = fn()
        sync()
        return result, 1000*(time.perf_counter()-start)

    torch.manual_seed(100000+seed)
    path = torch.cat([m.predict_zsl(b,classes,a,None,path_times=(.5,.1))["path_mse"]
                      for b in batches],1)
    u = torch.cat([mu(m.motion_encoder,b) for b in batches])
    fast = score(u)
    plain = torch.cat([direct(b,0.) for b in u.split(m.args.test_batch_size)])
    full = fast + u.square().mean(1,keepdim=True)
    torch.testing.assert_close(full,plain,rtol=2e-4,atol=1e-5)
    disagreement = int((fast.argmin(1)!=plain.argmin(1)).sum())
    early = torch.cat([direct(b,.1) for b in u.split(m.args.test_batch_size)])
    scores = [path[0],path[1],score(u,h.mean(1).T,h.square().mean((1,2))),early,
              fast,score(u,W,W.square().mean(0))]
    row = dict(split=split,seed=seed,n=len(y),batch=m.args.test_batch_size,
               device=torch.cuda.get_device_name(a.device) if a.is_cuda else "cpu",
               changes=disagreement,max_error=(full-plain).abs().max().item())
    for k,s in zip(methods,scores):
        assert torch.isfinite(s).all()
        right = ids[s.argmin(1).cpu().numpy()] == y
        row[k] = 100*right.mean()
        row[k+"_macro"] = 100*np.mean([right[y==c].mean() for c in ids])
    # Resident features; warm up both classifiers. Timed calls include prediction.
    stock()
    assert torch.equal(cached(),fast.argmin(1))
    times = {"stock":[], "cache":[], "build":[]}
    for i in range(repeats):
        order = [("stock",stock),("cache",cached),("build",build)]
        for k,fn in (order if i%2==0 else order[::-1]):
            _, ms = timed(fn)
            times[k].append(ms)
    for k, vals in times.items():
        row[k+"_ms"] = np.median(vals)
    row["speedup"] = row["stock_ms"]/(row["build_ms"]+row["cache_ms"])
    return row

rows = []
print("split seed", *methods, "stock_ms build_ms cache_ms speedup changes",flush=True)
for i in splits:
    for j in (1,2,3):
        r = evaluate(i,j)
        rows.append(r)
        with (dest/"summary.csv").open("w",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(r))
            writer.writeheader()
            writer.writerows(rows)
        print(i,j,*(f"{r[k]:.3f}" for k in methods+("stock_ms","build_ms","cache_ms","speedup")),r["changes"],flush=True)
def col(k):
    return np.array([r[k] for r in rows])
for suffix in ("","_macro"):
    print("mean"+suffix, *(f"{col(k+suffix).mean():.3f}" for k in methods))
for k in ("mid","early","early_mu","raw_mu","centroid"):
    delta = col("zero_mu")-col(k)
    print("zero_mu vs",k, f"{delta.mean():+.3f} pp, wins {(delta>0).sum()}/{len(delta)}, by split",
          *(f"{v:+.3f}" for v in delta.reshape(3,3).mean(1)))
print("device",r["device"],"batch",r["batch"],"median speedup incl build",round(np.median(col("speedup")),2),
      "max abs error",col("max_error").max(),"top1 changes",col("changes").sum(),"/",col("n").sum())
print(dest/"summary.csv")
