"""Run inside Flora. Reuse the step-1200 paired SynSE snapshots, with no training."""
import csv
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))
from models.fm import MappingNet
from utils.utils import task_definition

SOURCE = Path("output/time_pair_synse")
OUT = Path("output/zero_flow_synse")
PROTOCOLS = ("48_12", "55_5", "110_10", "96_24")
SEEDS = (1, 2, 3)
STEP = 1200
METHODS = ("mid", "early", "raw_mu", "early_mu", "zero_mu", "centroid")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
REPS = 3
CHUNK = 8


def load(protocol, seed):
    folder = SOURCE / protocol / f"seed{seed}"
    ck = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
    a = SimpleNamespace(**ck["args"])
    seen, unseen = map(int, protocol.split("_"))
    task = f"ntu{seen+unseen}_xsub_seen{seen}_unseen{unseen}"
    _, ids, train, *_ = task_definition(task)
    if (a.task_name != task or a.seed != seed or a.step_ratio != .5 or
            ck["step"] != STEP or a.total_iter != STEP or a.setting != "ZSL" or
            a.val_classes or a.low_shot or not a.use_features or
            list(ck["classes"]) != ids or set(ck["seen"]) != set(train) or
            tuple(ck["times"]) != (.5, .1)):
        raise ValueError(f"Wrong snapshot in {folder}")
    with np.load(a.data_path, allow_pickle=False) as data:
        x = data["zsl_data"]
        y = data["zsl_label"].reshape(-1)
    with np.load(folder / "time_pair.npz", allow_pickle=False) as cache:
        errors = cache["errors"]
        if (str(cache["task"]) != task or int(cache["seed"]) != seed or
                int(cache["step"]) != STEP or not np.array_equal(cache["times"], [.5,.1]) or
                not np.array_equal(cache["classes"], ids) or not np.array_equal(cache["labels"], y) or
                set(y) != set(ids) or errors.shape != (2, len(y), len(ids)) or
                x.shape != (len(y), a.ske_dim) or not np.isfinite(x).all()):
            raise ValueError(f"Feature / paired score mismatch in {folder}")
    m = MappingNet(a, raw_text=ck["raw_text"])
    for k in ("motion_encoder", "semantic_encoder", "velocity_predictor"):
        getattr(m, k).load_state_dict(ck["weights"][k])
    return (m.to(DEVICE).eval(), ck["fused"].to(DEVICE), ids,
            torch.as_tensor(x, dtype=torch.float32, device=DEVICE), y, errors)


def mu(enc, x):
    return enc.proj_mu(enc.backbone(x))


def sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize(DEVICE)


@torch.inference_mode()
def evaluate(protocol, seed):
    m, fused, ids, x, y, base = load(protocol, seed)
    bs = m.args.test_batch_size
    batches = x.split(bs)
    tokens = m.args.max_length + 1

    def build():
        h = mu(m.semantic_encoder, fused[ids])
        p = (1-m.sigma_min/m.sigma_max)*h + m.velocity_predictor(h, h.new_zeros(len(ids)))
        return p.mean(1).T.contiguous(), p.square().mean((1,2))

    def score(u, bank):
        w, b = bank
        return b - (2/u.size(-1))*(u @ w)

    def direct(s, h, t):
        # Same target and state as predict_zsl. Fold candidate chunks into the batch.
        parts = []
        for hc in h.split(CHUNK):
            a = hc[None].expand(len(s), -1, -1, -1).flatten(0,1)
            b = s[:,None].expand(-1, len(hc), -1, -1).flatten(0,1)
            ts = s.new_full((len(a),), t)
            v = m.velocity_predictor(m.psi(ts,a,b),ts)
            err = (v-m.Dt_psi(ts,a,b)).square().mean(2).mean(1)
            parts.append(err.reshape(len(s),len(hc)))
        return torch.cat(parts,1)

    def stock(b):
        return m.predict_zsl(b,ids,fused,None)["candidate_mse"]

    def vector(b):
        s = m.motion_encoder(b[:,None].expand(-1,tokens,-1))[0]
        h = m.semantic_encoder(fused[ids])[0]
        return direct(s,h,.5)

    def online(fn):
        return torch.cat([fn(b).argmin(1) for b in batches])

    def cached(bank):
        return online(lambda b: score(mu(m.motion_encoder,b), bank))

    # Check batched Flora against stock using identical noise, not for reporting accuracy.
    torch.manual_seed(seed)
    stock_check = stock(batches[0])
    torch.manual_seed(seed)
    vec_check = vector(batches[0])
    torch.testing.assert_close(vec_check,stock_check,rtol=3e-4,atol=2e-5)
    bank = build()
    w, bias = bank
    h = mu(m.semantic_encoder,fused[ids])
    u = torch.cat([mu(m.motion_encoder,b) for b in batches])
    fast = score(u, bank)

    def mean_flow(t):
        return torch.cat([direct(b[:,None].expand(-1,tokens,-1),h,t) for b in u.split(bs)])

    zero = mean_flow(0.)
    full = fast + u.square().mean(1,keepdim=True)
    torch.testing.assert_close(full,zero,rtol=3e-4,atol=2e-5)
    row = dict(protocol=protocol,seed=seed,step=STEP,n=len(y),batch=bs,chunk=CHUNK,
               device=torch.cuda.get_device_name() if x.is_cuda else "cpu",torch=str(torch.__version__),
               changes=int((fast.argmin(1)!=zero.argmin(1)).sum()),
               max_error=(full-zero).abs().max().item(),
               vector_check_error=(stock_check-vec_check).abs().max().item())
    scores = [base[0],base[1],score(u,(h.mean(1).T,h.square().mean((1,2)))).cpu().numpy(),
              mean_flow(.1).cpu().numpy(),fast.cpu().numpy(),score(u,(w,w.square().mean(0))).cpu().numpy()]
    details = []
    for k, e in zip(METHODS,scores):
        if not np.isfinite(e).all():
            raise ValueError(f"Invalid scores for {k}")
        p = np.asarray(ids)[e.argmin(1)]
        row[k] = 100*(p==y).mean()
        recalls = []
        for c in ids:
            mask = y==c
            recall = 100*(p[mask]==c).mean()
            recalls.append(recall)
            details.append(dict(protocol=protocol,seed=seed,method=k,id=c,n=int(mask.sum()),recall=recall))
        row[k+"_macro"] = np.mean(recalls)
    for k in METHODS:
        if k != "zero_mu":
            row["vs_"+k] = row["zero_mu"]-row[k]

    # All data resident. Measure one build plus a whole pass in the same timed call.
    jobs = [("stock",lambda: online(stock)), ("vector",lambda: online(vector)),
            ("total",lambda: cached(build())), ("query",lambda: cached(bank)), ("build",build)]
    online(stock)
    online(vector)
    if not torch.equal(cached(build()),fast.argmin(1)):
        raise ValueError("Batched cache prediction mismatch")
    timings = {k:[] for k,_ in jobs}
    for rep in range(REPS):
        for k,fn in jobs[rep:]+jobs[:rep]:
            torch.manual_seed(seed+rep)
            sync()
            start = perf_counter()
            result = fn()
            sync()
            timings[k].append((perf_counter()-start)*1000)
            del result
    for k, values in timings.items():
        row[k+"_ms"] = np.median(values)
        for i,v in enumerate(values):
            row[f"{k}_ms_{i+1}"] = v
    for k in ("stock","vector"):
        row[k+"_x"] = row[k+"_ms"]/row["total_ms"]
    return row,details


def save(name, rows):
    path = OUT/name
    tmp = path.with_suffix(".tmp")
    with tmp.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def main():
    torch.set_float32_matmul_precision("highest")
    OUT.mkdir(parents=True,exist_ok=True)
    rows, details = [], []
    for p in PROTOCOLS:
        for seed in SEEDS:
            print("Evaluating",p,seed,flush=True)
            r,d = evaluate(p,seed)
            rows.append(r)
            details.extend(d)
            save("summary.csv",rows)
            save("classes.csv",details)
            print("mid early zero_mu", *(f"{r[k]:.3f}" for k in ("mid","early","zero_mu")),
                  "changes",r["changes"],flush=True)
    print("step",STEP,"| accuracy (%) | paired pp | wins vs early")
    print("protocol",*METHODS,"vsMid vsEarly vsEarlyMu vsCent wins")
    for p in (*PROTOCOLS,"all"):
        group = [r for r in rows if p in (r["protocol"],"all")]
        keys = METHODS+("vs_mid","vs_early","vs_early_mu","vs_centroid")
        print(p,*(f"{np.mean([r[k] for r in group]):.3f}" for k in keys),
              f"{sum(r['vs_early']>0 for r in group)}/{len(group)}")
    print("Median ms per full ZSL feature set | total includes build | median paired ratios")
    print("protocol n batch stock vector build query total stock_x vector_x changes")
    for p in PROTOCOLS:
        group = [r for r in rows if r["protocol"]==p]
        keys = ("stock_ms","vector_ms","build_ms","query_ms","total_ms","stock_x","vector_x")
        print(p,group[0]["n"],group[0]["batch"],*(f"{np.median([r[k] for r in group]):.3f}" for k in keys),
              sum(r["changes"] for r in group))
    print(rows[0]["device"],"max error",max(r["max_error"] for r in rows),
          "zero_mu vs direct changes",sum(r["changes"] for r in rows),"/",sum(r["n"] for r in rows))
    print(OUT/"summary.csv")


if __name__ == "__main__":
    main()
