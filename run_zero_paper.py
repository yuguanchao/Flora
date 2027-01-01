"""Run from Flora root. Batch-one head latency on resident ZSL features. No training."""
import csv, sys
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace
import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))
from models.fm import MappingNet
from utils.utils import task_definition

ROOT = Path("output")
OUT = ROOT / "zero_paper"
TASKS = ("1","2","3")
SEEDS = (1, 2, 3)
STEP = 1200
N = 100
WARM = 10
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
METHODS = ("original", "batched", "direct0", "tokens", "affine")


def read_summary():
    all_rows, stats = [], []
    for source, field, groups, key in [
            ("zero_flow_synse","protocol",("48_12","55_5","110_10","96_24"),"zero_mu"),
            ("zero_pku","split",TASKS,"FF")]:
        with (ROOT/source/"summary.csv").open(newline="") as f:
            records = list(csv.DictReader(f))
        table = {(r[field],int(r["seed"])):r for r in records}
        if len(table)!=len(records) or set(table)!={(p,s) for p in groups for s in SEEDS}:
            raise ValueError("Incomplete or duplicate rows in "+source)
        for p in groups:
            paired = []
            for seed in SEEDS:
                r = table[p,seed]
                if int(r["step"])!=STEP or int(r["n"])<=0:
                    raise ValueError("Check training step and n")
                row = dict(source=source,protocol=p,seed=seed,n=int(r["n"]),step=STEP,
                           changes=int(r["changes"]),max_error=float(r["max_error"]))
                for suff in ("","_macro"):
                    for tag in ("mid","early","FF"):
                        a = float(r[(key if tag=="FF" else tag)+suff])
                        if not 0<=a<=100:
                            raise ValueError("Invalid accuracy")
                        row[tag+suff] = a
                    for tag in ("mid","early"):
                        row["vs_"+tag+suff] = row["FF"+suff]-row[tag+suff]
                paired.append(row)
                all_rows.append(row)
            if len({row["n"] for row in paired})!=1:
                raise ValueError("Different test sizes for paired seeds")
            desc = dict(source=source,protocol=p,n_per_seed=paired[0]["n"],seeds=len(paired))
            for suff in ("","_macro"):
                for tag in ("mid","early","FF","vs_mid","vs_early"):
                    col = tag+suff
                    v = np.array([r[col] for r in paired])
                    desc[col]=v.mean()
                    desc[col+"_sd"]=v.std(ddof=1)
                    if tag.startswith("vs"):
                        desc[col+"_wins"]=int((v>0).sum())
            stats.append(desc)
    write("paired.csv",all_rows)
    write("by_split.csv",stats)
    print("Accuracy mean +/- seed SD, paired differences in pp | wins vs early | FF macro")
    print("split   t=.5    t=.1    FF    vsMid    vsEarly    wins    macro")
    for r in stats:
        print(r["protocol"], *(f"{r[k]:.3f}+/-{r[k+'_sd']:.3f}" for k in ("mid","early","FF","vs_mid","vs_early")),
              r["vs_early_wins"], f"{r['FF_macro']:.3f}")
    print("Full-set top1 changes vs direct0",sum(r["changes"] for r in all_rows),"/",sum(r["n"] for r in all_rows),
          "| max error",max(r["max_error"] for r in all_rows),flush=True)
    return table


def mu(enc,x):
    return enc.proj_mu(enc.backbone(x))


def sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize(DEVICE)


def write(name, rows):
    file = OUT/name
    tmp = file.with_suffix(".tmp")
    with tmp.open("w",newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(file)


@torch.inference_mode()
def evaluate(p,seed,record):
    ck = torch.load(ROOT/"zero_pku"/f"split{p}_seed{seed}"/"final.pt",
                    map_location="cpu",weights_only=True)
    a = SimpleNamespace(**ck["args"])
    k = 5
    task = f"pku51_xsub_seen46_unseen5_sadave_split{p}"
    _,ids,seen,*_ = task_definition(task)
    if (a.task_name!=task or a.seed!=seed or a.step_ratio!=.5 or ck["step"]!=STEP
        or int(record["step"])!=STEP or list(ck["classes"])!=ids or set(ck["seen"])!=set(seen)
        or a.val_classes or a.low_shot or not a.use_features or a.setting!="ZSL"):
        raise ValueError(f"Snapshot mismatch: {p}/{seed}")
    model = MappingNet(a,raw_text=ck["raw_text"])
    for name in ("motion_encoder","semantic_encoder","velocity_predictor"):
        getattr(model,name).load_state_dict(ck["weights"][name])
    model.to(DEVICE).eval()
    f = ck["fused"].to(DEVICE)
    with np.load(a.data_path) as data:
        x = torch.as_tensor(data["zsl_data"],device=DEVICE,dtype=torch.float32)
        y = data["zsl_label"].reshape(-1)
    if len(y)!=int(record["n"]) or set(y)!=set(ids) or x.shape!=(len(y),a.ske_dim):
        raise ValueError("Wrong feature set")
    text = f[ids]
    h = mu(model.semantic_encoder,text)
    t0,t5 = h.new_zeros(k),h.new_full((k,),.5)
    proto = (1-model.sigma_min/model.sigma_max)*h + model.velocity_predictor(h,t0)
    w = (2*proto.mean(1)/proto.size(-1)).T.contiguous()
    bias = proto.square().mean((1,2))

    def original(b):
        return model.predict_zsl(b,ids,f,None)["candidate_mse"]

    def flow(src,dst,t):
        state = model.psi(t,src,dst)
        v = model.velocity_predictor(state,t)
        return (v-model.Dt_psi(t,src,dst)).square().mean(2).mean(1)[None]

    def batched(b):
        # Give the baseline one batched DiT call and pre-index its text tokens.
        dst = model.motion_encoder(b[:,None].expand(-1,text.size(1),-1))[0]
        src = model.semantic_encoder(text)[0]
        return flow(src,dst.expand_as(src),t5)

    def direct0(b):
        dst = mu(model.motion_encoder,b)[:,None].expand_as(h)
        return flow(h,dst,t0)

    def tokens(b):
        u = mu(model.motion_encoder,b)
        return (u[:,None]-proto).square().mean((1,2))[None]

    def affine(b):
        u = mu(model.motion_encoder,b)
        return torch.addmm(bias,u,w,alpha=-1)

    funcs = dict(original=original,batched=batched,direct0=direct0,tokens=tokens,affine=affine)
    torch.manual_seed(seed)
    r0 = original(x[:1])
    torch.manual_seed(seed)
    torch.testing.assert_close(batched(x[:1]),r0,rtol=3e-4,atol=2e-5)
    # Full-set consistency check, excluded from benchmark.
    out = torch.cat([affine(b).argmin(1) for b in x.split(a.test_batch_size)])
    acc = 100*(np.array(ids)[out.cpu().numpy()]==y).mean()
    if abs(acc-float(record["FF"]))>1e-5:
        print("Check top1 rounding",p,seed,acc,record["FF"])
    rng = np.random.default_rng(5000+seed)
    indices = rng.choice(len(x),N+WARM,replace=len(x)<N+WARM)
    tests = [x[i:i+1] for i in indices]
    changes = 0
    for b in tests[WARM:]:
        d = direct0(b)
        t = tokens(b)
        q = affine(b)
        full = q + mu(model.motion_encoder,b).square().mean(1,keepdim=True)
        torch.testing.assert_close(t,d,rtol=3e-4,atol=2e-5)
        torch.testing.assert_close(full,d,rtol=3e-4,atol=2e-5)
        changes += int((q.argmin(1)!=d.argmin(1)).item())
    raw = []
    for i,b in enumerate(tests):
        for name in rng.permutation(METHODS):
            fn = funcs[name]
            sync()
            start = perf_counter_ns()
            pred = fn(b).argmin(1)
            sync()
            elapsed = (perf_counter_ns()-start)/1e6
            if i>=WARM:
                raw.append(dict(protocol=p,seed=seed,index=indices[i],method=name,ms=elapsed))
            del pred
    row = dict(protocol=p,seed=seed,n=N,changes=changes,zero_mu=acc,
               device=torch.cuda.get_device_name() if x.is_cuda else "cpu",torch=str(torch.__version__))
    for name in METHODS:
        vals = [a["ms"] for a in raw if a["method"]==name]
        row[name],row[name+"_p95"] = np.percentile(vals,[50,95])
    row["vector_x"] = row["batched"]/row["affine"]
    return row, raw


def main():
    torch.set_float32_matmul_precision("highest")
    OUT.mkdir(parents=True,exist_ok=True)
    table = read_summary()
    rows,raw = [],[]
    for p in TASKS:
        for s in SEEDS:
            r,samples = evaluate(p,s,table[p,s])
            rows.append(r)
            raw.extend(samples)
            write("pku_latency.csv",rows)
            write("pku_requests.csv",raw)
            print(p,s,"done",flush=True)
    print("PKU warm batch=1, ms | median across seed medians | speed vs batched | median of per-seed p95")
    print("protocol",*METHODS,"vector_x batched_p95 affine_p95")
    for p in TASKS:
        keys = METHODS+("vector_x","batched_p95","affine_p95")
        print(p,*(f"{np.median([r[k] for r in rows if r['protocol']==p]):.4f}" for k in keys))
    print(rows[0]["device"],"direct0 vs affine changes",sum(r["changes"] for r in rows),"/",len(rows)*N)
    print(OUT/"by_split.csv",OUT/"pku_latency.csv")


if __name__=="__main__":
    main()
