"""Fixed SynSE attribution only. No training, selection or tuning."""
import csv, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))
from models.fm import MappingNet
from utils.utils import task_definition

ROOT = Path("output")
DEST = ROOT / "zero_factors"
TASKS = ("48_12","55_5","110_10","96_24")
SEEDS = (1,2,3)
STEP = 1200
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
KEYS = ("R0","F0","RR","FR","RF","FF")
ANCHORS = {"RR":"raw_mu","F0":"centroid","FF":"zero_mu"}


def write(name, rows):
    path = DEST/name
    tmp = path.with_suffix(".tmp")
    with tmp.open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def mu(enc,x):
    return enc.proj_mu(enc.backbone(x))


def scores(u,h,p):
    # Full token distance minus the query-only squared norm, per dimension.
    # R = semantic mean tokens before flow. F = flow-transformed tokens.
    tokens = {"R":h, "F":p}
    center = {k:t.mean(1).T.contiguous() for k,t in tokens.items()}
    energy = {k:t.square().mean((1,2)) for k,t in tokens.items()}
    norm = {k:w.square().mean(0) for k,w in center.items()}
    spread = {k:energy[k]-norm[k] for k in tokens}
    dot = {k:(2/u.size(1))*(u@w) for k,w in center.items()}
    result = {}
    for key in KEYS:
        a,b = key
        bias = energy[a] if a==b else (norm[a] if b=="0" else norm[a]+spread[b])
        result[key] = (bias-dot[a]).cpu().numpy()
    return result,spread


def effects(acc):
    center = ((acc["FR"]-acc["RR"])+(acc["FF"]-acc["RF"]))/2
    spread = ((acc["RF"]-acc["RR"])+(acc["FF"]-acc["FR"]))/2
    gain = acc["FF"]-acc["RR"]
    np.testing.assert_allclose(center+spread,gain,atol=1e-9)
    return dict(net=gain,center=center,spread=spread,center_only=acc["F0"]-acc["R0"],
                interaction=acc["FF"]-acc["FR"]-acc["RF"]+acc["RR"])


@torch.inference_mode()
def run(task,seed,old):
    folder = ROOT/"time_pair_synse"/task/f"seed{seed}"
    ck = torch.load(folder/"final.pt",map_location="cpu",weights_only=True)
    a = SimpleNamespace(**ck["args"])
    n,k = map(int,task.split("_"))
    name = f"ntu{n+k}_xsub_seen{n}_unseen{k}"
    _,ids,seen,*_ = task_definition(name)
    if (a.task_name!=name or a.seed!=seed or a.total_iter!=STEP or ck["step"]!=STEP or
        int(old["step"])!=STEP or a.setting!="ZSL" or a.val_classes or a.low_shot or
        not a.use_features or list(ck["classes"])!=ids or set(ck["seen"])!=set(seen)):
        raise ValueError(f"Snapshot mismatch {folder}")
    with np.load(a.data_path) as d:
        x = torch.as_tensor(d["zsl_data"],device=DEVICE,dtype=torch.float32)
        y = d["zsl_label"].reshape(-1)
    with np.load(folder/"time_pair.npz") as c:
        if (set(y)!=set(ids) or len(y)!=int(old["n"]) or x.shape!=(len(y),a.ske_dim)
                or not np.array_equal(y,c["labels"]) or not np.array_equal(ids,c["classes"])):
            raise ValueError(f"Feature mismatch {folder}")
    m = MappingNet(a,raw_text=ck["raw_text"])
    for key in ("motion_encoder","semantic_encoder","velocity_predictor"):
        getattr(m,key).load_state_dict(ck["weights"][key])
    m.to(DEVICE).eval()
    text = ck["fused"].to(DEVICE)[ids]
    h = mu(m.semantic_encoder,text)
    p = (1-m.sigma_min/m.sigma_max)*h + m.velocity_predictor(h,h.new_zeros(k))
    u = torch.cat([mu(m.motion_encoder,b) for b in x.split(a.test_batch_size)])
    e,spread = scores(u,h,p)
    if not all(np.isfinite(v).all() for v in e.values()):
        raise ValueError("Non-finite energy")
    pred = {key:np.asarray(ids)[v.argmin(1)] for key,v in e.items()}
    acc = {key:100*(v==y).mean() for key,v in pred.items()}
    for key,method in ANCHORS.items():
        if abs(acc[key]-float(old[method]))>1e-5:
            raise ValueError(f"{folder} {method} mismatch: {acc[key]} vs {old[method]}")
    classes = []
    for j,c in enumerate(ids):
        mask = y==c
        recall = {key:100*(v[mask]==c).mean() for key,v in pred.items()}
        classes.append(dict(task=task,seed=seed,class_id=c,n=int(mask.sum()),
                            var_R=float(spread["R"][j]),var_F=float(spread["F"][j]),
                            **recall,**effects(recall)))
    macro = {key:np.mean([r[key] for r in classes]) for key in KEYS}
    row = dict(task=task,seed=seed,**acc,**effects(acc))
    row.update({"macro_"+k:v for k,v in {**macro,**effects(macro)}.items()})
    return row,classes


def main():
    torch.set_float32_matmul_precision("highest")
    with (ROOT/"zero_flow_synse"/"summary.csv").open(newline="") as f:
        records = list(csv.DictReader(f))
    old = {(r["protocol"],int(r["seed"])):r for r in records}
    if len(records)!=len(old) or set(old)!={(p,s) for p in TASKS for s in SEEDS}:
        raise ValueError("Need complete zero_flow_synse results")
    DEST.mkdir(parents=True,exist_ok=True)
    rows,classes = [],[]
    print("First letter = center, second = variance. R before flow, F after flow, 0 none.")
    print("task seed",*KEYS,"| net center spread center_only interaction (pp)")
    cols = KEYS+("net","center","spread","center_only","interaction")
    for task in TASKS:
        group=[]
        for seed in SEEDS:
            row,c = run(task,seed,old[task,seed])
            rows.append(row)
            group.append(row)
            classes.extend(c)
            print(task,seed,*(f"{row[k]:.3f}" for k in cols),flush=True)
        print(task,"avg",*(f"{np.mean([r[k] for r in group]):.3f}" for k in cols),flush=True)
    write("summary.csv",rows)
    write("classes.csv",classes)
    print("RR / F0 / FF matched prior results for all runs.",DEST)


if __name__=="__main__":
    main()
