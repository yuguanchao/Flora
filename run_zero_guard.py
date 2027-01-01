"""Exploratory 40/8 proxy check. Run from Flora root, no training or official ZSL data."""
import csv, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))
from run_bias import restore_proxy

ROOT = Path("output")
OUT = ROOT / "zero_guard48"
GROUPS = ((42,43,44),(45,46,47))
SEEDS = (1,2,3)
METHODS = ("R0","RR","RF","FF","Half","Matched","Guard")


def mu(enc,x):
    return enc.proj_mu(enc.backbone(x))


def limit(r,f):
    # A closed ball of half the nearest original inter-center distance
    # is contained in the original center's closed Voronoi region.
    delta = f-r
    length = delta.norm(dim=1)
    dist = torch.cdist(r,r)
    dist.fill_diagonal_(float("inf"))
    radius = dist.min(dim=1).values/2
    ratio = torch.where(length>0, radius/length.clamp_min(1e-30),torch.ones_like(length))
    alpha = ratio.clamp(0,1)
    total = length.sum()
    beta = torch.where(total>0,(alpha*length).sum()/total.clamp_min(1e-30),total.new_tensor(1.))
    g = r + alpha[:,None]*delta
    m = r + beta*delta
    if ((g-r).norm(dim=1)>radius+1e-5).any():
        raise ValueError("Radius bound failed")
    torch.testing.assert_close((g-r).norm(dim=1).mean(),(m-r).norm(dim=1).mean(),
                               rtol=1e-4,atol=1e-6)
    return g,m,alpha,beta,radius,length


def make_banks(h,p):
    r,f = h.mean(1),p.mean(1)
    var_f = (p-f[:,None]).square().mean((1,2))
    g,m,alpha,beta,radius,length = limit(r,f)
    banks = {"R0":(r,r.square().mean(1)), "RR":(r,h.square().mean((1,2))),
             "FF":(f,p.square().mean((1,2)))}
    for name,center in (("RF",r),("Half",(r+f)/2),("Matched",m),("Guard",g)):
        banks[name] = center,center.square().mean(1)+var_f
    return banks,alpha,beta,radius,length


@torch.inference_mode()
def evaluate(split,seed):
    folder = ROOT/"graph48"/f"split{split}_seed{seed}_shared"
    with np.load(folder/"d0/diagnostics.npz") as d:
        if (int(d["split"]),int(d["seed"])) != (split,seed):
            raise ValueError(f"Wrong split or seed: {folder}")
        model,fused,seen,_ = restore_proxy(folder,d,SimpleNamespace(device=None))
        ids = d["classes"]
        if len(ids)!=8 or len(seen)!=40 or set(ids)&set(seen):
            raise ValueError("Expected 40/8 proxy classes")
        # All parameters and scores are fixed without proxy query labels.
        h = mu(model.semantic_encoder,fused[ids.tolist()])
        p = (1-model.sigma_min/model.sigma_max)*h + model.velocity_predictor(h,h.new_zeros(len(ids)))
        banks,alpha,beta,radius,length = make_banks(h,p)
        with np.load(model.args.data_path) as z:
            labels = z["train_label"].reshape(-1)
            keep = np.isin(labels,ids)
            data = z["train_data"][keep]
            y = labels[keep]
        if not np.array_equal(y,d["labels"].reshape(-1)) or set(y)!=set(ids):
            raise ValueError("Proxy query order mismatch")
        centers = np.stack([data[y==c].mean(0) for c in ids])
        np.testing.assert_allclose(centers,d["centers"],rtol=1e-5,atol=1e-6)
    x = torch.as_tensor(data,device=h.device,dtype=torch.float32)
    u = torch.cat([mu(model.motion_encoder,b) for b in x.split(model.args.test_batch_size)])
    row = dict(split=split,seed=seed,clipped=int((alpha<1).sum()),mean_alpha=alpha.mean().item(),
               beta=beta.item(),move=length.mean().item(),limited_move=(alpha*length).mean().item())
    detail = [dict(split=split,seed=seed,class_id=c,alpha=alpha[i].item(),
                   radius=radius[i].item(),shift=length[i].item()) for i,c in enumerate(ids)]
    for k in METHODS:
        center,bias = banks[k]
        e = bias-(2/u.size(1))*(u@center.T)
        if not torch.isfinite(e).all():
            raise ValueError(f"Invalid scores {k}")
        pred = ids[e.argmin(1).cpu().numpy()]
        row[k] = 100*(pred==y).mean()
        for i,c in enumerate(ids):
            detail[i][k] = 100*(pred[y==c]==c).mean()
        row[k+"_macro"] = np.mean([r[k] for r in detail])
    return row,detail


def save(name,values):
    path = OUT/name
    tmp = path.with_suffix(".tmp")
    with tmp.open("w",newline="") as fp:
        writer = csv.DictWriter(fp,fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)
    tmp.replace(path)


def report(group,rows):
    def col(k):
        return np.array([r[k] for r in rows])
    print("Exploratory splits",*group,"| acc % | clipped classes out of 8")
    print("split",*METHODS,"clipped beta")
    for i in (*group,"avg"):
        subset = [r for r in rows if i in (r["split"],"avg")]
        print(i,*(f"{np.mean([r[k] for r in subset]):.3f}" for k in METHODS+("clipped","beta")))
    for k in ("RF","FF","Half","Matched"):
        d = col("Guard")-col(k)
        print("Guard vs",k,f"{d.mean():+.3f} pp; W/T/L {(d>0).sum()}/{(d==0).sum()}/{(d<0).sum()}; splits",
              *(f"{v:+.3f}" for v in d.reshape(len(group),len(SEEDS)).mean(1)))
    print("RF vs R0 / RR",*(f"{(col('RF')-col(k)).mean():+.3f}" for k in ("R0","RR")),flush=True)


def main():
    torch.set_float32_matmul_precision("highest")
    OUT.mkdir(parents=True,exist_ok=True)
    allrows,classes = [],[]
    for group in GROUPS:
        rows = []
        for split in group:
            for seed in SEEDS:
                row,details = evaluate(split,seed)
                rows.append(row)
                classes.extend(details)
        allrows.extend(rows)
        report(group,rows)
        save("summary.csv",allrows)
        save("classes.csv",classes)
    print(OUT/"summary.csv")


if __name__=="__main__":
    main()
