"""Fixed final-step ZSL on three PKU-MMD I SA-DVAE splits. Invoke from Flora root."""
import csv, gc, logging, sys
from pathlib import Path
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path.cwd()))
import options
from trainer import Trainer
from utils import utils

OUT = Path("output/zero_pku")
SPLITS, SEEDS = (1,2,3), (1,2,3)
STEP = 1200
KEYS = ("mid","early","R0","RR","RF","FF","Guard")


def setup(split,seed):
    cfg = Path(f"configs/sadave_random_split/pku51_xsub_unseen5_split{split}.yaml")
    folder = OUT / f"split{split}_seed{seed}"
    parser = options.get_args_parser()
    parser.set_defaults(**yaml.safe_load(cfg.read_text(encoding="utf8")))
    a = parser.parse_args(["--config",str(cfg),"--out-dir",str(folder),"--seed",str(seed)])
    if (a.task_name!=f"pku51_xsub_seen46_unseen5_sadave_split{split}" or a.setting!="ZSL"
        or a.low_shot or not a.use_features or a.val_classes or a.step_ratio!=.5
        or a.total_iter!=STEP or STEP%a.eval_iter or a.ccf or a.cda or a.recon!="r0"):
        raise ValueError(f"Check {cfg}")
    return a


def preflight(a):
    path = Path(a.data_path)
    for parent in (Path("."), Path("pretrain_skeleton"), Path("../Flora/pretrain_skeleton"),
                   Path("../Flora")):
        if (parent/path).is_file():
            a.data_path = str((parent/path).resolve())
            break
    else:
        raise FileNotFoundError(f"Missing {path}. No training started.")
    _,ids,seen,*_ = utils.task_definition(a.task_name)
    with np.load(a.data_path) as d:
        for prefix,classes in (("train",seen),("zsl",ids)):
            x,y = d[prefix+"_data"],d[prefix+"_label"].reshape(-1)
            if x.shape!=(len(y),a.ske_dim) or set(y)!=set(classes) or not np.isfinite(x).all():
                raise ValueError(f"Check {prefix} features and labels in {a.data_path}: {x.shape} {np.unique(y)}")
    print("Checked",a.data_path,"unseen",ids,flush=True)


def mu(enc,x):
    return enc.proj_mu(enc.backbone(x))


def banks(m,text):
    h = mu(m.semantic_encoder,text)
    p = (1-m.sigma_min/m.sigma_max)*h + m.velocity_predictor(h,h.new_zeros(len(h)))
    r,f = h.mean(1),p.mean(1)
    d = torch.cdist(r,r)
    d.fill_diagonal_(float("inf"))
    delta = f-r
    alpha = (.5*d.min(1).values/delta.norm(dim=1).clamp_min(1e-30)).clamp(max=1)
    g = r + alpha[:,None]*delta
    var = (p-f[:,None]).square().mean((1,2))
    return {"R0":(r,r.square().mean(1)), "RR":(r,h.square().mean((1,2))),
            "RF":(r,r.square().mean(1)+var), "FF":(f,p.square().mean((1,2))),
            "Guard":(g,g.square().mean(1)+var)}, h


class PKU(Trainer):
    def load_data(self):
        # Same PKU training and ZSL feeders. GZSL is not used.
        feeder = utils.import_class(self.args.feeder)
        self.data_loader = {}
        for mode,size in (("train",self.args.train_batch_size),("test_zsl",self.args.test_batch_size)):
            self.data_loader[mode] = utils.load_data(feeder,self.args,self.unseen_classes,
                utils.init_seed,size,split_type=mode,use_features=True,low_shot=False)
        self.train_loader_iter = utils.cycle(self.data_loader["train"])
        self.zsl_loader = self.data_loader["test_zsl"]

    @torch.no_grad()
    def test_zsl(self,step):
        m = self.mapping_model.eval()
        final = step==STEP
        ids = self.unseen_classes
        text = self.attuned_semantics
        if final:
            entries,h = banks(m,text[ids])
            rows,labels = [],[]
            err,changes = 0.,0
        # Preserve Flora's evaluation schedule and draws. No intermediate model selection.
        for b,y,*_ in self.zsl_loader:
            b = b.cuda().float()
            v = m.predict_zsl(b,ids,text,None,path_times=(.5,.1) if final else ())
            if not final:
                continue
            res = dict(zip(("mid","early"),v["path_mse"]))
            u = mu(m.motion_encoder,b)
            for key,(c,bias) in entries.items():
                res[key] = bias-(2/u.size(1))*(u@c.T)
            # Independent direct deterministic t=0 scoring for each query.
            source = h[None].expand(len(u),-1,-1,-1).flatten(0,1)
            dest = u[:,None,None,:].expand(-1,len(ids),h.size(1),-1).flatten(0,1)
            ts = source.new_zeros(len(source))
            pred = m.velocity_predictor(m.psi(ts,source,dest),ts)
            direct = (pred-m.Dt_psi(ts,source,dest)).square().mean((1,2)).reshape(len(u),len(ids))
            full = res["FF"]+u.square().mean(1,keepdim=True)
            torch.testing.assert_close(full,direct,rtol=3e-4,atol=2e-5)
            changes += int((res["FF"].argmin(1)!=direct.argmin(1)).sum())
            err = max(err,(full-direct).abs().max().item())
            rows.append(torch.stack([res[k] for k in KEYS]).cpu().numpy())
            labels.append(y.reshape(-1).cpu().numpy())
        if final:
            self.result = dict(scores=np.concatenate(rows,axis=1),labels=np.concatenate(labels),
                               classes=ids,changes=changes,max_error=err)
        m.train()

    def print_best_accuracy(self):
        pass


def train(a,folder):
    folder.mkdir(parents=True,exist_ok=True)
    utils.init_seed(a.seed)
    tr = PKU(a)
    tr.train()
    m = tr.mapping_model
    ck = dict(args=vars(a),step=STEP,classes=tr.unseen_classes,seen=tr.seen_classes,
              fused=tr.attuned_semantics.cpu(),raw_text=m.class_embeddings.cpu(),
              weights={k:getattr(m,k).state_dict() for k in ("motion_encoder","semantic_encoder","velocity_predictor")})
    torch.save(ck,folder/"pending.pt")
    (folder/"pending.pt").replace(folder/"final.pt")
    if not np.isfinite(tr.result["scores"]).all():
        raise ValueError("Nonfinite final scores")
    np.savez_compressed(folder/"pending.npz",task=a.task_name,seed=a.seed,step=STEP,
                        keys=KEYS,**tr.result)
    (folder/"pending.npz").replace(folder/"scores.npz")


def one(split,a):
    folder = Path(a.out_dir)
    path = folder/"scores.npz"
    if not path.exists():
        log = logging.getLogger("Exp")
        before = set(log.handlers)
        try:
            train(a,folder)
        finally:
            for handler in set(log.handlers)-before:
                log.removeHandler(handler)
                handler.close()
        gc.collect()
        torch.cuda.empty_cache()
    with np.load(path) as z:
        y,ids,s = z["labels"],z["classes"],z["scores"]
        if (str(z["task"])!=a.task_name or int(z["seed"])!=a.seed or int(z["step"])!=STEP
            or list(z["keys"])!=list(KEYS) or list(ids)!=utils.task_definition(a.task_name)[1]
            or set(y)!=set(ids) or s.shape!=(len(KEYS),len(y),len(ids)) or not np.isfinite(s).all()
            or not (folder/"final.pt").exists()):
            raise ValueError(f"Invalid cache: {path}")
        row = dict(split=split,seed=a.seed,step=STEP,n=len(y),changes=int(z["changes"]),max_error=float(z["max_error"]))
        for k,e in zip(KEYS,s):
            right = ids[e.argmin(1)]==y
            row[k] = 100*right.mean()
            row[k+"_macro"] = 100*np.mean([right[y==c].mean() for c in ids])
    for k in ("mid","early","RF","Guard"):
        row["vs_"+k] = row["FF"]-row[k]
    return row


def main():
    todo = {(s,j):setup(s,j) for s in SPLITS for j in SEEDS}
    for s in SPLITS:
        missing = [a for (i,_),a in todo.items() if i==s and not (Path(a.out_dir)/"scores.npz").exists()]
        if missing:
            preflight(missing[0])
            for a in missing:
                a.data_path = missing[0].data_path
            if not torch.cuda.is_available():
                raise RuntimeError("Training requires CUDA")
            if not Path(a.clip_checkpoint_path).is_dir():
                raise FileNotFoundError(a.clip_checkpoint_path)
    rows = []
    for (s,j),a in todo.items():
        print("PKU split",s,"seed",j,flush=True)
        row = one(s,a)
        rows.append(row)
        with (OUT/"summary.tmp").open("w",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(row))
            writer.writeheader()
            writer.writerows(rows)
        (OUT/"summary.tmp").replace(OUT/"summary.csv")
    print("PKU-MMD I | fixed final step",STEP,"| FF primary | accuracy (%) & paired changes (pp)")
    cols = KEYS+("vs_mid","vs_early","vs_RF","vs_Guard","FF_macro")
    print("split",*cols,"wins/early")
    for group in (*SPLITS,"all"):
        subset = [r for r in rows if group in (r["split"],"all")]
        print(group,*(f"{np.mean([r[k] for r in subset]):.3f}" for k in cols),
              f"{sum(r['vs_early']>0 for r in subset)}/{len(subset)}")
    print("FF vs direct changes",sum(r["changes"] for r in rows),"/",sum(r["n"] for r in rows),
          "max error",max(r["max_error"] for r in rows))
    print(OUT/"summary.csv")


if __name__=="__main__":
    main()
