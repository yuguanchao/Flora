"""Run from the Flora repository root using python - or python probe_zero_flow.py."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch
from run_bias import restore_proxy
base = Path("output/graph48")
cache = Path("output/time48/development")
files = [cache / f"split{i}_seed{j}.npz" for i in (42,43,44) for j in (1,2,3)]
rows = []
print("development       t=.5   t=.1   raw_mu   .1_mu   .0_mu")
with torch.inference_mode():
    for f in files:
        folder = base / (f.stem + "_shared")
        with np.load(folder/"d0/diagnostics.npz") as d, np.load(f) as c:
            m, a, *_ = restore_proxy(folder, d, SimpleNamespace(device=None))
            ids, y = c["ids"], c["labels"]
            with np.load(str(c["features"])) as z:
                lab = z["train_label"].reshape(-1)
                keep = np.isin(lab, ids)
                assert np.array_equal(lab[keep], y) and np.array_equal(ids,d["classes"])
                x = torch.as_tensor(z["train_data"][keep], device=a.device).float()
            u = m.motion_encoder(x[:,None])[1][:,0]
            h = m.semantic_encoder(a[ids.tolist()])[1]
            p = (1-m.sigma_min/m.sigma_max)*h + m.velocity_predictor(h,h.new_zeros(len(ids)))
            def score(v):
                return (v.square().mean((1,2)) - 2*(u @ v.mean(1).T)/u.size(1)).cpu().numpy()
            def flow(t, batch):
                s = batch[:,None].expand(-1,h.size(1),-1)
                time = batch.new_full((len(batch),),t)
                def mse(v):
                    b = v.expand_as(s)
                    return (m.velocity_predictor(m.psi(time,b,s),time)-m.Dt_psi(time,b,s)).square().mean((1,2))
                return torch.stack([mse(v) for v in h],1).cpu().numpy()
            # Adding back the sample norm gives the full per-candidate MSE.
            direct = flow(0.,u[:16])
            cached = score(p)[:16] + u[:16].square().mean(1,keepdim=True).cpu().numpy()
            np.testing.assert_allclose(cached,direct,rtol=2e-4,atol=1e-5)
            early = np.concatenate([flow(.1,b) for b in u.split(min(m.args.test_batch_size,128))])
            e = [c["query"][list(c["times"]).index(t)] for t in (.5,.1)] + [score(h),early,score(p)]
            assert all(np.isfinite(b).all() for b in e)
            rows.append([100*(ids[b.argmin(1)]==y).mean() for b in e])
            print(f.stem, *(f"{a:7.3f}" for a in rows[-1]), flush=True)
print("mean         ", *(f"{a:7.3f}" for a in np.mean(rows,axis=0)))
for title,i,j in [("sampling removal",3,1),("time only at means",4,3),("flow vs raw",4,2),("cached vs .1",4,1)]:
    diff = np.array(rows)[:,i] - np.array(rows)[:,j]
    print(title, f"{diff.mean():+.3f} pp, wins {(diff>0).sum()}/9, per split", *(f"{v:+.3f}" for v in diff.reshape(3,3).mean(1)))
