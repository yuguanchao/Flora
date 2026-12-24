#!/usr/bin/env python3
"""Three-expert competence-lattice diagnostic (seed-1 exploration).

Experts:
  full  : all 12 unseen ZSL classes
  upper : competence-filtered upper-body expert
  arm   : competence-filtered missing-one-arm expert (random left/right)

For each sample, take full's predicted top-1 c1 and top-2 c2.  An auxiliary
expert is *qualified* for the pair only if both c1 and c2 are in that expert's
candidate classes.  On a qualified pair we compare only these two classes with
the expert's errors and compute a scale-free relative margin:

    m = |err(a)-err(b)| / (err(a)+err(b)).

This first diagnostic deliberately does NOT call raw margins "calibrated":
it prints coverage, pair accuracy, and exploratory sweeps over the full
uncertainty threshold.  Any promising threshold must be fixed and checked on
fresh seeds before it is treated as a result.
"""

import argparse
import json
import os

import numpy as np


def _load(path):
    d = np.load(path, allow_pickle=False)
    for key in ("error", "classes"):
        if key not in d.files:
            raise KeyError("{}: missing '{}'".format(path, key))
    return d


def _true_raw(d):
    if "label_class" in d.files:
        return np.asarray(d["label_class"], dtype=np.int64)
    cls = np.asarray(d["classes"], dtype=np.int64)
    if "label" in d.files:
        return cls[np.asarray(d["label"], dtype=np.int64)]
    raise KeyError("no label_class or label")


def _margin_pair(err, cls, c1_raw, c2_raw):
    """Per-sample error and sign for c1/c2 from an expert that covers both."""
    n = len(c1_raw)
    col = {int(c): j for j, c in enumerate(cls.tolist())}
    idx = np.arange(n)
    e1 = np.full(n, np.nan)
    e2 = np.full(n, np.nan)
    ok = np.asarray([int(a) in col and int(b) in col for a, b in zip(c1_raw.tolist(), c2_raw.tolist())])
    if ok.any():
        e1[ok] = err[ok, [col[int(c)] for c in c1_raw[ok].tolist()]]
        e2[ok] = err[ok, [col[int(c)] for c in c2_raw[ok].tolist()]]
    eps = 1e-12
    margin = np.full(n, np.nan)
    margin[ok] = np.abs(e1[ok] - e2[ok]) / (e1[ok] + e2[ok] + eps)
    pref_is_c2 = np.zeros(n, dtype=bool)
    pref_is_c2[ok] = e2[ok] < e1[ok]
    return ok, margin, pref_is_c2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", required=True)
    parser.add_argument("--upper", required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--taus", nargs="+", type=float,
                        default=[0.001, 0.004, 0.005, 0.008, 0.010, 0.014, 0.020, 0.050, 0.100, 0.200, 0.300, 1.0])
    parser.add_argument("--json", default=None)
    args = parser.parse_args()

    f, up, arm = _load(args.full), _load(args.upper), _load(args.arm)
    f_err = np.asarray(f["error"], dtype=np.float64)
    u_err = np.asarray(up["error"], dtype=np.float64)
    a_err = np.asarray(arm["error"], dtype=np.float64)
    f_cls = np.asarray(f["classes"], dtype=np.int64)
    u_cls = np.asarray(up["classes"], dtype=np.int64)
    a_cls = np.asarray(arm["classes"], dtype=np.int64)
    n = len(f_err)
    if not (u_err.shape[0] == a_err.shape[0] == n):
        raise ValueError("all three experts must score all N test samples")
    if f_err.shape[1] != len(f_cls) or u_err.shape[1] != len(u_cls) or a_err.shape[1] != len(a_cls):
        raise ValueError("error columns do not match classes")
    if set(u_cls.tolist()) & set(a_cls.tolist()):
        raise ValueError("upper and arm class sets should be disjoint for this partition")
    true_raw = _true_raw(f)
    for other, name in ((up, "upper"), (arm, "arm")):
        if "label_class" in other.files and not np.array_equal(_true_raw(other), true_raw):
            raise ValueError("label_class mismatch for " + name)

    # Full top-1 / top-2 pair.
    order = np.argsort(f_err, axis=1, kind="stable")
    c1_col, c2_col = order[:, 0], order[:, 1]
    c1, c2 = f_cls[c1_col], f_cls[c2_col]
    e1f = f_err[np.arange(n), c1_col]
    e2f = f_err[np.arange(n), c2_col]
    m_f = (e2f - e1f) / (e2f + e1f + 1e-12)
    full_pred = c1
    full_correct = full_pred == true_raw

    aux = {}
    for name, err, cls in (("upper", u_err, u_cls), ("arm", a_err, a_cls)):
        ok, margin, pref_c2 = _margin_pair(err, cls, c1, c2)
        pref = np.where(pref_c2, c2, c1)  # only meaningful where ok
        keys = [int(c) for c in cls.tolist()]
        true_in = np.isin(true_raw, cls)
        # Standalone diagnostic only: argmin over own candidates on own eligible true samples.
        pred_raw = cls[err.argmin(axis=1)]
        standalone = float((pred_raw[true_in] == true_raw[true_in]).mean() * 100.0) if true_in.any() else 0.0
        # Always-apply-expert on its qualified pair subset (vs full top1 on same subset).
        fix = ok & (~full_correct) & (pref == true_raw)
        brk = ok & full_correct & (pref != true_raw)
        changed = ok & pref_c2
        acc_if_always = float((np.where(ok, pref, full_pred) == true_raw).mean() * 100.0)
        aux[name] = {
            "classes": keys,
            "qualified": ok,
            "margin": margin,
            "pref_c2": pref_c2,
            "pref": pref,
            "true_in": true_in,
            "summary": {
                "standalone_acc_on_true_in_classes": standalone,
                "true_in_class_samples": int(true_in.sum()),
                "qualified_pairs": int(ok.sum()),
                "upper_pref_c2_among_qualified": int((ok & pref_c2).sum()),
                "fixes_if_always": int(fix.sum()),
                "breaks_if_always": int(brk.sum()),
                "acc_if_always_on_qualified_subset": float(
                    (pref[ok] == true_raw[ok]).mean() * 100.0) if ok.any() else 0.0,
                "full_acc_on_qualified_subset": float(
                    full_correct[ok].mean() * 100.0) if ok.any() else 0.0,
            },
        }

    report = {
        "warning": "exploratory seed-1 diagnostic; thresholds swept on test; calibrate/freeze on validation/new seeds before claims",
        "n": int(n),
        "full_acc": float(full_correct.mean() * 100.0),
        "full_top2_recall": float(((c1 == true_raw) | (c2 == true_raw)).mean() * 100.0),
        "experts": {k: v["summary"] for k, v in aux.items()},
        "sweep": [],
    }

    print("N={}  full_acc={:.2f}%  full_top2_recall={:.2f}%".format(
        n, report["full_acc"], report["full_top2_recall"]))
    for name, d in aux.items():
        s = d["summary"]
        print("\n[{}] classes={}  standalone(own true-class subset: {} samples)={:.2f}%".format(
            name, d["classes"], s["true_in_class_samples"], s["standalone_acc_on_true_in_classes"]))
        print("  qualified full-top2 pairs={}  (full acc on these={:.2f}%, expert pair pick acc={:.2f}%)".format(
            s["qualified_pairs"], s["full_acc_on_qualified_subset"], s["acc_if_always_on_qualified_subset"]))
        print("  if always use its pair preference on qualified pairs: fixes={} breaks={} net={:+d}".format(
            s["fixes_if_always"], s["breaks_if_always"], s["fixes_if_always"] - s["breaks_if_always"]))

    print("\nEXPLORATORY rule: when full relative margin <= tau, choose among experts whose competence")
    print("covers both full-top1 and full-top2, the one with the largest relative margin on that pair.")
    print("(raw relative margin, not yet accuracy-calibrated; threshold sweep is for signal finding only)\n")
    print("tau   | routed upper/arm/none | changed | rerank_acc | net_vs_full")
    print("-------+------------------------+---------+------------+-----------")
    for tau in args.taus:
        pred = full_pred.copy()
        routed = np.full(n, -1, dtype=np.int8)  # 0 upper, 1 arm, -1 none
        for i in range(n):
            if m_f[i] > tau:
                continue
            candidates = []
            for j, name in enumerate(("upper", "arm")):
                d = aux[name]
                if d["qualified"][i]:
                    candidates.append((d["margin"][i], j))
            if not candidates:
                continue
            candidates.sort(reverse=True)
            _, j = candidates[0]
            name = "upper" if j == 0 else "arm"
            routed[i] = j
            pred[i] = aux[name]["pref"][i]
        acc = float((pred == true_raw).mean() * 100.0)
        net = int((pred == true_raw).sum() - full_correct.sum())
        counts = [int((routed == 0).sum()), int((routed == 1).sum()), int((routed == -1).sum())]
        row = {"tau": float(tau), "routed_upper": counts[0], "routed_arm": counts[1],
               "routed_fallback_full": counts[2], "changed_predictions": int((pred != full_pred).sum()),
               "rerank_acc": acc, "net_vs_full": net}
        report["sweep"].append(row)
        print("{:6.3f} | {:6d}/{:4d}/{:11d} | {:7d} | {:9.2f}% | {:+9d}".format(
            tau, counts[0], counts[1], counts[2], row["changed_predictions"], acc, net))

    print("\nInterpretation: a positive net_vs_full at tiny tau is only a lead. Do not select tau on this")
    print("same test score and call it confirmed. Calibrate the margins first and validate on held-out folds/seeds.")
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
        print("Saved report:", args.json)


if __name__ == "__main__":
    main()
