#!/usr/bin/env python3
"""Exploratory diagnostic for confidence-triggered expert arbitration.

This is NOT the primary top1_gate in evaluate_rerank.py.  Here the expert is
consulted only when the full expert is uncertain between its top-1 and top-2
classes, and only when both classes are in the expert's competent set.

Rule (pairwise, no change to top-k):
  c1, c2 = full error top-1 and top-2 raw class ids
  margin_full  = (err_full(c2) - err_full(c1)) / (err_full(c2) + err_full(c1))
  margin_upper = (err_upper(c1) - err_upper(c2)) / (err_upper(c1) + err_upper(c2))

  Arbitrate to c2 when ALL of these hold:
    (1) c1 and c2 are both expert-competent classes
    (2) margin_full <= tau                         (full is uncertain)
    (3) err_upper(c2) < err_upper(c1)              (expert prefers c2)
    (4) margin_upper > margin_full                 (expert separates them more)

Why relative margins: raw MSE scales of the two independently trained experts
are not comparable; normalize each gap by the sum of the pair's two errors.

The threshold sweep below is exploratory on the test set.  Picking its best
value and reporting it as a confirmatory result would be test-set tuning.
Any promising tau must be fixed on validation data / fresh seeds before being
reported as the final method.
"""

import argparse
import json
import os

import numpy as np


def _load(path):
    data = np.load(path, allow_pickle=False)
    for key in ("error", "classes"):
        if key not in data.files:
            raise KeyError("{} is missing '{}'".format(path, key))
    return data


def _true_raw(data):
    if "label_class" in data.files:
        return np.asarray(data["label_class"], dtype=np.int64)
    return np.asarray(data["classes"], dtype=np.int64)[np.asarray(data["label"], dtype=np.int64)]


def _acc(pred, true):
    return float((pred == true).mean() * 100.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", required=True)
    parser.add_argument("--expert", required=True)
    parser.add_argument("--json", default=None)
    parser.add_argument("--fixed-tau", type=float, default=0.005,
                        help="tau frozen from seed-1 exploration for prospective multi-seed checks")
    args = parser.parse_args()

    full = _load(args.full)
    expert = _load(args.expert)
    f_err = np.asarray(full["error"], dtype=np.float64)
    e_err = np.asarray(expert["error"], dtype=np.float64)
    f_cls = np.asarray(full["classes"], dtype=np.int64)
    e_cls = np.asarray(expert["classes"], dtype=np.int64)
    if f_err.shape[0] != e_err.shape[0]:
        raise ValueError("full and expert must score the same ALL-test rows (got {} vs {})".format(
            f_err.shape[0], e_err.shape[0]))
    if f_err.shape[0] < 2:
        raise ValueError("need at least two candidates")
    if f_err.shape[1] != len(f_cls) or e_err.shape[1] != len(e_cls):
        raise ValueError("error shape does not match classes")
    true_raw = _true_raw(full)
    if len(true_raw) != f_err.shape[0]:
        raise ValueError("label_class length mismatch")
    if (f_cls != np.unique(f_cls)).any() or (e_cls != np.unique(e_cls)).any():
        raise ValueError("classes must be unique")
    e_col = {int(c): j for j, c in enumerate(e_cls.tolist())}
    if not set(e_cls.tolist()).issubset(set(f_cls.tolist())):
        raise ValueError("expert classes are not a subset of full classes")

    f_order = np.argsort(f_err, axis=1, kind="stable")
    top1_col, top2_col = f_order[:, 0], f_order[:, 1]
    top1_raw, top2_raw = f_cls[top1_col], f_cls[top2_col]
    err1 = f_err[np.arange(len(f_err)), top1_col]
    err2 = f_err[np.arange(len(f_err)), top2_col]
    eps = 1e-12
    margin_full = (err2 - err1) / (err2 + err1 + eps)

    pair_cols = np.full((len(f_err), 2), -1, dtype=np.int64)
    for i in range(len(f_err)):
        a, b = e_col.get(int(top1_raw[i]), -1), e_col.get(int(top2_raw[i]), -1)
        pair_cols[i] = [a, b]
    pair_ok = (pair_cols >= 0).all(axis=1)
    u_c1 = np.full(len(f_err), np.nan, dtype=np.float64)
    u_c2 = np.full(len(f_err), np.nan, dtype=np.float64)
    u_c1[pair_ok] = e_err[pair_ok, pair_cols[pair_ok, 0]]
    u_c2[pair_ok] = e_err[pair_ok, pair_cols[pair_ok, 1]]
    upper_prefers_c2 = pair_ok & (u_c2 < u_c1)
    margin_upper = (u_c1 - u_c2) / (u_c1 + u_c2 + eps)
    upper_margin_bigger = np.zeros(len(f_err), dtype=bool)
    upper_margin_bigger[pair_ok] = margin_upper[pair_ok] > margin_full[pair_ok]

    full_pred = top1_raw
    full_correct = full_pred == true_raw
    oracle_pair = (top1_raw == true_raw) | (top2_raw == true_raw)

    report = {
        "warning": "exploratory threshold sweep on test set; not a confirmatory result",
        "num_samples": int(len(true_raw)),
        "full_acc": _acc(full_pred, true_raw),
        "full_top2_recall": float(oracle_pair.mean() * 100.0),
        "both_top2_competent_samples": int(pair_ok.sum()),
        "both_top2_competent_percent": float(pair_ok.mean() * 100.0),
        "upper_prefers_top2_among_competent": int(upper_prefers_c2.sum()),
        "upper_prefers_top2_percent_among_competent": float(
            upper_prefers_c2.sum() / pair_ok.sum() * 100.0) if pair_ok.any() else 0.0,
        "upper_margin_bigger_among_switch_candidates": int((upper_prefers_c2 & upper_margin_bigger).sum()),
        "sweep": [],
    }

    print("N={} classes_full={} classes_expert={}".format(len(true_raw), len(f_cls), len(e_cls)))
    print("full top1 acc = {:.2f}%   full top2 recall = {:.2f}%".format(
        report["full_acc"], report["full_top2_recall"]))
    print("both full top1+top2 are expert-competent: {} / {} ({:.2f}%)".format(
        report["both_top2_competent_samples"], len(true_raw), report["both_top2_competent_percent"]))
    print("among those, expert prefers full's top2 over top1: {}".format(report["upper_prefers_top2_among_competent"]))
    print("\nExploratory sweep: switch only if BOTH top2 are competent, full margin <= tau,")
    print("expert prefers top2, and expert's relative margin > full's relative margin.\n")
    print("  tau | uncertain_pair | switch_candidates | switches | rerank_acc | net_vs_full")
    print("------+----------------+-------------------+----------+------------+-----------")

    # Relative margins lie in [0, 1].  Fixed grid rather than optimizing tau.
    taus = [0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50, 1.00]
    # Include sample quantiles of the competent-pair full margin to show shape.
    if pair_ok.any():
        for q in (0.05, 0.10, 0.20, 0.30, 0.50, 0.75, 1.0):
            taus.append(float(np.quantile(margin_full[pair_ok], q)))
    taus = sorted(set(round(float(t), 6) for t in taus))
    for tau in taus:
        uncertain_pair = pair_ok & (margin_full <= tau)
        switch_candidates = uncertain_pair & upper_prefers_c2
        trigger = switch_candidates & upper_margin_bigger
        pred = np.where(trigger, top2_raw, full_pred)
        acc = _acc(pred, true_raw)
        net = int((pred == true_raw).sum() - full_correct.sum())
        row = {
            "tau": float(tau),
            "uncertain_both_competent": int(uncertain_pair.sum()),
            "upper_prefers_top2": int(switch_candidates.sum()),
            "switches_pass_margin_check": int(trigger.sum()),
            "rerank_acc": acc,
            "net_correct_samples_vs_full": net,
        }
        report["sweep"].append(row)
        print("{:5.3f} | {:14d} | {:17d} | {:8d} | {:9.2f}% | {:+10d}".format(
            tau, row["uncertain_both_competent"], row["upper_prefers_top2"],
            row["switches_pass_margin_check"], acc, net))

    # Frozen-threshold summary for multi-seed validation; do not re-select tau
    # for each new seed.
    frozen_uncertain = pair_ok & (margin_full <= args.fixed_tau)
    frozen_switch_candidates = frozen_uncertain & upper_prefers_c2
    frozen_trigger = frozen_switch_candidates & upper_margin_bigger
    frozen_pred = np.where(frozen_trigger, top2_raw, full_pred)
    frozen_acc = _acc(frozen_pred, true_raw)
    frozen_net = int((frozen_pred == true_raw).sum() - full_correct.sum())
    report["fixed_tau_result"] = {
        "tau": float(args.fixed_tau),
        "unchanged_pred_acc": report["full_acc"],
        "rerank_acc": frozen_acc,
        "net_correct_samples_vs_full": frozen_net,
        "switches_pass_margin_check": int(frozen_trigger.sum()),
        "switch_candidates": int(frozen_switch_candidates.sum()),
        "uncertain_both_competent": int(frozen_uncertain.sum()),
    }
    print("\nFROZEN tau = {} -> rerank_acc={:.2f}% net_vs_full={:+d} switches={}".format(
        args.fixed_tau, frozen_acc, frozen_net, int(frozen_trigger.sum())))

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print("\nSaved report:", args.json)
    print("\nThis sweep is exploratory: do not pick the best tau on the test set and")
    print("re-use this same test set to claim a confirmed improvement.  Freeze tau on")
    print("validation data or repeat on fresh seeds first.")


if __name__ == "__main__":
    main()
