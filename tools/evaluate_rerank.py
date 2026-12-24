#!/usr/bin/env python3
"""Leak-free full -> competence-filtered expert top-k reranking evaluation.

Each score file is written by Trainer.test_zsl() and contains:
  error       [N, C]  lower is better; full may have C=12 and expert C=6
  label       [N]     column position in this file's classes (expert: -1 if ineligible)
  label_class [N]     raw NTU class id (zero-based) of the ground truth
  classes     [C]     raw NTU class ids for the score columns
  index       [N]     sample id in the unfiltered ZSL test order

Both experts MUST have scored the same N test samples.  An expert's class
subset is only a restriction on *candidate columns*, never a filter on test
samples.  Restricting test rows by the ground-truth class would leak labels
into the gate (it would know which samples the expert is allowed to touch).

Primary gate (pre-specified): only rerank when the full expert's predicted
top-1 class is inside the expert's competent class set; among the full top-k
candidates that are in that set, pick the one with the smallest expert error.
Otherwise keep the full prediction unchanged.

An additional ``any_eligible`` gate is printed for diagnosis: whenever any
eligible candidate appears in top-k, rerank among eligible candidates.  It is
not the primary, because it may overwrite a correct full prediction from an
ineligible class.
"""

import argparse
import json
import os

import numpy as np


def _load(path):
    data = np.load(path, allow_pickle=False)
    missing = [k for k in ("error", "label", "classes") if k not in data.files]
    if missing:
        raise KeyError("{} is missing keys: {}".format(path, missing))
    return data


def _true_raw(data):
    if "label_class" in data.files:
        return np.asarray(data["label_class"], dtype=np.int64)
    classes = np.asarray(data["classes"], dtype=np.int64)
    return classes[np.asarray(data["label"], dtype=np.int64)]


def _cascade(f_err, e_err, f_cls, e_cls, true_raw, k, gate):
    """Return raw predicted class ids for one top-k gate."""
    n = len(f_err)
    order = np.argsort(f_err, axis=1, kind="stable")
    full_pred = f_cls[order[:, 0]]
    pred = full_pred.copy()
    e_col_for_f = {int(c): j for j, c in enumerate(e_cls.tolist())}
    eligible_f_cols = np.asarray([c in e_col_for_f for c in f_cls.tolist()], dtype=bool)
    switches = 0

    for i in range(n):
        cols = order[i, :k]
        if gate == "top1_gate" and not eligible_f_cols[cols[0]]:
            # The full top-1 is outside this expert's competence: fall back.
            continue
        keep = [int(c) for c in cols.tolist() if eligible_f_cols[c]]
        if not keep:
            continue
        exp_cols = np.asarray([e_col_for_f[int(f_cls[c])] for c in keep], dtype=np.int64)
        chosen = keep[int(np.argmin(e_err[i, exp_cols]))]
        if int(f_cls[chosen]) != int(full_pred[i]):
            switches += 1
        pred[i] = f_cls[chosen]
    return pred, int(switches)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", required=True, help="zsl_scores.npz from the complete-skeleton expert")
    parser.add_argument("--expert", required=True, help="zsl_scores.npz from the competence-filtered expert")
    parser.add_argument("--ks", nargs="+", type=int, default=[1, 2, 3, 5, 8, 12])
    parser.add_argument("--json", default=None, help="optional output JSON report")
    args = parser.parse_args()

    full = _load(args.full)
    expert = _load(args.expert)
    f_err = np.asarray(full["error"])
    e_err = np.asarray(expert["error"])
    f_cls = np.asarray(full["classes"], dtype=np.int64)
    e_cls = np.asarray(expert["classes"], dtype=np.int64)
    y_full = np.asarray(full["label"], dtype=np.int64)
    y_exp = np.asarray(expert["label"], dtype=np.int64)
    n, c_full = f_err.shape
    n_exp, c_exp = e_err.shape
    if n != len(y_full) or c_full != len(f_cls) or n_exp != len(y_exp) or c_exp != len(e_cls):
        raise ValueError("score files have inconsistent error/label/classes shapes")
    if len(set(f_cls.tolist())) != c_full or len(set(e_cls.tolist())) != c_exp:
        raise ValueError("duplicate raw class ids in a score file")

    # Old, leaky expert files had only the eligible-true-class rows.  Refuse them.
    if n_exp != n:
        raise ValueError(
            "expert rows {} != full rows {}. The expert must score ALL unseen test samples; "
            "the old subset-row file conditioned on ground-truth eligibility and is invalid for reranking.".format(n_exp, n)
        )
    f_idx = np.asarray(full["index"], dtype=np.int64) if "index" in full.files else np.arange(n)
    e_idx = np.asarray(expert["index"], dtype=np.int64) if "index" in expert.files else np.arange(n_exp)
    if not np.array_equal(f_idx, np.arange(n)) or not np.array_equal(e_idx, np.arange(n)):
        raise ValueError(
            "full and expert index arrays must both cover unfiltered ZSL sample ids 0..N-1 "
            "(got full={} rows, expert={} rows)".format(len(np.unique(f_idx)), len(np.unique(e_idx)))
        )

    true_raw = _true_raw(full)
    if "label_class" in expert.files and not np.array_equal(_true_raw(expert), true_raw):
        raise ValueError("full and expert label_class disagree")
    if (y_full < 0).any() or (y_full >= c_full).any():
        raise ValueError("full label positions out of range")
    if true_raw.min() < 0:
        raise ValueError("invalid ground-truth raw class id")
    missing_classes = [int(c) for c in e_cls.tolist() if c not in set(f_cls.tolist())]
    if missing_classes:
        raise ValueError("expert classes not present in full candidates: {}".format(missing_classes))

    full_pred = f_cls[f_err.argmin(axis=1)]
    e_pred = e_cls[e_err.argmin(axis=1)]
    full_correct = full_pred == true_raw
    expert_correct = e_pred == true_raw
    eligible_true = np.isin(true_raw, e_cls)  # diagnostic subset only, never a gate
    if not eligible_true.any():
        raise ValueError("no test samples have a true class inside the expert's competent set")

    fixed = eligible_true & (~full_correct) & expert_correct
    broken = eligible_true & full_correct & (~expert_correct)
    both_correct = int((eligible_true & full_correct & expert_correct).sum())
    both_wrong = int((eligible_true & (~full_correct) & (~expert_correct)).sum())
    common = int(eligible_true.sum())
    full_acc_eligible = 100.0 * float(full_correct[eligible_true].mean())
    expert_acc_eligible = 100.0 * float(expert_correct[eligible_true].mean())

    report = {
        "evaluation_protocol": "leak-free: all N unseen samples scored; labels used only for metrics",
        "num_samples": int(n),
        "num_candidates": int(c_full),
        "num_expert_classes": int(c_exp),
        "expert_eligible_true_samples": common,
        "expert_eligible_percent": float(common / n * 100.0),
        "full_zsl_acc": float(full_correct.mean() * 100.0),
        "expert_zsl_acc": expert_acc_eligible,
        "expert_zsl_acc_note": "standalone expert accuracy on samples whose true class is in its competent set",
        "full_acc_on_expert_eligible": full_acc_eligible,
        "expert_fixes": int(fixed.sum()),
        "expert_breaks": int(broken.sum()),
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "cascade_top1_gate": [],
        "cascade_any_eligible_diagnostic": [],
    }

    print("N={} full_C={} expert_C={}".format(n, c_full, c_exp))
    print("full ZSL:   {:6.2f}%".format(report["full_zsl_acc"]))
    print("expert eligible-true subset: {} samples ({:.2f}% of test)".format(common, report["expert_eligible_percent"]))
    print("  full on subset:   {:6.2f}%".format(full_acc_eligible))
    print("  expert on subset: {:6.2f}%  (standalone; NOT a gate)".format(expert_acc_eligible))
    print("  expert fixes={} breaks={} both_correct={} both_wrong={}".format(
        report["expert_fixes"], report["expert_breaks"], both_correct, both_wrong
    ))
    print("\nPRIMARY gate = top1_gate: rerank only when full top-1 is an expert-competent class.")
    print(" k | full recall@k | rerank acc | changed | net_gain | conditional acc*")
    print("---+---------------+------------+---------+----------+----------------")

    for k in sorted(set(args.ks)):
        if k < 1 or k > c_full:
            raise ValueError("k={} is outside [1, {}]".format(k, c_full))
        topk_raw = f_cls[np.argsort(f_err, axis=1, kind="stable")[:, :k]]
        recall = float((topk_raw == true_raw[:, None]).any(axis=1).mean())
        for gate, key in (("top1_gate", "cascade_top1_gate"), ("any_eligible", "cascade_any_eligible_diagnostic")):
            pred, switches = _cascade(f_err, e_err, f_cls, e_cls, true_raw, k, gate)
            acc = float((pred == true_raw).mean() * 100.0)
            net = int((pred == true_raw).sum() - full_correct.sum())
            conditional = acc / (recall * 100.0) * 100.0 if recall > 0 else 0.0
            row = {
                "k": int(k),
                "full_recall_at_k": recall * 100.0,
                "rerank_acc": acc,
                "changed_predictions": switches,
                "net_correct_samples_vs_full": net,
                "conditional_acc_given_recalled": conditional,
            }
            report[key].append(row)
        primary = report["cascade_top1_gate"][-1]
        print("{:2d} | {:12.2f}% | {:9.2f}% | {:7d} | {:+8d} | {:14.2f}%".format(
            k, primary["full_recall_at_k"], primary["rerank_acc"],
            primary["changed_predictions"], primary["net_correct_samples_vs_full"],
            primary["conditional_acc_given_recalled"]
        ))
    print("* conditional acc is diagnostic only; rerank_acc is the real end-to-end number.")
    print("\nAdditional diagnostic (NOT primary): any_eligible gate, rerank whenever any")
    print("expert-competent candidate appears in top-k (may overwrite a correct ineligible top-1).")
    for row in report["cascade_any_eligible_diagnostic"]:
        print("  k={:2d}: rerank_acc={:6.2f}% changed={:4d} net_gain={:+4d}".format(
            row["k"], row["rerank_acc"], row["changed_predictions"], row["net_correct_samples_vs_full"]
        ))

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print("Saved report:", args.json)


if __name__ == "__main__":
    main()
