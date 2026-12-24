#!/usr/bin/env python3
"""Evaluate a full-skeleton expert followed by a competence-filtered expert.

Both score files are written by Trainer.test_zsl():
  error    [N, C]  lower means a better match
  label    [N]     index into that file's ``classes`` array
  classes  [C]     original NTU action ids, zero-based
  index    [N]     row id in the unfiltered ZSL split (used for alignment)

The expert may now be trained/scored on only a subset of classes.  In that
case it only reranks full-skeleton top-k candidates whose class ids belong to
its own competent set, and samples outside its eligible set fall back to the
full expert.  The evaluator also still accepts two full 12-class files.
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


def _accuracy(errors, labels):
    return float((errors.argmin(axis=1) == labels).mean() * 100.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", required=True, help="zsl_scores.npz from the complete-skeleton expert")
    parser.add_argument("--expert", required=True, help="zsl_scores.npz from the (possibly competence-filtered) expert")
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
    if n != len(y_full) or c_full != len(f_cls):
        raise ValueError("full score file shape does not match its labels/classes")
    if n_exp != len(y_exp) or c_exp != len(e_cls):
        raise ValueError("expert score file shape does not match its labels/classes")
    if len(set(f_cls.tolist())) != c_full or len(set(e_cls.tolist())) != c_exp:
        raise ValueError("duplicate raw class ids in score file")

    # Sample index alignment.  Full and expert run over the unfiltered ZSL split
    # in the same order; the expert may have fewer rows after competence filtering.
    f_idx = np.asarray(full["index"], dtype=np.int64) if "index" in full.files else np.arange(n)
    e_idx = np.asarray(expert["index"], dtype=np.int64) if "index" in expert.files else np.arange(n_exp)
    if len(f_idx) != n or len(e_idx) != n_exp:
        raise ValueError("sample index array does not match score rows")
    if len(set(f_idx.tolist())) != n or len(set(e_idx.tolist())) != n_exp:
        raise ValueError("duplicate sample indices in score files")
    if n_exp == n and np.array_equal(f_idx, e_idx):
        pass  # original fast/identical-row path
    elif n_exp > n or not set(e_idx.tolist()).issubset(set(f_idx.tolist())):
        raise ValueError("expert sample indices are not a subset of full sample indices")

    for labels, classes, tag in ((y_full, f_cls, "full"), (y_exp, e_cls, "expert")):
        if (labels < 0).any() or (labels >= len(classes)).any():
            raise ValueError(tag + " labels are outside its class columns")
    e_raw_by_idx = {int(idx): j for j, idx in enumerate(e_idx.tolist())}
    f_raw_by_idx = {int(idx): i for i, idx in enumerate(f_idx.tolist())}
    true_exp_raw = e_cls[y_exp]

    # Verify overlapping sample rows carry the same ground-truth raw class id.
    overlap = [i for i, idx in enumerate(f_idx.tolist()) if int(idx) in e_raw_by_idx]
    if overlap:
        i_arr = np.asarray(overlap, dtype=np.int64)
        j_arr = np.asarray([e_raw_by_idx[int(f_idx[i])] for i in overlap], dtype=np.int64)
        if not np.array_equal(f_cls[y_full[i_arr]], true_exp_raw[j_arr]):
            raise ValueError("full and expert labels disagree on overlapping samples")

    full_pred = f_err.argmin(axis=1)
    full_correct = full_pred == y_full
    e_pred = e_err.argmin(axis=1)
    expert_correct_local = e_pred == y_exp

    # common samples for fixes/breaks (only where the expert has a score row)
    fixes = breaks = both_correct = both_wrong = 0
    if overlap:
        i_arr = np.asarray(overlap, dtype=np.int64)
        j_arr = np.asarray([e_raw_by_idx[int(f_idx[i])] for i in overlap], dtype=np.int64)
        fc = full_correct[i_arr]
        ec = expert_correct_local[j_arr]
        fixes = int((~fc & ec).sum())
        breaks = int((fc & ~ec).sum())
        both_correct = int((fc & ec).sum())
        both_wrong = int((~fc & ~ec).sum())

    # Expert classes mapped to full score-file columns.
    e_class_to_col = {int(c): j for j, c in enumerate(e_cls.tolist())}
    f_class_to_col = {int(c): i for i, c in enumerate(f_cls.tolist())}
    missing_classes = [c for c in e_cls.tolist() if c not in f_class_to_col]
    if missing_classes:
        raise ValueError("expert classes not present in full candidates: {}".format(missing_classes))

    report = {
        "num_samples": int(n),
        "num_candidates": int(c_full),
        "num_expert_classes": int(c_exp),
        "num_expert_samples": int(n_exp),
        "expert_coverage_percent": float(n_exp / n * 100.0),
        "full_zsl_acc": _accuracy(f_err, y_full),
        "expert_zsl_acc": _accuracy(e_err, y_exp),
        "common_samples": int(len(overlap)),
        "common_full_errors": int((~full_correct[np.asarray(overlap, dtype=np.int64)]).sum()) if overlap else 0,
        "expert_fixes": fixes,
        "expert_breaks": breaks,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "cascade": [],
    }
    print("full samples={} C={} | expert samples={} C={} (coverage {:.2f}%)".format(
        n, c_full, n_exp, c_exp, report["expert_coverage_percent"]
    ))
    print("full ZSL:   {:6.2f}%".format(report["full_zsl_acc"]))
    print("expert ZSL: {:6.2f}%  (on its own eligible evaluation subset)".format(report["expert_zsl_acc"]))
    print("expert-covered subset ({} samples): fixes={} breaks={} both_correct={} both_wrong={}".format(
        len(overlap), fixes, breaks, both_correct, both_wrong
    ))
    print("Top-k cascade: only candidates in the expert's class subset are reranked; otherwise fall back to full.\n")
    print(" k | full recall@k | rerank acc | conditional acc*")
    print("---+---------------+------------+----------------")

    order = np.argsort(f_err, axis=1, kind="stable")
    default_pred = f_cls[order[:, 0]]
    for k in sorted(set(args.ks)):
        if k < 1 or k > c_full:
            raise ValueError("k={} is outside [1, {}]".format(k, c_full))
        pred_raw = default_pred.copy()
        eligible_covered = 0
        for i in range(n):
            j = e_raw_by_idx.get(int(f_idx[i]))
            if j is None:
                continue
            cols = order[i, :k]
            keep = [fc for fc in cols.tolist() if int(f_cls[fc]) in e_class_to_col]
            if not keep:
                continue
            examples = np.asarray([e_class_to_col[int(f_cls[fc])] for fc in keep], dtype=np.int64)
            chosen_pos = int(np.argmin(e_err[j, examples]))
            pred_raw[i] = f_cls[keep[chosen_pos]]
            eligible_covered += 1
        true_raw = f_cls[y_full]
        topk_raw = f_cls[order[:, :k]]
        recall = float((topk_raw == true_raw[:, None]).any(axis=1).mean())
        acc = float((pred_raw == true_raw).mean() * 100.0)
        conditional = acc / (recall * 100.0) * 100.0 if recall > 0 else 0.0
        row = {
            "k": int(k),
            "full_recall_at_k": recall * 100.0,
            "rerank_acc": acc,
            "conditional_acc_given_recalled": conditional,
            "covered_samples_with_eligible_candidate": int(eligible_covered),
        }
        report["cascade"].append(row)
        print("{:2d} | {:12.2f}% | {:9.2f}% | {:14.2f}%".format(k, recall * 100.0, acc, conditional))
    print("* conditional acc is diagnostic only; rerank_acc is the real end-to-end number.")
    print("covered_samples_with_eligible_candidate counts full samples where an eligible candidate appeared in top-k.")

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print("Saved report:", args.json)


if __name__ == "__main__":
    main()
