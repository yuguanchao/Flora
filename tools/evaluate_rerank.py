#!/usr/bin/env python3
"""Compare full-skeleton and part-expert ZSL error matrices.

The score files are written by Trainer.test_zsl().  For every test sample,
``error`` is an [N, C] matrix where a smaller value means a better match.

Example:
    python tools/evaluate_rerank.py \
        --full output/robust/ntu60_unseen12_full/zsl_scores.npz \
        --expert output/robust/ntu60_unseen12_upper_only/zsl_scores.npz \
        --ks 1 2 3 5 8 12 \
        --json output/robust/rerank_report.json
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
    parser.add_argument("--expert", required=True, help="zsl_scores.npz from the part expert used for reranking")
    parser.add_argument("--ks", nargs="+", type=int, default=[1, 2, 3, 5, 8, 12])
    parser.add_argument("--json", default=None, help="optional output JSON report")
    args = parser.parse_args()

    full = _load(args.full)
    expert = _load(args.expert)
    f_err, e_err = full["error"], expert["error"]
    y = full["label"]
    if f_err.shape != e_err.shape:
        raise ValueError("score shapes differ: {} vs {}".format(f_err.shape, e_err.shape))
    if len(y) != e_err.shape[0]:
        raise ValueError("expert score row count does not match full labels")
    if not np.array_equal(y, expert["label"]):
        raise ValueError("label rows differ; full and expert must use the same test order")
    if "index" in full.files and "index" in expert.files and not np.array_equal(full["index"], expert["index"]):
        raise ValueError("sample index rows differ; full and expert must use the same test order")
    if not np.array_equal(full["classes"], expert["classes"]):
        # Reorder expert columns by raw class ids if the unseen ordering changed.
        order = [int(x) for x in full["classes"]]
        e_err = e_err[:, order]
        print("[warn] expert class order differed; columns were aligned by raw class id")

    n, c = f_err.shape
    full_pred = f_err.argmin(axis=1)
    expert_pred = e_err.argmin(axis=1)
    full_correct = full_pred == y
    report = {
        "num_samples": int(n),
        "num_candidates": int(c),
        "full_zsl_acc": _accuracy(f_err, y),
        "expert_zsl_acc": _accuracy(e_err, y),
        "full_errors": int((~full_correct).sum()),
        "expert_errors": int((expert_pred != y).sum()),
        "cascade": [],
    }
    print("N={} C={}".format(n, c))
    print("full ZSL:   {:6.2f}%".format(report["full_zsl_acc"]))
    print("expert ZSL: {:6.2f}%".format(report["expert_zsl_acc"]))
    print("full wrong: {} | expert fixes: {} | expert breaks: {}".format(
        report["full_errors"],
        int(((~full_correct) & (expert_pred == y)).sum()),
        int((full_correct & (expert_pred != y)).sum()),
    ))
    print("\n k | full recall@k | rerank acc | conditional acc*")
    print("---+---------------+------------+----------------")

    order = np.argsort(f_err, axis=1, kind="stable")
    topk_order = order[:, :c]
    for k in sorted(set(args.ks)):
        if k < 1 or k > c:
            raise ValueError("k={} is outside [1, {}]".format(k, c))
        topk = order[:, :k]
        expert_on_topk = np.take_along_axis(e_err, topk, axis=1)
        pred = topk[np.arange(n), expert_on_topk.argmin(axis=1)]
        recall = float((topk == y[:, None]).any(axis=1).mean())
        acc = float((pred == y).mean() * 100.0)
        conditional = acc / (recall * 100.0) * 100.0 if recall > 0 else 0.0
        row = {
            "k": int(k),
            "full_recall_at_k": recall * 100.0,
            "rerank_acc": acc,
            "conditional_acc_given_recalled": conditional,
        }
        report["cascade"].append(row)
        print("{:2d} | {:12.2f}% | {:9.2f}% | {:14.2f}%".format(
            k, recall * 100.0, acc, conditional
        ))
    print("* conditional acc is diagnostic only; rerank_acc is the real end-to-end number.")

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print("Saved report:", args.json)


if __name__ == "__main__":
    main()
