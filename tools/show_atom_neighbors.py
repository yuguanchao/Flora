#!/usr/bin/env python3
"""Print the nearest NTU-60 classes under the hand-annotated atom vocabulary."""

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.atoms import load_atom_sets, jaccard_similarity_matrix


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--atom-path", default=os.path.join(ROOT, "semantics", "ntu60_atoms.json"))
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--classes", nargs="*", type=int, default=None)
    args = parser.parse_args()
    sets = load_atom_sets(args.atom_path)
    sim = jaccard_similarity_matrix(sets)
    for i, atoms in enumerate(sets):
        if args.classes is not None and i not in set(args.classes):
            continue
        row = sim[i].copy()
        row[i] = -1.0
        order = np.argsort(-row)[:args.topk]
        nbrs = ", ".join("A{}({:.2f})".format(j + 1, row[j]) for j in order if row[j] > 0)
        print("A{:02d} [{}] -> {}".format(i + 1, ",".join(sorted(atoms)), nbrs if nbrs else "(no shared atom; text tie-break only)"))


if __name__ == "__main__":
    main()
