"""Helpers for the hand-annotated NTU-60 motion-atom vocabulary.

An atom is a coarse, shared motion concept such as ``hand_to_head`` or
``bend_knees``.  Each action class is represented by a binary set of atoms.
Pairwise Jaccard overlap gives an interpretable alternative class-neighbor
measure to whole-caption CLIP cosine.
"""

import json

import numpy as np


def load_atom_sets(path, num_classes=None):
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    raw = payload["classes"]
    if isinstance(raw, dict):
        if num_classes is None:
            num_classes = len(raw)
        atom_sets = [set(raw.get(str(i), raw.get(i, []))) for i in range(num_classes)]
    else:
        atom_sets = [set(x) for x in raw]
    if num_classes is not None and len(atom_sets) != num_classes:
        raise ValueError("Atom file has {} classes, expected {}".format(len(atom_sets), num_classes))
    for i, atoms in enumerate(atom_sets):
        if not atoms:
            raise ValueError("Class {} has an empty atom set".format(i))
    return atom_sets


def jaccard_similarity_matrix(atom_sets):
    n = len(atom_sets)
    vocab = sorted(set().union(*atom_sets))
    vocab_idx = {a: i for i, a in enumerate(vocab)}
    incidence = np.zeros((n, len(vocab)), dtype=np.float32)
    for i, atoms in enumerate(atom_sets):
        for atom in atoms:
            incidence[i, vocab_idx[atom]] = 1.0
    intersection = incidence @ incidence.T
    counts = incidence.sum(axis=1)
    union = counts[:, None] + counts[None, :] - intersection
    similarity = intersection / np.maximum(union, 1.0)
    np.fill_diagonal(similarity, 1.0)
    return similarity.astype(np.float32)
