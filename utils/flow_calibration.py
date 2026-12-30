"""Inductive score offsets fitted entirely on labeled seen-class references."""
import numpy as np


def fit_offsets(reference, labels, strength=0.25):
    """Return vectors to subtract from candidate MSEs and per-candidate diagnostics.

    Rows of reference are skeletons, columns are candidate actions. Labels
    identify the seen action of each reference skeleton, never a query label.
    """
    ref = np.asarray(reference, dtype=np.float64)
    y = np.asarray(labels)
    if (ref.ndim != 2 or ref.shape[1] < 2 or not np.isfinite(ref).all()
            or y.shape != (len(ref),) or len(np.unique(y)) < 2
            or not np.isfinite(strength) or strength < 0):
        raise ValueError("Expected finite reference rows, at least two classes and nonnegative strength")

    # Weight each reference action equally, even when their sample counts differ.
    means = np.stack([ref[y == k].mean(0) for k in np.unique(y)])
    centered = means - means.mean(1, keepdims=True)
    bias = centered.mean(0)
    agreement = np.abs(bias) / (np.abs(centered).mean(0) + 1e-12)
    fixed = strength * bias
    adaptive = fixed * agreement
    # A constant shift has no effect on argmin. Compare only relative offsets.
    adaptive -= adaptive.mean()
    norm = np.linalg.norm(fixed)
    ratio = np.linalg.norm(adaptive) / norm if norm > 0 else 0.0
    offsets = {"Flora": np.zeros_like(fixed), "SRFC": fixed,
               "CAAC": adaptive, "Matched": ratio * fixed}
    return offsets, bias, agreement, ratio
