"""Export proxy ZSL diagnostics. Only the training process needs PyTorch."""
import csv
import numpy as np


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cosine(x):
    x = x.astype(np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms == 0) or not np.isfinite(norms).all():
        raise ValueError("Invalid class vector for cosine similarity")
    x = x / norms
    return x @ x.T


def pair_spearman(matrix, confusion):
    """Descriptive rank correlation across unordered pairs; ties get average ranks."""
    i, j = np.triu_indices(len(matrix), 1)
    x = matrix[i, j]
    y = (confusion[i, j] + confusion[j, i]) / 2
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return ""

    def ranks(values):
        _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
        return (counts.cumsum() - 0.5 * counts)[inverse]

    return round(float(np.corrcoef(ranks(x), ranks(y))[0, 1]), 4)


def heatmap(path, values, names, title, ylabel, cmap, limits, fmt):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    size = max(9, 1.05 * len(names))
    fig = Figure(figsize=(size + 1, size), constrained_layout=True)
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    im = ax.imshow(values, cmap=cmap, vmin=limits[0], vmax=limits[1])
    ax.set_title(title, pad=16)
    ax.set_xlabel("Candidate class (zero-based ID)")
    ax.set_ylabel(ylabel)
    ticks = range(len(names))
    ax.set_xticks(list(ticks))
    ax.set_yticks(list(ticks))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticklabels(names)
    for (i, j), v in np.ndenumerate(values):
        r, g, b, _ = im.cmap(im.norm(v))
        color = "white" if .299*r + .587*g + .114*b < .5 else "#10202c"
        ax.text(j, i, format(v, fmt), ha="center", va="center", color=color, fontsize=9)
    fig.colorbar(im, ax=ax, shrink=.72)
    fig.savefig(path, dpi=145)
    fig.clear()


def analyze(folder, names, plots=True):
    with np.load(folder / "diagnostics.npz", allow_pickle=False) as data:
        d = dict(data)
    gates = d.get("gate", np.ones_like(d["similarity"]))
    ids = d["classes"].tolist()
    n = len(ids)
    err = d["errors"]  # evaluation x sample (sequential loader order) x candidate
    if err.shape != (6, len(d["labels"]), n) or not np.isfinite(err).all():
        raise ValueError(f"Invalid candidate MSEs in {folder}")
    local = {c: i for i, c in enumerate(ids)}
    y = np.array([local[c] for c in d["labels"]])
    count = np.bincount(y, minlength=n)
    if not count.all():
        raise ValueError("Missing validation class")
    pred = err.argmin(axis=-1)
    correct = pred == y
    true_mse = err[:, np.arange(len(y)), y]
    other = err.copy()
    other[:, np.arange(len(y)), y] = np.inf
    margin = other.min(axis=-1) - true_mse
    confusion = np.stack([np.bincount(pred[:, y == i].ravel(), minlength=n)
                          for i in range(n)]) / (6 * count[:, None])
    flow = np.stack([err[:, y == i].mean(axis=(0, 1)) for i in range(n)])
    raw, att, ske = [cosine(d[k]) for k in ("raw", "attuned", "centers")]
    gap = np.abs(raw - ske)
    delta = att - raw
    prefix = dict(split=int(d["split"]), seed=int(d["seed"]), mode=str(d["mode"]))
    rows, bias, pairs, neighbors = [], [], [], []
    for i, c in enumerate(ids):
        base = dict(class_id=c, action=names[c], samples=count[i])
        mask = y == i
        wrong = confusion[i].copy()
        wrong[i] = 0
        rival = ids[wrong.argmax()] if wrong.max() else ""
        rows.append(dict(**base, final_pct=100*correct[-1, mask].mean(),
                         last6_pct=100*confusion[i, i], mean_margin=margin[:, mask].mean(),
                         top_wrong_id=rival, top_wrong_pct=100*wrong.max()))
        share = (pred == i).mean()
        freq = mask.mean()
        bias.append(dict(**base, true_pct=100*freq, predicted_pct=100*share,
                         excess_pp=100*(share-freq), prediction_ratio=share/freq))
        for neighbor, sim, gate in zip(d["neighbors"][i], d["similarity"][i], gates[i]):
            neighbors.append(dict(**base, neighbor_id=neighbor, neighbor=names[neighbor],
                                  role="proxy" if neighbor in local else "train",
                                  cosine=sim, gate=gate, coefficient=float(d["weight"])*gate*sim/len(d["neighbors"][i])))
        for j, target in enumerate(ids):
            if i == j:
                continue
            pairs.append(dict(true_id=c, candidate_id=target, true_action=names[c],
                              candidate=names[target], confusion_pct=100*confusion[i, j],
                              candidate_mse=flow[i, j], true_mse=flow[i, i],
                              raw_cos=raw[i, j], attuned_cos=att[i, j], delta_cos=delta[i, j],
                              skeleton_cos=ske[i, j], raw_gap=gap[i, j],
                              attuned_gap=abs(att[i, j]-ske[i, j])))
    pairs.sort(key=lambda row: -row["confusion_pct"])
    worst = pairs[0]
    summary = dict(**prefix, final_1200=round(100*correct[-1].mean(), 4),
                   mean_last6=round(100*correct.mean(), 4),
                   macro_last6=round(100*confusion.diagonal().mean(), 4),
                   mean_margin=round(float(margin.mean()), 6),
                   worst_pair=f"{worst['true_id']}->{worst['candidate_id']}" if worst["confusion_pct"] else "",
                   worst_pct=round(worst["confusion_pct"], 3),
                   max_bias_id=ids[np.argmax([row["excess_pp"] for row in bias])],
                   max_excess_pp=round(max(row["excess_pp"] for row in bias), 3))
    for label, matrix in (("raw", raw), ("attuned", att), ("skeleton", ske), ("gap", gap), ("delta", delta)):
        summary[f"rho_{label}_confusion"] = pair_spearman(matrix, confusion)
    for stem, records in (("class_accuracy", rows), ("prediction_bias", bias),
                          ("neighbors", neighbors), ("pairs", pairs), ("diagnosis", [summary])):
        write_rows(folder / (stem + ".csv"), records)

    if plots:
        ticks = [f"{c} {names[c][:22]}" for c in ids]
        low = min(raw.min(), att.min())
        signed = max(1e-6, np.abs(delta).max())
        charts = [
            ("confusion_matrix", 100*confusion, "Confusion by true class (%)", "Blues", (0, 100), ".1f"),
            ("flow_error", flow, "Mean candidate velocity MSE", "magma", (None, None), ".4f"),
            ("text_similarity", raw, "Raw text cosine", "viridis", (low, 1), ".3f"),
            ("attuned_similarity", att, "Adjusted text cosine", "viridis", (low, 1), ".3f"),
            ("similarity_change", delta, "Change in text cosine", "RdBu_r", (-signed, signed), "+.3f"),
            ("skeleton_similarity", ske, "Skeleton centroid cosine", "viridis", (None, 1), ".3f"),
            ("structure_gap", gap, "Absolute raw text / skeleton cosine gap", "magma", (0, None), ".3f"),
        ]
        for stem, mat, title, cmap, limits, fmt in charts:
            ylabel = "True class" if stem in ("confusion_matrix", "flow_error") else "Class"
            heatmap(folder / (stem + ".png"), mat, ticks,
                    f"{folder.name}  |  {title}", ylabel, cmap, limits, fmt)
    return summary, pairs
