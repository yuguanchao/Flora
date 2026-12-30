"""Top-1 edge interventions. Only class IDs and text features are used."""
from typing import NamedTuple

import torch
import torch.nn.functional as F


class Graph(NamedTuple):
    text: torch.Tensor
    neighbors: torch.Tensor
    similarity: torch.Tensor
    gate: torch.Tensor
    changed: list  # local candidate indices whose text differs from D0


def distance(text):
    pooled = F.normalize(text.mean(1).double(), dim=1)
    return (1 - pooled @ pooled.T).clamp_min(0).fill_diagonal_(0)


@torch.no_grad()
def build_graphs(raw, fused, similarity, neighbors, scores, seen, candidates, weight, mutual=False):
    """Retain the original training rows except in the independent D5 run."""
    if neighbors.shape[1] != 1:
        raise ValueError("Graph diagnostics use the NTU60 top-1 configuration")
    ids = torch.as_tensor(candidates, device=raw.device)
    train = torch.as_tensor(seen, device=raw.device)
    next_id = neighbors[:, 0]
    ones = torch.ones_like(scores)

    def variant(gate, edges=neighbors, cos=scores):
        text = fused.clone()
        touched = (gate[:, 0] != 1) | (edges[:, 0] != next_id)
        target = edges[touched, 0]
        update = cos[touched, :, None] * raw[target]
        text[touched] = raw[touched] + (weight * gate[touched, :, None]) * update
        changed = (text[ids] != fused[ids]).flatten(1).any(1).nonzero().flatten().tolist()
        return Graph(text, edges, cos, gate, changed)

    if mutual:
        active = torch.cat((train, ids))
        reciprocal = next_id[next_id[active]] == active
        gate = ones.clone()
        gate[active[reciprocal]] = 0
        return {"d5": variant(gate)}

    graphs = {"d0": Graph(fused, neighbors, scores, ones, [])}
    # D3 removes competing edges. D4 replaces those edges with a seen neighbor.
    competing = ids[(next_id[ids, None] == ids[None, :]).any(1)]
    gate = ones.clone()
    gate[competing] = 0
    graphs["d3"] = variant(gate)
    edges, cos = neighbors.clone(), scores.clone()
    if len(competing):
        values, local = similarity[competing][:, train].max(dim=1)
        edges[competing, 0] = train[local]
        cos[competing, 0] = values
    graphs["d4"] = variant(ones, edges, cos)
    gate = ones.clone()
    gate[ids] = 0
    graphs["d6"] = variant(gate)

    # D7: reduce both endpoints of each violating pair by 5% of the
    # initial coefficient. Recheck all pairs as changing one affects others.
    floor = 0.8 * distance(raw[ids])
    levels = torch.full_like(ids, 20)
    gate = ones.clone()
    current = graphs["d0"]
    for _ in range(20 * len(ids)):
        bad = (distance(current.text[ids]) + 1e-8 < floor).any(dim=1)
        if not bad.any():
            break
        levels = (levels - bad.long()).clamp_min(0)
        gate[ids, 0] = levels.float() / 20
        current = variant(gate)
    if (distance(current.text[ids]) + 1e-8 < floor).any():
        raise RuntimeError("D7 failed its pairwise distance bound")
    graphs["d7"] = Graph(current.text, neighbors, scores, gate, current.changed)
    return graphs
