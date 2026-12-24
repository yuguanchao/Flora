"""Manual class clusters for the exploratory cluster-alignment pilot.

The JSON format deliberately uses a human-readable list of clusters and class
ids.  One class is one point here; no image/video/skeleton is used to form the
partition.
"""

import json

import torch


def load_manual_clusters(path, num_classes):
    """Validate a manual class partition and return its inverse and members.

    Returns
    -------
    class_to_cluster : list[int]
        Cluster index for each raw class id in ``range(num_classes)``.
    cluster_members : list[list[int]]
        Sorted raw class ids belonging to each cluster.
    """
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    clusters = payload.get("clusters")
    if not isinstance(clusters, list) or not clusters:
        raise ValueError("Cluster JSON must contain a non-empty 'clusters' list: {}".format(path))

    class_to_cluster = [-1] * int(num_classes)
    cluster_members = []
    for cluster_idx, cluster in enumerate(clusters):
        entries = cluster.get("classes") if isinstance(cluster, dict) else None
        if not isinstance(entries, list) or not entries:
            raise ValueError("Cluster {} has no classes: {}".format(cluster_idx, path))
        members = []
        for entry in entries:
            class_id = int(entry["id"]) if isinstance(entry, dict) else int(entry)
            if class_id < 0 or class_id >= num_classes:
                raise ValueError(
                    "Cluster {} contains out-of-range class id {} for num_classes={}".format(
                        cluster_idx, class_id, num_classes
                    )
                )
            if class_to_cluster[class_id] != -1:
                raise ValueError("Class id {} occurs in more than one cluster".format(class_id))
            class_to_cluster[class_id] = cluster_idx
            members.append(class_id)
        cluster_members.append(sorted(members))

    missing = [c for c, k in enumerate(class_to_cluster) if k == -1]
    if missing:
        raise ValueError("Cluster JSON does not assign every class; missing: {}".format(missing))
    return class_to_cluster, cluster_members


def make_cluster_prototypes(semantic_embeddings, cluster_members):
    """Mean raw token features of manually clustered classes.

    This is a coarse-level prototype, not Flora's top-k neighbor smoothing:
    individual class anchors keep their original features and are never
    overwritten by this mean.
    """
    prototypes = []
    for members in cluster_members:
        ids = torch.tensor(members, dtype=torch.long, device=semantic_embeddings.device)
        prototypes.append(semantic_embeddings.index_select(0, ids).mean(dim=0))
    return torch.stack(prototypes, dim=0)
