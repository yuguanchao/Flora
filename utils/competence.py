"""Per-expert class-competence definitions.

An expert is allowed to train on / score only the classes whose necessary
body parts are visible in that expert's input view.  The competence file is a
JSON document::

    {"experts": {"upper_only": {"eligible_classes": [0, 1, ...]}}}

Class ids are zero-based NTU action ids (A1 -> 0, ..., A60 -> 59).
"""

import json


def load_competence_classes(path, mask_mode, num_classes=None):
    """Return the sorted eligible class ids, or None if no entry exists.

    A missing entry means "no filtering configured for this mask" (keeps the
    earlier experiment reproducible).  Invalid entries raise immediately so a
    typo cannot silently train on all classes.
    """
    if not path:
        return None
    with open(path, 'r', encoding='utf-8') as f:
        payload = json.load(f)
    experts = payload.get('experts', payload)
    if mask_mode not in experts:
        return None
    entry = experts[mask_mode]
    if isinstance(entry, dict):
        raw_classes = entry.get('eligible_classes')
    else:
        raw_classes = entry
    if raw_classes is None:
        raise ValueError("Competence entry for '{}' has no eligible_classes".format(mask_mode))
    classes = [int(c) for c in raw_classes]
    if len(classes) != len(set(classes)):
        raise ValueError("Duplicate class ids in competence entry '{}'".format(mask_mode))
    if num_classes is not None and any(c < 0 or c >= num_classes for c in classes):
        raise ValueError("Out-of-range class id in competence entry '{}'".format(mask_mode))
    if not classes:
        raise ValueError("Competence entry '{}' is empty".format(mask_mode))
    return sorted(classes)
