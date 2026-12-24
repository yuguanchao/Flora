"""Deterministic body-part masks for the NTU-60 25-joint skeleton.

The raw NTU-60 coordinate tensor in ``Feeder.load_data`` has shape
``[N, 3, T, 25, 2]`` after reshaping.  Missing joints are represented by zero
coordinates; the mask is applied to *both* person slots because NTU contains
two-person actions.

Joint order (Kinect v2 / NTU-60):
 0 SpineBase, 1 SpineMid, 2 Neck, 3 Head,
 4 ShoulderLeft, 5 ElbowLeft, 6 WristLeft, 7 HandLeft,
 8 ShoulderRight, 9 ElbowRight, 10 WristRight, 11 HandRight,
 12 HipLeft, 13 KneeLeft, 14 AnkleLeft, 15 FootLeft,
 16 HipRight, 17 KneeRight, 18 AnkleRight, 19 FootRight,
 20 SpineShoulder, 21 HandTipLeft, 22 ThumbLeft,
 23 HandTipRight, 24 ThumbRight.
"""

import numpy as np


NTU_MASKS = {
    "none": [],
    # Keep the upper body; zero hips and legs.
    "upper_only": [12, 13, 14, 15, 16, 17, 18, 19],
    "missing_left_arm": [4, 5, 6, 7, 21, 22],
    "missing_right_arm": [8, 9, 10, 11, 23, 24],
    "missing_left_leg": [12, 13, 14, 15],
    "missing_right_leg": [16, 17, 18, 19],
    # Keep SpineBase + hips + legs; zero head/torso/arms.
    "missing_upper_body": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 20, 21, 22, 23, 24],
    # Anchored fine-grained expert: always keep the shared anchor joints
    # {0,1,20, 5,9, 6,10, 13,17, 15,19}; the first anchored view removes only
    # lower-body non-anchor joints (both hips and both ankles), leaving the
    # knee/foot anchors and every upper-body optional joint visible.
    "anchored_upper": [12, 14, 16, 18],
}

# Shared anchors of the anchored fine-grained expert family (NTU 25-joint ids).
ANCHOR_JOINTS = [0, 1, 5, 6, 9, 10, 13, 15, 17, 19, 20]
ANCHOR_OPTIONAL_UPPER = [2, 3, 4, 7, 8, 11, 21, 22, 23, 24]
ANCHOR_OPTIONAL_LOWER = [12, 14, 16, 18]

# Side-agnostic single-arm mask: each sample randomly loses either the left or
# the right arm (using the numpy RNG seeded by utils.init_seed).  This is a
# data-augmentation mask for one expert that has seen both types of loss.
ONE_ARM_RANDOM_MODE = "missing_one_arm"
ONE_ARM_CHOICES = {
    "left": NTU_MASKS["missing_left_arm"],
    "right": NTU_MASKS["missing_right_arm"],
}


def validate_mask_mode(mask_mode):
    if mask_mode not in NTU_MASKS and mask_mode != ONE_ARM_RANDOM_MODE:
        raise ValueError(
            "Unknown mask_mode {!r}. Choose from: {}".format(
                mask_mode, ", ".join(list(NTU_MASKS) + [ONE_ARM_RANDOM_MODE])
            )
        )


def apply_part_mask_array(data, mask_mode):
    """Return a masked copy of a float array shaped [N, C, T, V, M]."""
    validate_mask_mode(mask_mode)
    if mask_mode == "none":
        return data
    masked = np.array(data, copy=True)
    if mask_mode == ONE_ARM_RANDOM_MODE:
        if masked.ndim != 5 or masked.shape[3] != 25:
            raise ValueError(
                "Expected [N, C, T, 25, M] after reshape, got {}".format(masked.shape)
            )
        n = masked.shape[0]
        side = np.random.randint(0, 2, size=n)
        for arm_idx, arm_name in enumerate(("left", "right")):
            rows = np.flatnonzero(side == arm_idx)
            if len(rows) == 0:
                continue
            joints = ONE_ARM_CHOICES[arm_name]
            # rows: (n_rows, 1), joints: (1, n_joints); the middle slices are
            # full axes C,T,M.  Assigning scalar zero modifies the original
            # masked array via advanced indexing.
            masked[rows[:, None], :, :, joints, :] = 0.0
        return masked
    joints = NTU_MASKS[mask_mode]
    if masked.ndim != 5 or masked.shape[3] != 25:
        raise ValueError(
            "Expected [N, C, T, 25, M] after reshape, got {}".format(masked.shape)
        )
    masked[:, :, :, joints, :] = 0.0
    return masked
