"""Bench2Dex <-> ViTacFormer data layout (multi_iiwa7_with_sharpa).

ViTacFormer's model is hard-coded for 58-D joints, 6 qpos history frames (348-D), 4 cameras,
18 tactile frames of 120-D (60-D wrench + 60-D relative) and 100-step chunks.  Bench2Dex has
2 x 7 iiwa joints + 2 x 22 Sharpa joints = 58 (no neck), so every width fits; only the order
and the hand split (22 instead of ViTacFormer's 21 + 2 neck) differ.

Joint order fed to the model: right arm (7) | right hand (22) | left arm (7) | left hand (22),
each group in the order the joints appear in robot/joint_names.  Right-side joints carry the
``multi_`` prefix in Bench2Dex.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

STATE_DIM = 58
SPLITS = (7, 22, 7, 22)

# ViTacFormer camera slot -> Bench2Dex camera id (head stereo L/R, right wrist, left wrist).
CAMERAS = (
    ("head_left", "cam_stereo_left"),
    ("head_right", "cam_stereo_right"),
    ("right_wrist", "cam_wrist_right"),
    ("left_wrist", "cam_wrist_left"),
)


def _groups(names: Sequence[str]) -> list[list[int]]:
    right_arm = [i for i, n in enumerate(names) if n.startswith("multi_A")]
    right_hand = [i for i, n in enumerate(names) if n.startswith("multi_right_")]
    left_arm = [i for i, n in enumerate(names) if n.startswith("A")]
    left_hand = [i for i, n in enumerate(names) if n.startswith("left_")]
    groups = [right_arm, right_hand, left_arm, left_hand]
    if [len(g) for g in groups] != list(SPLITS):
        raise ValueError(f"unexpected joint groups {[len(g) for g in groups]} for {list(names)}")
    return groups


def joint_permutation(names: Sequence[str]) -> np.ndarray:
    """Indices p such that x_vitac = x_b2d[..., p]."""
    return np.concatenate([np.asarray(g) for g in _groups(names)])


def vitac_joint_names(names: Sequence[str]) -> list[str]:
    return [names[i] for i in joint_permutation(names)]


def f6_to_vitac(f6: np.ndarray) -> np.ndarray:
    """[..., 10, 6] fingertip wrench in T-Rex order (left, right) x (thumb..pinky)
    -> [..., 60] in ViTacFormer order (right, left) x (thumb..little) x (force 3, torque 3)."""
    f6 = np.asarray(f6)
    return np.concatenate([f6[..., 5:, :], f6[..., :5, :]], axis=-2).reshape(*f6.shape[:-2], 60)
