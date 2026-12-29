"""Simulated fingertip wrench (F6) from Isaac contact-sensor records (``replay_f6.py`` output).

``F = sum over objects (normal + friction force)``, ``M = sum over objects (contact point - pad origin) x force``,
both rotated into the elastomer body frame. Pads: (left, right) x (thumb .. pinky).
"""

from __future__ import annotations

import numpy as np


def quat_rotate_inv(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate world vectors ``v [..., 3]`` into the frame of wxyz quaternions ``q [..., 4]``."""
    w, xyz = q[..., :1], -q[..., 1:]
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def wrench_body(normal_w, friction_w, point_w, body_pos_w, body_quat_w) -> np.ndarray:
    """Per-pad wrench in the elastomer frame. Inputs ``[..., 10, M, 3]`` per filter object; returns ``[..., 10, 6]``."""
    pair = np.asarray(normal_w) + np.asarray(friction_w)
    r = np.nan_to_num(np.asarray(point_w) - np.asarray(body_pos_w)[..., None, :])
    torque = np.cross(r, pair).sum(axis=-2)
    force = pair.sum(axis=-2)
    return np.concatenate([quat_rotate_inv(body_quat_w, force), quat_rotate_inv(body_quat_w, torque)], axis=-1)


def normal_magnitude(normal_w) -> np.ndarray:
    """``[..., 10]`` magnitude of the summed normal force (contact label)."""
    return np.linalg.norm(np.asarray(normal_w).sum(axis=-2), axis=-1)


def align_to_frames(x: np.ndarray) -> np.ndarray:
    """Shift replay records (frame t = state t+1) onto recorded frames: ``out[t] = x[t-1]``, ``out[0] = 0``."""
    out = np.zeros_like(x)
    out[1:] = x[:-1]
    return out
