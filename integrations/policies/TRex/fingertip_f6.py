"""Simulated fingertip F6 for T-Rex: PhysX contact wrench on the 10 Sharpa elastomer pads.

T-Rex was pre-trained on real Sharpa Wave fingertip sensors that report, per fingertip,
a 6-axis wrench ``(Fx, Fy, Fz, Mx, My, Mz)`` in the pad frame.  In Isaac Sim the same
quantity comes from contact sensors on the ``*_elastomer`` bodies, filtered against the
task objects (friction forces and contact points need explicit filter prims):

  F = sum over objects (normal + friction force)
  M = sum over objects (contact point - pad origin) x force
  both rotated into the elastomer body frame.

The elastomer body frame already matches the real sensor axes (pressing gives +Fy/+Fz,
Mx <= 0, two-sided Fx / My / Mz in both), so calibration is a per-axis, sign-wise scale
that maps the simulated contact-time q01/q99 onto the real-sensor q01/q99 the checkpoint
normalizes with (``fit_calibration``; stored as ``sim_f6`` in the stats JSON).

Timing: a wrench is averaged over the physics steps of one 20 Hz frame and belongs to
the state those steps end in.  ``replay_f6.py`` records frame t *after* executing
``commanded[t]`` (= recorded state t+1), so ``align_to_frames`` shifts it by one.

Layout follows T-Rex: (left, right) x (thumb, index, middle, ring, pinky).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
# Bench2Dex right-hand links carry a multi_ prefix.
TIP_BODIES = tuple(f"left_{f}_elastomer" for f in FINGERS) + tuple(f"multi_right_{f}_elastomer" for f in FINGERS)
N_FINGERS = len(TIP_BODIES)
F6_DIM = 6 * N_FINGERS
CONTACT_N = 0.1  # N; |normal| above this counts as contact


def quat_rotate_inv(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate world vectors v [..., 3] into the frame of wxyz quaternions q [..., 4]."""
    w, xyz = q[..., :1], -q[..., 1:]
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def wrench_body(normal_w, friction_w, point_w, body_pos_w, body_quat_w) -> np.ndarray:
    """Per-pad wrench in the elastomer body frame.

    normal_w / friction_w / point_w: [..., 10, M, 3] per filter object (point NaN if no contact);
    body_pos_w [..., 10, 3], body_quat_w [..., 10, 4] (wxyz).  Returns [..., 10, 6].
    """
    pair = np.asarray(normal_w) + np.asarray(friction_w)
    r = np.nan_to_num(np.asarray(point_w) - np.asarray(body_pos_w)[..., None, :])
    torque = np.cross(r, pair).sum(axis=-2)
    force = pair.sum(axis=-2)
    return np.concatenate([quat_rotate_inv(body_quat_w, force), quat_rotate_inv(body_quat_w, torque)], axis=-1)


def normal_magnitude(normal_w) -> np.ndarray:
    """[..., 10] |sum of normal forces| (contact test: > CONTACT_N)."""
    return np.linalg.norm(np.asarray(normal_w).sum(axis=-2), axis=-1)


def align_to_frames(x: np.ndarray) -> np.ndarray:
    """Shift replay_f6 records (frame t = state t+1) onto recorded frames: out[t] = x[t-1], out[0] = 0."""
    out = np.zeros_like(x)
    out[1:] = x[:-1]
    return out


def fit_calibration(f6: np.ndarray, contact: np.ndarray, real_q01, real_q99) -> dict[str, list[float]]:
    """Per-axis sign-wise scales mapping simulated F6 onto the real-sensor range.

    f6 [N, 10, 6] raw simulated wrench, contact [N, 10] bool, real_q01/q99 [60] or [10, 6].
    Fingers are pooled (several pads barely touch anything in a task); the target is the
    median over fingers of the real q99 (positive side) and |q01| (negative side).
    """
    f6 = np.asarray(f6, np.float64)
    q01 = np.asarray(real_q01, np.float64).reshape(N_FINGERS, 6)
    q99 = np.asarray(real_q99, np.float64).reshape(N_FINGERS, 6)
    vals = f6[np.asarray(contact, bool)]  # [n_contact, 6]
    pos, neg = [], []
    for axis in range(6):
        v = vals[:, axis]
        hi = float(np.quantile(v[v > 0], 0.99)) if (v > 0).any() else 0.0
        lo = float(np.quantile(-v[v < 0], 0.99)) if (v < 0).any() else 0.0
        pos.append(float(np.median(q99[:, axis])) / hi if hi > 0 else 1.0)
        neg.append(float(np.median(np.abs(q01[:, axis]))) / lo if lo > 0 else 1.0)
    return {"pos": pos, "neg": neg}


def calibrate(f6: np.ndarray, cal: Mapping[str, Sequence[float]]) -> np.ndarray:
    """Apply ``fit_calibration`` scales to [..., 10, 6] raw F6."""
    f6 = np.asarray(f6, np.float32)
    pos = np.asarray(cal["pos"], np.float32)
    neg = np.asarray(cal["neg"], np.float32)
    return np.where(f6 >= 0, f6 * pos, f6 * neg).astype(np.float32)


def find_tip_prims(robot_prim_path: str) -> list[str]:
    """USD paths of the 10 elastomer bodies under the robot prim (T-Rex order)."""
    import omni.usd
    from pxr import Usd

    stage = omni.usd.get_context().get_stage()
    found = {p.GetName(): str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath(robot_prim_path))
             if p.GetName() in TIP_BODIES}
    missing = [b for b in TIP_BODIES if b not in found]
    if missing:
        raise KeyError(f"no elastomer prims {missing} under {robot_prim_path}")
    return [found[b] for b in TIP_BODIES]


class FingertipF6Rig:
    """Contact sensors on the 10 elastomer pads.  Build before ``sim.reset()``; call
    ``initialize_after_reset(robot)`` after it, ``update(dt)`` after every physics step and
    ``capture()`` once per policy frame (mean raw wrench [10, 6] since the last capture)."""

    def __init__(self, robot_prim_path: str, filter_prim_paths: Sequence[str], max_contacts: int = 32) -> None:
        import isaaclab.sim as sim_utils
        from isaaclab.sensors import ContactSensor, ContactSensorCfg

        self.filters = list(filter_prim_paths)
        if not self.filters:
            raise ValueError("FingertipF6Rig needs at least one filter (task object) prim")
        self.tip_paths = find_tip_prims(robot_prim_path)
        self.sensors = []
        for path in self.tip_paths:
            sim_utils.activate_contact_sensors(path, threshold=0.0)
            self.sensors.append(ContactSensor(ContactSensorCfg(
                prim_path=path, update_period=0.0, filter_prim_paths_expr=self.filters,
                track_contact_points=True, track_friction_forces=True,
                max_contact_data_count_per_prim=max_contacts,
            )))
        self._robot = None
        self._tip_idx = None
        self._reset_acc()

    def initialize_after_reset(self, robot) -> None:
        self._robot = robot
        self._tip_idx = [list(robot.body_names).index(b) for b in TIP_BODIES]
        self._reset_acc()

    def _reset_acc(self) -> None:
        m = len(self.filters)
        self._n = np.zeros((N_FINGERS, m, 3))
        self._f = np.zeros((N_FINGERS, m, 3))
        self._p = np.zeros((N_FINGERS, m, 3))
        self._pc = np.zeros((N_FINGERS, m, 1))
        self._steps = 0

    def update(self, dt: float) -> None:
        for i, s in enumerate(self.sensors):
            s.update(dt, force_recompute=True)
            d = s.data
            self._n[i] += d.force_matrix_w[0, 0].cpu().numpy()
            self._f[i] += d.friction_forces_w[0, 0].cpu().numpy()
            p = d.contact_pos_w[0, 0].cpu().numpy()
            ok = np.isfinite(p).all(-1, keepdims=True)
            self._p[i] += np.where(ok, p, 0.0)
            self._pc[i] += ok
        self._steps += 1

    def capture(self) -> dict[str, Any]:
        """Mean contact data since the last capture -> {"f6": [10, 6] raw, "fn": [10]}."""
        k = max(self._steps, 1)
        normal, friction = self._n / k, self._f / k
        point = np.where(self._pc > 0, self._p / np.maximum(self._pc, 1), np.nan)
        pos = self._robot.data.body_pos_w[0, self._tip_idx].cpu().numpy()
        quat = self._robot.data.body_quat_w[0, self._tip_idx].cpu().numpy()
        out = {"f6": wrench_body(normal, friction, point, pos, quat).astype(np.float32),
               "fn": normal_magnitude(normal).astype(np.float32)}
        self._reset_acc()
        return out
