"""iiwa7 arm kinematics + T-Rex 62-D end-effector action space for Bench2Dex.

T-Rex's native layout is per arm 9-D EEF pose (xyz + first two rotation-matrix
columns) + 22 hand joints, left then right (62-D).  Actions are *delta-base*:
the arm part of chunk step k is the target pose relative to the EEF pose at the
chunk start, expressed in that pose's own frame (T-Rex utils/
gen_json_tac_deltabase_eef_bimanual_parallel.py); hands are absolute targets.
At eval the delta is resolved back to joint targets by differential IK, warm-
started from the previous solution (T-Rex hardware_code/eval/eval_trex_async.py).

Pure numpy (used by the converter in the Isaac env and by the deploy adapter in
the T-Rex env).  The chain is read from the left-arm URDF; both iiwa arms share
it, each expressed in its own ``link_0`` frame.  EEF = the Sharpa hand base
(``*_hand_C_MC``: link_7 + 3.5 cm, no rotation).
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET

import numpy as np

ARM_JOINTS = ("A1", "A2", "A3", "A4", "A5", "A6", "A7")
EEF_JOINT = "iiwa7_sharpa_wrist"
# T-Rex / Sharpa Wave hand order (T-Rex hardware_code/teleop/robot_descriptions.py).
HAND_JOINTS = (
    "thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE", "thumb_MCP_AA", "thumb_IP",
    "index_MCP_FE", "index_MCP_AA", "index_PIP", "index_DIP",
    "middle_MCP_FE", "middle_MCP_AA", "middle_PIP", "middle_DIP",
    "ring_MCP_FE", "ring_MCP_AA", "ring_PIP", "ring_DIP",
    "pinky_CMC", "pinky_MCP_FE", "pinky_MCP_AA", "pinky_PIP", "pinky_DIP",
)
# Bench2Dex joint names per side: left arm joints are bare, the right arm is the "multi_" copy.
SIDE_ARM = {"left": [j for j in ARM_JOINTS], "right": [f"multi_{j}" for j in ARM_JOINTS]}
SIDE_HAND = {"left": [f"left_{j}" for j in HAND_JOINTS], "right": [f"multi_right_{j}" for j in HAND_JOINTS]}
EEF62_DIM = 62

_DEFAULT_URDF = os.environ.get("IIWA_URDF") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
    "dex2bench_dataset", "Robots_p", "kuka+sharpa", "iiwa7_with_sharpa_left.urdf")


# -- small SE(3)/SO(3) helpers ------------------------------------------------------
def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axis_angle(axis, q):
    x, y, z = axis
    c, s, v = np.cos(q), np.sin(q), 1 - np.cos(q)
    return np.array([[c + x * x * v, x * y * v - z * s, x * z * v + y * s],
                     [y * x * v + z * s, c + y * y * v, y * z * v - x * s],
                     [z * x * v - y * s, z * y * v + x * s, c + z * z * v]])


def rot_log(R):
    """SO(3) log as a rotation vector."""
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = np.arccos(c)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-6:
        return 0.5 * w
    if np.pi - th < 1e-4:  # near pi: axis from the symmetric part
        k = np.argmax(np.diag(R))
        a = R[:, k] + np.eye(3)[k]
        return th * a / np.linalg.norm(a)
    return th / (2 * np.sin(th)) * w


def rot6d_to_matrix(v):
    """T-Rex convention: two columns, Gram-Schmidt (eval_trex_async.rot6d_to_matrix)."""
    e1 = v[0:3] / np.linalg.norm(v[0:3])
    u2 = v[3:6] - np.dot(e1, v[3:6]) * e1
    e2 = u2 / np.linalg.norm(u2)
    return np.column_stack((e1, e2, np.cross(e1, e2)))


def pose_to_9d(T):
    return np.concatenate([T[:3, 3], T[:3, 0], T[:3, 1]])


def pose9d_to_matrix(v):
    T = np.eye(4)
    T[:3, :3] = rot6d_to_matrix(v[3:9])
    T[:3, 3] = v[:3]
    return T


def delta_9d(T_base, T_target):
    """compute_chunk_delta_pose of T-Rex: target in the base pose's frame."""
    Rb, tb = T_base[:3, :3], T_base[:3, 3]
    Rd = Rb.T @ T_target[:3, :3]
    return np.concatenate([Rb.T @ (T_target[:3, 3] - tb), Rd[:, 0], Rd[:, 1]])


def apply_delta_9d(T_base, d):
    T = np.eye(4)
    T[:3, :3] = T_base[:3, :3] @ rot6d_to_matrix(d[3:9])
    T[:3, 3] = T_base[:3, 3] + T_base[:3, :3] @ d[:3]
    return T


def savgol_weights(n: int, order: int = 2) -> np.ndarray:
    """Centered Savitzky-Golay smoothing weights (window n, odd)."""
    x = np.arange(n) - n // 2
    return np.linalg.pinv(np.vander(x, order + 1, increasing=True))[0]


def smooth_pose9_path(poses, weights) -> np.ndarray:
    """Zero-phase filter of a pose9 path [T, 9] (positions, and rotation matrices projected back
    onto SO(3)); returns the T - len(weights) + 1 fully supported centers."""
    n = len(weights)
    T = np.stack([pose9d_to_matrix(p) for p in poses])
    out = []
    for t in range(len(T) - n + 1):
        M = np.tensordot(weights, T[t:t + n], axes=1)
        U, _, Vt = np.linalg.svd(M[:3, :3])
        M[:3, :3] = U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt
        M[3] = [0, 0, 0, 1]
        out.append(pose_to_9d(M))
    return np.asarray(out)


# -- arm chain -------------------------------------------------------------------------
class IiwaArm:
    def __init__(self, urdf_path: str | None = None):
        root = ET.parse(urdf_path or _DEFAULT_URDF).getroot()
        joints = {j.get("name"): j for j in root.findall("joint")}
        self.origins, self.axes, self.lower, self.upper = [], [], [], []
        for name in ARM_JOINTS + (EEF_JOINT,):
            j = joints[name]
            o = j.find("origin")
            T = np.eye(4)
            T[:3, :3] = _rpy(*[float(x) for x in (o.get("rpy") or "0 0 0").split()])
            T[:3, 3] = [float(x) for x in (o.get("xyz") or "0 0 0").split()]
            self.origins.append(T)
            if name != EEF_JOINT:
                ax = np.array([float(x) for x in j.find("axis").get("xyz").split()])
                self.axes.append(ax / np.linalg.norm(ax))
                lim = j.find("limit")
                self.lower.append(float(lim.get("lower")))
                self.upper.append(float(lim.get("upper")))
        self.lower, self.upper = np.array(self.lower), np.array(self.upper)

    def fk(self, q, with_jacobian: bool = False):
        """EEF pose (4x4, in link_0) and optionally the 6x7 geometric Jacobian [v; w]."""
        T = np.eye(4)
        z, p = [], []
        for i in range(7):
            T = T @ self.origins[i]
            z.append(T[:3, :3] @ self.axes[i])
            p.append(T[:3, 3].copy())
            R = np.eye(4)
            R[:3, :3] = _axis_angle(self.axes[i], q[i])
            T = T @ R
        T = T @ self.origins[7]
        if not with_jacobian:
            return T
        J = np.zeros((6, 7))
        for i in range(7):
            J[:3, i] = np.cross(z[i], T[:3, 3] - p[i])
            J[3:, i] = z[i]
        return T, J

    def ik(self, T_target, q_init, iters: int = 30, damping: float = 1e-3,
           tol_pos: float = 1e-4, tol_rot: float = 1e-3, rot_weight: float = 0.5,
           q_ref=None, posture_gain: float = 0.0):
        """Damped-least-squares IK from q_init (warm start); joint limits enforced.
        With q_ref, each call also moves about posture_gain of the way toward q_ref inside the
        null space of the EEF task (posture_gain / iters per iteration), so the 7th DoF (elbow)
        stays near a nominal posture instead of drifting step after step (the posture task of
        T-Rex's PinkLocalIK).  Applying the full gain at every iteration pulled the arm almost all
        the way to q_ref in a single call: near the wrist singularity (A6 ~ 0), where the null
        space turns quickly, that made the joint targets jump 0.2-0.4 rad in one step and the
        speed-limited sim arm swing the wrist up to ~12 cm off its path (milk-box lift on t26).
        Returns (q, pos_err_m, rot_err_rad)."""
        q = np.clip(np.asarray(q_init, dtype=np.float64).copy(), self.lower, self.upper)
        W = np.diag([1, 1, 1, rot_weight, rot_weight, rot_weight])
        for _ in range(iters):
            T, J = self.fk(q, with_jacobian=True)
            e = np.concatenate([T_target[:3, 3] - T[:3, 3], rot_log(T_target[:3, :3] @ T[:3, :3].T)])
            converged = np.linalg.norm(e[:3]) < tol_pos and np.linalg.norm(e[3:]) < tol_rot
            if converged and q_ref is None:
                break
            Jw, ew = W @ J, W @ e
            Jpinv = Jw.T @ np.linalg.inv(Jw @ Jw.T + damping * np.eye(6))
            dq = Jpinv @ ew
            if q_ref is not None and posture_gain > 0:
                dq = dq + (np.eye(7) - Jpinv @ Jw) @ (posture_gain / iters * (np.asarray(q_ref) - q))
            q = np.clip(q + dq, self.lower, self.upper)
            if converged and np.abs(dq).max() < 1e-5:
                break
        T = self.fk(q)
        return q, float(np.linalg.norm(T_target[:3, 3] - T[:3, 3])), \
            float(np.linalg.norm(rot_log(T_target[:3, :3] @ T[:3, :3].T)))


# -- 58-D Bench2Dex joint vector <-> T-Rex 62-D --------------------------------------
class Eef62Mapper:
    """Maps between Bench2Dex joint vectors (given their joint-name order) and T-Rex's
    62-D [L arm 9 | L hand 22 | R arm 9 | R hand 22]."""

    def __init__(self, joint_names, urdf_path: str | None = None, ik_limits: dict | None = None,
                 posture: dict | None = None, posture_gain: float = 0.2, absolute: bool = False):
        """ik_limits: {"left": (lo[7], hi[7]), "right": ...} -- the joint range seen in the teleop
        data (stats meta "ik_limits").  IK is confined to it: the simulated arms go past the
        URDF/USD limits (A4 to -2.71 vs -2.09), and the URDF range on the other side lets IK pass
        through the straight-elbow singularity (A4 = 0) into an arm posture never seen in the
        data (closed-loop failure of the first eef62 eval).
        posture: {"left": q_mean[7], ...} -- nominal posture (stats meta "posture") that IK pulls
        toward in the null space of the EEF task."""
        names = [str(n) for n in joint_names]
        pos = {n: i for i, n in enumerate(names)}
        self.arm_idx = {s: np.array([pos[n] for n in SIDE_ARM[s]]) for s in ("left", "right")}
        self.hand_idx = {s: np.array([pos.get(n, -1) for n in SIDE_HAND[s]]) for s in ("left", "right")}
        self.dim = len(names)
        self.arms = {}
        for s in ("left", "right"):
            arm = IiwaArm(urdf_path)
            if ik_limits and s in ik_limits:
                arm.lower, arm.upper = (np.asarray(x, dtype=np.float64) for x in ik_limits[s])
            self.arms[s] = arm
        self.arm = self.arms["left"]  # same chain for both sides (FK only)
        self.posture = {s: np.asarray(posture[s], dtype=np.float64) for s in posture} if posture else {}
        self.posture_gain = posture_gain
        # absolute=True: chunk arm parts are absolute EEF targets (eef62abs) instead of deltas
        # from the chunk-start pose -- errors no longer compound from chunk to chunk.
        self.absolute = absolute

    def eef_poses(self, q):
        return {s: self.arms[s].fk(np.asarray(q)[self.arm_idx[s]]) for s in ("left", "right")}

    def _hand(self, q, s, fill=0.0):
        idx = self.hand_idx[s]
        out = np.full(22, fill, dtype=np.float64)
        out[idx >= 0] = np.asarray(q)[idx[idx >= 0]]
        return out

    def state62(self, q):
        """Absolute 62-D state of joint vector q (missing hand joints -> 0)."""
        P = self.eef_poses(q)
        return np.concatenate([pose_to_9d(P["left"]), self._hand(q, "left"),
                               pose_to_9d(P["right"]), self._hand(q, "right")])

    def delta_chunk62(self, q_base, q_targets):
        """Delta-base action chunk [K, 62]: arm targets relative to FK(q_base)."""
        B = self.eef_poses(q_base)
        out = []
        for qt in q_targets:
            P = self.eef_poses(qt)
            out.append(np.concatenate([delta_9d(B["left"], P["left"]), self._hand(qt, "left"),
                                       delta_9d(B["right"], P["right"]), self._hand(qt, "right")]))
        return np.asarray(out)

    def abs_chunk62(self, q_targets):
        """Absolute-target action chunk [K, 62] (eef62abs): the state62 of each target."""
        return np.asarray([self.state62(qt) for qt in q_targets])

    def chunk_to_joints(self, chunk62, q_base, q_warm=None):
        """Resolve a chunk [K, 62] (delta-base, or absolute when self.absolute) to joint targets
        [K, dim] (dim = len(joint_names)),
        IK warm-started step to step from q_warm (default q_base).  Joints not covered by the
        62-D layout keep q_base's values.  Returns (targets, max_pos_err_m, max_rot_err_rad)."""
        q_base = np.asarray(q_base, dtype=np.float64)
        B = self.eef_poses(q_base)
        warm = {s: np.asarray(q_warm if q_warm is not None else q_base)[self.arm_idx[s]] for s in ("left", "right")}
        out, pe, re = [], 0.0, 0.0
        for a in np.asarray(chunk62, dtype=np.float64):
            q = q_base.copy()
            for s, off in (("left", 0), ("right", 31)):
                T = pose9d_to_matrix(a[off:off + 9]) if self.absolute else apply_delta_9d(B[s], a[off:off + 9])
                qa, ep, er = self.arms[s].ik(T, warm[s], q_ref=self.posture.get(s),
                                             posture_gain=self.posture_gain if s in self.posture else 0.0)
                warm[s] = qa
                q[self.arm_idx[s]] = qa
                pe, re = max(pe, ep), max(re, er)
                idx = self.hand_idx[s]
                q[idx[idx >= 0]] = a[off + 9:off + 31][idx >= 0]
            out.append(q)
        return np.asarray(out), pe, re


def tracking_error56(state62, target62):
    """T-Rex compute_bimanual_tracking_error: per arm 3 local xyz + 3 axis-angle + 22 hand."""
    out = []
    for off in (0, 31):
        S, Tt = pose9d_to_matrix(state62[off:off + 9]), pose9d_to_matrix(target62[off:off + 9])
        Rs = S[:3, :3]
        out.append(np.concatenate([Rs.T @ (Tt[:3, 3] - S[:3, 3]), rot_log(Rs.T @ Tt[:3, :3]),
                                   target62[off + 9:off + 31] - state62[off + 9:off + 31]]))
    return np.concatenate(out)
