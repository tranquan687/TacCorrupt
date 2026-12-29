"""ViTacFormer policy for the Bench2Dex policy server (script/policy_model_server.py).

Loads a train_b2d.py run directory and keeps the inputs the model was trained on, at the 20 Hz
policy rate: 6 qpos frames 2 apart, 18 fingertip-wrench frames, the current 4 camera images.
The client calls get_action when its action queue is empty and update_obs otherwise, so every
policy step reaches the history buffers.

Two execution modes:
  temporal_agg: true   return one action per step: ACT temporal ensembling over the chunks that
                       cover this step (weights exp(-k * age), k = temporal_agg_k).  By default
                       (ACT) the model is queried every step, every chunk still covering the step
                       is averaged and the oldest weighs most.  ViTacFormer's own deploy
                       (inference.py, 60 Hz data, chunk 100 = 1.67 s) queries every 0.1 s and
                       averages the ~17 chunks of the last 1.67 s, newest weighing most: at 20 Hz
                       temporal_agg_every 2, temporal_agg_window 34, temporal_agg_newest_first true.
  temporal_agg: false  query every exec_horizon steps, return that many actions of the chunk

Actions are absolute joint targets in the client's joint order.  The tactile runner always runs
with active DOF: it sends and expects the 54 actuated joints (robots/active_dof_maps.yml); the 4
inactive ones (thumb_MCP_AA, pinky_CMC) are filled with 0 for the model (as in policy/DeCAL) and
dropped from the returned actions.  The
fingertip wrench comes from the client as raw (uncalibrated) sim F6 [10, 6], which is what
prepare_cache.py trained on; run the client with TREX_FINGERTIP_F6=1.
"""

from __future__ import annotations

import json
import os
import pickle
import sys
from collections import deque
from typing import Any

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import b2d_dataset as b2d  # noqa: E402
from layout import CAMERAS, f6_to_vitac, joint_permutation  # noqa: E402
from train_b2d import import_upstream  # noqa: E402


def _as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _rgb(root: dict, cam: str) -> np.ndarray:
    entry = root.get(cam)
    if not isinstance(entry, dict) or entry.get("rgb") is None:
        raise KeyError(f"observation is missing camera {cam}")
    arr = np.asarray(entry["rgb"])
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
    return arr[..., :3]


class ViTacFormerPolicy:
    def __init__(self, usr_args: dict[str, Any]) -> None:
        import torch

        ckpt = usr_args["checkpoint_path"]
        run_dir = ckpt if os.path.isdir(ckpt) else os.path.dirname(ckpt)
        if os.path.isdir(ckpt):
            ckpt = os.path.join(ckpt, "policy_last.ckpt")
        ie = import_upstream(usr_args.get("vitac_root") or os.environ.get("VITAC_ROOT", "ViTacFormer"))

        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.policy_config = dict(state["policy_config"])
        self.use_tactile = bool(self.policy_config["use_tactile"])
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy = ie.make_policy("ACT", self.policy_config)
        self.policy.load_state_dict(ie.extract_model_state_dict(state))
        self.policy.to(self.device).eval()
        with open(os.path.join(run_dir, "normalize.pkl"), "rb") as f:
            self.normalizer = pickle.load(f).to(self.device)
        with open(os.path.join(run_dir, "joint_names.json")) as f:
            self.perm = joint_permutation(json.load(f))
        self.inv_perm = np.argsort(self.perm)
        self.chunk = int(self.policy_config["num_queries"])
        # Active DOF: the client vector holds the actuated joints only, in runtime (= joint_names.json)
        # order.
        self.active = None
        if _as_bool(usr_args.get("use_active_dof"), True) and usr_args.get("robot_key"):
            from robots.active_dof_utils import get_active_dof_info

            with open(os.path.join(run_dir, "joint_names.json")) as f:
                names = json.load(f)
            active = set(get_active_dof_info(usr_args["robot_key"]).active_joint_names)
            if len(active) != len(names):
                self.active = np.array([i for i, n in enumerate(names) if n in active])
                print(f"[vitac] active DOF: {len(active)} of {len(names)} joints, "
                      f"inactive held at 0: {[n for n in names if n not in active]}", flush=True)

        self.temporal_agg = _as_bool(usr_args.get("temporal_agg"), True)
        self.agg_k = float(usr_args.get("temporal_agg_k") or 0.01)
        self.exec_horizon = max(1, min(int(usr_args.get("exec_horizon") or 20), self.chunk))
        self.agg_every = max(1, int(usr_args.get("temporal_agg_every") or 1))
        self.agg_window = max(self.agg_every, min(int(usr_args.get("temporal_agg_window") or self.chunk), self.chunk))
        self.agg_newest_first = _as_bool(usr_args.get("temporal_agg_newest_first"), False)
        self.zero_tactile = _as_bool(usr_args.get("zero_tactile"), False)
        print(f"[vitac] {ckpt} tactile={self.use_tactile} temporal_agg={self.temporal_agg} "
              f"(k={self.agg_k} every={self.agg_every} window={self.agg_window} "
              f"newest_first={self.agg_newest_first}) exec_horizon={self.exec_horizon} device={self.device}",
              flush=True)
        self.reset_model()

    def _dump_f6_log(self) -> None:
        """VITAC_F6_LOG_DIR: save the raw client F6 / qpos of the current episode (diagnostics)."""
        log = getattr(self, "_f6_log", None)
        if log and log["f6"]:
            np.savez(os.path.join(self._f6_log_dir, f"episode_{self._f6_log_ep:03d}.npz"),
                     f6=np.stack(log["f6"]), qpos=np.stack(log["qpos"]))

    def reset_model(self) -> None:
        self._f6_log_dir = os.environ.get("VITAC_F6_LOG_DIR")
        if self._f6_log_dir:
            os.makedirs(self._f6_log_dir, exist_ok=True)
            self._dump_f6_log()
            self._f6_log_ep = getattr(self, "_f6_log_ep", -1) + 1
            self._f6_log = {"f6": [], "qpos": []}
        self._qpos = deque(maxlen=(b2d.HIST - 1) * b2d.HIST_STRIDE + 1)
        self._f6 = deque(maxlen=b2d.TAC_HIST)
        self._t = -1              # policy step of the latest observation
        self._chunks = []         # temporal_agg: (query step, [chunk, 58] absolute vitac-order)
        self._queue = 0           # chunked mode: actions still queued on the client

    # -- observations ------------------------------------------------------------
    def _observe(self, obs: dict[str, Any]) -> None:
        ja = obs.get("joint_action", {})
        q = np.asarray(ja.get("vector", ja.get("qpos")), dtype=np.float32).reshape(-1)
        if self.active is not None and q.shape[0] == len(self.active):
            full = np.zeros(len(self.perm), np.float32)
            full[self.active] = q
            q = full
        if q.shape[0] != len(self.perm):
            raise ValueError(f"expected the full {len(self.perm)}-D joint vector, got {q.shape[0]}")
        self._qpos.append(q[self.perm])
        if self.use_tactile:
            raw = obs.get("tactile_f6")
            if raw is None:
                raise KeyError("ViTacFormer with tactile needs observation['tactile_f6']: run the client "
                               "with TREX_FINGERTIP_F6=1")
            f6 = f6_to_vitac(np.asarray(raw, np.float32).reshape(10, 6))
            if self._f6_log_dir:
                self._f6_log["f6"].append(np.asarray(raw, np.float32).reshape(10, 6))
                self._f6_log["qpos"].append(q)
                if len(self._f6_log["f6"]) % 50 == 0:
                    self._dump_f6_log()
            self._f6.append(np.zeros_like(f6) if self.zero_tactile else f6)
        self._t += 1

    def update_obs(self, obs: dict[str, Any]) -> None:
        self._observe(obs)
        self._queue = max(0, self._queue - 1)

    # -- inference ---------------------------------------------------------------
    def _history(self, buf: deque, n: int, stride: int) -> np.ndarray:
        """Last n entries `stride` apart, repeating the oldest frame before the episode start."""
        items = list(buf)
        idx = np.clip(np.arange(len(items) - 1 - (n - 1) * stride, len(items), stride), 0, len(items) - 1)
        return np.stack([items[i] for i in idx])

    def _infer(self, obs: dict[str, Any]) -> np.ndarray:
        """[chunk, 58] absolute joint targets in ViTacFormer order."""
        import torch

        norm = self.normalizer
        qpos_hist = self._history(self._qpos, b2d.HIST, b2d.HIST_STRIDE)
        qpos = norm[b2d.QPOS_KEY].normalize(torch.from_numpy(qpos_hist).to(self.device)[None]).reshape(1, -1)
        root = obs.get("observation", obs)
        image = np.stack([b2d.preprocess_bgr(cv2.cvtColor(_rgb(root, src), cv2.COLOR_RGB2BGR))
                          for _, src in CAMERAS])
        image = torch.from_numpy(image).to(self.device)[None]
        tactile = None
        if self.use_tactile:
            w = self._history(self._f6, b2d.TAC_HIST, 1)
            tac = np.concatenate([w, w - w[:1]], axis=-1).astype(np.float32)
            tactile = norm[b2d.TAC_KEY].normalize(torch.from_numpy(tac).to(self.device)[None]).reshape(1, -1)
        with torch.inference_mode():  # the normalizer's stats are parameters: keep them out of autograd
            a_hat = self.policy(qpos, image, tactile=tactile)
            rel = norm[b2d.ACTION_KEY].unnormalize(a_hat)[0].float().cpu().numpy()
        return rel + qpos_hist[-1]

    def get_action(self, obs: dict[str, Any]) -> np.ndarray:
        self._observe(obs)
        if self.temporal_agg:
            if not self._chunks or self._t - self._chunks[-1][0] >= self.agg_every:
                self._chunks.append((self._t, self._infer(obs)))
            self._chunks = [(s, c) for s, c in self._chunks if self._t - s < self.agg_window]
            acts = np.stack([c[self._t - s] for s, c in self._chunks])          # oldest first
            w = np.exp(-self.agg_k * np.arange(len(acts)))
            if self.agg_newest_first:
                w = w[::-1]
            action = (w[:, None] * acts).sum(0) / w.sum()
            return self._client(action[self.inv_perm][None])
        chunk = self._infer(obs)[: self.exec_horizon]
        self._queue = len(chunk) - 1
        return self._client(chunk[:, self.inv_perm])

    def _client(self, actions: np.ndarray) -> np.ndarray:
        """[n, 58] client-order targets -> the vector the client expects (active joints only)."""
        if self.active is not None:
            actions = actions[:, self.active]
        return actions.astype(np.float32)


def get_model(usr_args: dict[str, Any]) -> ViTacFormerPolicy:
    return ViTacFormerPolicy(usr_args)


def reset_model(model: ViTacFormerPolicy) -> None:
    model.reset_model()
