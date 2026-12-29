"""DeCAL policy for the Bench2Dex policy server (script/policy_model_server.py, decal env).

Each observation is turned into the same raw sample a LeRobot dataset item has (3 frames at
t - offset, t, t + offset for images / deform maps / force, the 58-D state, the task string) and
sent through the dataset's own transform chain (resize + pad, key remap, Qwen3-VL processor,
normalization with the checkpoint's stats.json, padding), so inference sees exactly the training
preprocessing.  The future frame is not known online: it repeats frame t (the model only reads
it as a training target).

The client calls get_action when its queue is empty and update_obs otherwise, so the history
buffers advance every 20 Hz policy step.  get_action returns exec_horizon absolute joint targets
in the client's joint order.  The tactile runner always runs with active DOF: it sends and expects
the 54 actuated joints (robots/active_dof_maps.yml); the 4 inactive ones (thumb_MCP_AA,
pinky_CMC) are filled with 0 for the model (their training values are ~0) and held at 0 by the
client.

chunk_blend_steps K (as in policy/TRex/deploy_policy.py): the first K actions of each new chunk
are cross-faded from the previous chunk's unexecuted remainder, weights 1/(K+1) .. K/(K+1).
Without it consecutive chunks meet with a ~5x larger target jump than a normal step.

Re-query diagnostics (defaults = normal deploy): noise_mode fresh draws new flow-matching noise per
query, episode reuses one noise for the whole episode, shift reuses the last noise moved forward by
exec_horizon (fresh draws for the new end).  obs_hold H (a multiple of exec_horizon) refreshes the
model input only every H steps; the queries in between re-sample from the held input and execute
chunk[off : off + exec_horizon], off = steps since the input was taken.  chunk_log_dir writes every
query's whole chunk (client order) to <dir>/chunks_<server start>_ep<k>.npz; with spread_seeds S, every
spread_every-th query also draws S extra chunks from the same input (the RNG and noise state are restored,
so the executed chunk and the rest of the episode are unchanged).

rtc (Real-Time Chunking, Black et al. 2025): each query's flow-matching sampling is guided so the new
chunk agrees with the previous chunk's unexecuted rest (shifted by exec_horizon): the first rtc_delay
actions are pinned (weight 1), the rest of the overlap gets the paper's exponentially decaying weight
(cut after rtc_soft actions when > 0), beyond the overlap the chunk is free.  Guidance in the model's
normalized action space, clipped at rtc_beta.  Synchronous sim: rtc_delay 0 = only the continuity
part (no inference latency emulated).  Needs action_mode abs, blend 0, obs_hold 0.

Needs the TacMap capture (always on in the tactile
runner) and the raw fingertip wrench (client with TREX_FINGERTIP_F6=1, TACTILE_MODE f6 or
deform_f6 in eval_tactile_channels.sh).
"""

from __future__ import annotations

import json
import os
import sys
from collections import deque
from types import SimpleNamespace
from typing import Any

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "TRex"))

import b2d_register as reg  # noqa: E402
import tacmap  # noqa: E402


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


class DeCALB2DPolicy:
    def __init__(self, usr_args: dict[str, Any]) -> None:
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.datasets.utils import cast_stats_to_numpy, load_json
        from lerobot.policies.DeCAL import DeCALPolicy
        from lerobot.policies.DeCAL.configuration_decal import DeCALDatasetConfig
        from lerobot.transforms.core import (
            hydrate_compose_field_transform,
            hydrate_delta_action_transform,
            hydrate_normalize_transform,
            hydrate_remap_image_key_transform,
        )
        from lerobot.utils.constants import PRETRAINED_MODEL_DIR

        ckpt = os.path.expanduser(usr_args["checkpoint_path"])
        if os.path.isdir(os.path.join(ckpt, PRETRAINED_MODEL_DIR)):
            ckpt = os.path.join(ckpt, PRETRAINED_MODEL_DIR)
        train_cfg = load_json(os.path.join(ckpt, "train_config.json"))
        self.action_mode = train_cfg["dataset"]["action_mode"]
        # The checkpoint saves {robot_type: dataset stats}; training normalized with the inner dict.
        stats = load_json(os.path.join(ckpt, "stats.json"))
        stats = cast_stats_to_numpy(stats.get(reg.ROBOT_TYPE, stats))
        if "observation.state" not in stats or "action" not in stats:
            raise KeyError(f"{ckpt}/stats.json has no observation.state / action stats")

        config = PreTrainedConfig.from_pretrained(ckpt)
        config.compile_model = False
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy = DeCALPolicy.from_pretrained(config=config, pretrained_name_or_path=ckpt, local_files_only=True)
        dtype = torch.bfloat16 if str(usr_args.get("dtype") or "bfloat16") == "bfloat16" else torch.float32
        self.policy.to(self.device).to(dtype).eval()
        # sample_actions feeds the tactile generation input (force / flow) as float32 and casts the
        # tokens afterwards: keep that branch float32, as in training (upstream's policy.to only
        # restores the action heads).
        for name in ("tactile_force_encoder", "tactile_flow_encoder", "tactile_token_proj"):
            if getattr(self.policy.model, name, None) is not None:
                getattr(self.policy.model, name).to(torch.float32)
        self.chunk = int(config.chunk_size)
        self.tactile = not reg.no_tactile(config)  # tactile-free checkpoints ignore TacMaps / wrench

        meta = SimpleNamespace(robot_type=reg.ROBOT_TYPE, stats=stats)
        fake_ds = SimpleNamespace(meta=meta)
        transforms = list(DeCALDatasetConfig(repo_id="b2d", action_mode=self.action_mode).data_transforms.inputs)
        for hydrate in (hydrate_normalize_transform, hydrate_compose_field_transform,
                        hydrate_delta_action_transform, hydrate_remap_image_key_transform):
            transforms = hydrate(transforms, fake_ds)
        self.transforms = transforms

        names = usr_args.get("joint_names")
        if names is None:
            with open(os.path.join(HERE, "joint_names.json")) as f:
                names = json.load(f)
        self.perm = reg.state_permutation(list(names))
        self.inv_perm = np.argsort(self.perm)
        # Active DOF: the client vector holds the actuated joints only, in runtime (= joint_names.json)
        # order (ActiveDofInfo.reindex_for_runtime sorts the active indices).
        self.active = None
        if _as_bool(usr_args.get("use_active_dof"), True) and usr_args.get("robot_key"):
            from robots.active_dof_utils import get_active_dof_info

            active = set(get_active_dof_info(usr_args["robot_key"]).active_joint_names)
            if len(active) != len(names):
                self.active = np.array([i for i, n in enumerate(names) if n in active])  # full index per active joint
                print(f"[decal] active DOF: {len(active)} of {len(names)} joints, "
                      f"inactive held at 0: {[n for n in names if n not in active]}", flush=True)
        self.task = usr_args.get("instruction_override") or usr_args.get("instruction") or ""
        self.exec_horizon = max(1, min(int(usr_args.get("exec_horizon") or 25), self.chunk))
        self.zero_tactile = _as_bool(usr_args.get("zero_tactile"), False)
        self.blend_steps = max(0, int(usr_args.get("chunk_blend_steps") or 0))
        self.noise_mode = str(usr_args.get("noise_mode") or "fresh")
        self.obs_hold = int(usr_args.get("obs_hold") or 0)
        if self.noise_mode not in ("fresh", "episode", "shift"):
            raise ValueError(f"noise_mode must be fresh / episode / shift, got {self.noise_mode}")
        if self.obs_hold and (self.obs_hold % self.exec_horizon or self.obs_hold > self.chunk):
            raise ValueError(f"obs_hold {self.obs_hold} must be a multiple of exec_horizon <= chunk {self.chunk}")
        self.rtc = _as_bool(usr_args.get("rtc"), False)
        self.rtc_delay = int(usr_args.get("rtc_delay") or 0)
        self.rtc_soft = int(usr_args.get("rtc_soft") or 0)
        self.rtc_beta = float(usr_args.get("rtc_beta") or 5.0)
        if self.rtc and (self.action_mode != "abs" or self.blend_steps or self.obs_hold
                         or self.rtc_delay >= self.chunk - self.exec_horizon):
            raise ValueError("rtc needs action_mode abs, chunk_blend_steps 0, obs_hold 0, rtc_delay < chunk - exec_horizon")
        draw = self.policy.model.sample_noise

        def sample_noise(shape, device):
            fresh = draw(shape, device)
            if self.noise_mode == "episode" and self._noise is not None:
                return self._noise
            if self.noise_mode == "shift" and self._noise is not None:
                k = self.exec_horizon
                fresh = torch.cat([self._noise[:, k:], fresh[:, :k]], 1)
            self._noise = fresh
            return fresh

        self.policy.model.sample_noise = sample_noise
        self.chunk_log_dir = usr_args.get("chunk_log_dir") or None
        self.spread_seeds = int(usr_args.get("spread_seeds") or 0)
        self.spread_every = max(1, int(usr_args.get("spread_every") or 1))
        self._t0 = __import__("time").strftime("%Y%m%d-%H%M%S")
        self._episode = -1  # reset_model below makes it 0
        if self.chunk_log_dir:
            os.makedirs(self.chunk_log_dir, exist_ok=True)
        print(f"[decal] {ckpt} action_mode={self.action_mode} chunk={self.chunk} exec_horizon={self.exec_horizon} "
              f"blend={self.blend_steps} noise_mode={self.noise_mode} obs_hold={self.obs_hold} rtc={self.rtc}(d={self.rtc_delay},soft={self.rtc_soft},beta={self.rtc_beta}) chunk_log_dir={self.chunk_log_dir} spread_seeds={self.spread_seeds} frame_offset={reg.FRAME_OFFSET} tactile={self.tactile} device={self.device}",
              flush=True)
        self.reset_model()

    def reset_model(self) -> None:
        self._hist = deque(maxlen=reg.FRAME_OFFSET + 1)  # (images, deforms, force) per policy step
        self._state = None
        self._queue = 0
        self._tail = None  # unexecuted rest of the last chunk (client order), for chunk blending
        self._noise = None  # last flow-matching noise (noise_mode episode / shift)
        self._held = None  # model input of the last refresh (obs_hold)
        self._prev_norm = None  # last executed chunk, normalized model space [chunk, A] (rtc)
        self._n_query = 0
        self._episode += 1
        self._clog = {"query": [], "full": [], "extra_query": [], "extra": []}
        self._dump = {}

    def _observe(self, obs: dict[str, Any]) -> None:
        ja = obs.get("joint_action", {})
        q = np.asarray(ja.get("vector", ja.get("qpos")), dtype=np.float32).reshape(-1)
        if self.active is not None and q.shape[0] == len(self.active):
            full = np.zeros(len(self.perm), np.float32)
            full[self.active] = q
            q = full
        if q.shape[0] != len(self.perm):
            raise ValueError(f"expected the full {len(self.perm)}-D joint vector, got {q.shape[0]}")
        self._state = q[self.perm]
        root = obs.get("observation", obs)
        images = {cam: _rgb(root, src) for cam, src in reg.CAMERAS.items()}
        mapping = tacmap.tacmap_mapping(obs)
        raw = obs.get("tactile_f6")
        if self.tactile:
            if mapping is None:
                raise KeyError("DeCAL needs TacMap observations (tactile runner, eval_tactile_channels.sh)")
            if raw is None:
                raise KeyError("DeCAL needs observation['tactile_f6']: run the client with TREX_FINGERTIP_F6=1")
        deforms = (tacmap.ordered_tacmaps(mapping) if mapping is not None   # [10, H, W], (left, right) x fingers
                   else np.zeros((len(reg.FINGERS), 240, 240), np.uint8))
        force = np.asarray(raw, np.float32).reshape(60) if raw is not None else np.zeros(60, np.float32)
        if self.zero_tactile:
            deforms, force = np.zeros_like(deforms), np.zeros_like(force)
        self._hist.append((images, deforms, force))
        if os.environ.get("B2D_DUMP_TACTILE"):  # debug: the tactile inputs the policy sees, per policy step
            self._dump.setdefault("force", []).append(force)
            self._dump.setdefault("deform_max", []).append(deforms.reshape(len(deforms), -1).max(1))
            self._dump.setdefault("deform_mean", []).append(deforms.reshape(len(deforms), -1).mean(1))
            self._dump.setdefault("contact", []).append((deforms.reshape(len(deforms), -1) > 0).mean(1))
            if len(self._dump["force"]) % 50 == 0:
                np.savez(os.environ["B2D_DUMP_TACTILE"], **{k: np.stack(v) for k, v in self._dump.items()})
        if obs.get("instruction") and not self.task:
            self.task = str(obs["instruction"])

    def update_obs(self, obs: dict[str, Any]) -> None:
        self._observe(obs)

    def _sample(self) -> dict[str, Any]:
        import torch

        prev, curr = self._hist[0], self._hist[-1]
        frames = (prev, curr, curr)                                          # t - offset, t, (t + offset)

        def video(get):
            return torch.stack([torch.from_numpy(np.ascontiguousarray(get(f))).permute(2, 0, 1).float() / 255.0
                                for f in frames])

        sample = {
            "observation.state": torch.from_numpy(self._state.copy()),
            "action": torch.from_numpy(np.repeat(self._state[None], self.chunk, 0)),
            "observation.tactile": torch.from_numpy(np.stack([f[2] for f in frames])),
            "task": self.task,
        }
        for cam in reg.CAMERAS:
            sample[f"observation.images.{cam}"] = video(lambda f, c=cam: f[0][c])
        for i, finger in enumerate(reg.FINGERS):
            sample[f"observation.tactile_deforms.{finger}_deform"] = video(
                lambda f, i=i: np.repeat(f[1][i][..., None], 3, axis=-1))
        for t in self.transforms:
            sample = t(sample)
        return sample

    def get_action(self, obs: dict[str, Any]) -> np.ndarray:
        import torch

        self._observe(obs)
        off = self._n_query * self.exec_horizon % self.obs_hold if self.obs_hold else 0
        self._n_query += 1
        if off and self._held is not None:
            batch = self._held
        else:
            off, batch = 0, {}
            for k, v in self._sample().items():
                v = v.unsqueeze(0).to(self.device)
                batch[k] = v.to(next(self.policy.parameters()).dtype) if v.is_floating_point() else v
            self._held = batch if self.obs_hold else None
        self._set_rtc()
        full = self._predict(batch)
        self._prev_norm = self._last_norm
        self._last_full = full  # whole chunk of the last query (diagnostics)
        if self.chunk_log_dir:
            self._log_chunk(batch, full)
        chunk, tail = full[off: off + self.exec_horizon].copy(), full[off + self.exec_horizon:]
        if self.blend_steps and self._tail is not None and len(self._tail):
            k = min(self.blend_steps, len(chunk))
            ref = np.concatenate([self._tail, np.repeat(self._tail[-1:], k, 0)])[:k]
            w = (np.arange(1, k + 1, dtype=np.float32) / (self.blend_steps + 1))[:, None]
            chunk[:k] = w * chunk[:k] + (1.0 - w) * ref
        self._tail = tail
        self._queue = len(chunk) - 1
        return chunk.astype(np.float32)

    def _set_rtc(self) -> None:
        """Guidance target for the next query: previous chunk shifted by the executed exec_horizon."""
        import torch

        model = self.policy.model
        model.rtc = None
        if not self.rtc or self._prev_norm is None:
            return
        H, s, d = self.chunk, self.exec_horizon, self.rtc_delay
        a = self._prev_norm.shape[1]
        D = model.config.max_action_dim
        Y = torch.zeros(1, H, D, device=self.device)
        Y[0, : H - s, :a] = self._prev_norm[s:].to(self.device)
        i = torch.arange(H, dtype=torch.float32)
        c = (H - s - i) / (H - s - d + 1)
        wt = torch.where(i < d, torch.ones_like(i), c * (torch.exp(c) - 1) / (np.e - 1))
        wt[i >= H - s] = 0
        if self.rtc_soft > 0:
            wt[i >= d + self.rtc_soft] = 0
        W = torch.zeros(1, H, D, device=self.device)
        W[0, :, :a] = wt.to(self.device)[:, None]
        model.rtc = {"Y": Y, "W": W, "beta": self.rtc_beta}

    def _predict(self, batch: dict[str, Any]) -> np.ndarray:
        """Whole chunk [chunk, J] in client order (absolute joint targets)."""
        import torch

        # rtc backpropagates through the action expert: inference_mode tensors cannot be saved for backward
        with (torch.no_grad() if self.rtc else torch.inference_mode()):
            actions, *_ = self.policy.predict_action_chunk(batch)
        self._last_norm = actions[0].float().detach().clone()
        actions = actions[0].float().cpu()
        stats = self.transforms_stats_action()
        actions = actions.numpy() * stats["std"] + stats["mean"]
        if self.action_mode == "delta":
            actions = actions + self._state[None]
        full = actions[:, : len(self.perm)][:, self.inv_perm]
        if self.active is not None:
            full = full[:, self.active]
        return full

    def _log_chunk(self, batch: dict[str, Any], full: np.ndarray) -> None:
        import torch

        q = self._n_query - 1
        self._clog["query"].append(q)
        self._clog["full"].append(full.astype(np.float32))
        if self.spread_seeds and q % self.spread_every == 0:
            cuda = self.device.type == "cuda"
            rng = torch.get_rng_state(), torch.cuda.get_rng_state(self.device) if cuda else None
            noise = self._noise
            self._noise = None
            mode, self.noise_mode = self.noise_mode, "fresh"
            extra = [self._predict(batch).astype(np.float32) for _ in range(self.spread_seeds)]
            self.noise_mode, self._noise = mode, noise
            torch.set_rng_state(rng[0])
            if cuda:
                torch.cuda.set_rng_state(rng[1], self.device)
            self._clog["extra_query"].append(q)
            self._clog["extra"].append(np.stack(extra))
        np.savez(os.path.join(self.chunk_log_dir, f"chunks_{self._t0}_ep{self._episode:03d}.npz"),
                 exec_horizon=self.exec_horizon, **{k: np.asarray(v) for k, v in self._clog.items()})

    def transforms_stats_action(self) -> dict[str, np.ndarray]:
        """Mean/std the NormalizeTransformFn applied to the action (as in the upstream server)."""
        for t in self.transforms:
            if t.__class__.__name__ == "NormalizeTransformFn":
                s = t.norm_stats["action"]
                return {"mean": np.asarray(s["mean"], np.float32), "std": np.asarray(s["std"], np.float32) + 1e-6}
        raise RuntimeError("no NormalizeTransformFn in the DeCAL dataset transforms")


def get_model(usr_args: dict[str, Any]) -> DeCALB2DPolicy:
    return DeCALB2DPolicy(usr_args)


def reset_model(model: DeCALB2DPolicy) -> None:
    model.reset_model()
