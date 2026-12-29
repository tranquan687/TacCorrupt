"""T-Rex (Qwen3-VL MoT VLA) deploy entrypoint for the Bench2Dex server/client eval flow.

Supports four tactile modes (see ``TRexPolicy``): visual-only (T-Rex's
``--disable_tactile 1`` path), TacMap-as-deform, simulated fingertip F6, and both.

The model code and helpers are reused from ``T-Rex/scripts/test.py`` (the
ZMQ inference server); only the checkpoint loading differs, because a
Bench2Dex action space (e.g. 54 active DOF) does not match the 62-D midtrain
heads and those tensors must be skipped rather than loaded.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np

import atexit  # noqa: E402
import signal  # noqa: E402

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
import eef_kinematics  # noqa: E402
import fingertip_f6  # noqa: E402
import tacmap  # noqa: E402

_TREX_SERVER = None


def _keeper_release() -> None:
    """Ask a gpu_keeper.py holding this GPU (GPU_KEEPER_DIR) to free its memory, right
    before the model is moved to the GPU, so the GPU is never visibly free in between."""
    import time

    d = os.environ.get("GPU_KEEPER_DIR")
    if not d or not os.path.isdir(d):
        return
    open(os.path.join(d, "release"), "w").close()
    for _ in range(150):
        if os.path.exists(os.path.join(d, "ack")):
            break
        time.sleep(0.1)
_ACTIVE_DOF_INFO = None

_HEAD_CANDIDATES = ("cam_stereo_left", "cam_overhead", "head_camera")
_WRIST_RIGHT_CANDIDATES = ("cam_wrist_right", "right_camera")
_WRIST_LEFT_CANDIDATES = ("cam_wrist_left", "left_camera")


def _import_trex_server(trex_root: str):
    """Import T-Rex/scripts/test.py under a unique module name."""
    global _TREX_SERVER
    if _TREX_SERVER is not None:
        return _TREX_SERVER
    path = os.path.join(trex_root, "scripts", "test.py")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"T-Rex inference script not found: {path}")
    if trex_root not in sys.path:
        sys.path.insert(0, trex_root)
    spec = importlib.util.spec_from_file_location("trex_inference_server", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _TREX_SERVER = module
    return module


def _as_bool(value: Any, default: bool) -> bool:
    if value is None or value == "" or value == "null":
        return default
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _pick_rgb(root: dict, candidates: tuple[str, ...]) -> np.ndarray:
    for name in candidates:
        cam = root.get(name)
        if isinstance(cam, dict) and cam.get("rgb") is not None:
            return np.asarray(cam["rgb"])
    raise KeyError(f"None of the camera observations are available: {candidates}")


def _to_pil(rgb: np.ndarray):
    from PIL import Image

    arr = np.asarray(rgb)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr[..., :3]).convert("RGB")


def _load_stats(stats_path: str, dataset_name: str | None) -> dict[str, np.ndarray]:
    with open(stats_path) as f:
        raw = json.load(f)
    ds = dataset_name if dataset_name and dataset_name in raw else next(iter(raw))
    entry = raw[ds]
    stats = {
        "action_mask": np.asarray(entry["action"]["mask"], dtype=bool),
        "action_min": np.asarray(entry["action"]["q01"], dtype=np.float32),
        "action_max": np.asarray(entry["action"]["q99"], dtype=np.float32),
    }
    if "tactile_f6" in entry:
        stats["tacf6_mask"] = np.asarray(entry["tactile_f6"]["mask"], dtype=bool)
        stats["tacf6_min"] = np.asarray(entry["tactile_f6"]["q01"], dtype=np.float32)
        stats["tacf6_max"] = np.asarray(entry["tactile_f6"]["q99"], dtype=np.float32)
    if "sim_f6" in entry:
        stats["sim_f6_cal"] = {k: entry["sim_f6"][k] for k in ("pos", "neg")}
    stats["meta"] = entry.get("meta", {})
    if "state" in entry:
        stats["state_mask"] = np.asarray(entry["state"]["mask"], dtype=bool)
        stats["state_min"] = np.asarray(entry["state"]["q01"], dtype=np.float32)
        stats["state_max"] = np.asarray(entry["state"]["q99"], dtype=np.float32)
    return stats


TACTILE_MODES = ("none", "deform", "f6", "deform_f6")


class TRexPolicy:
    """Bench2Dex policy wrapper exposing ``get_action(obs) -> [n, action_dim]``.

    Cadence (T-Rex slow/fast protocol, counted in policy steps):
      * every ``exec_horizon`` steps a *slow* tick re-encodes the cameras and
        instruction and starts a new action chunk;
      * every ``fast_every`` steps a *fast* tick refines the current chunk with
        fresh tactile input (no-op when ``tactile_mode == "none"``).
    Each ``get_action`` call returns the next ``fast_every`` actions of the
    current chunk, so the Isaac client queries again exactly at the next tick.

    ``tactile_mode``:
      * ``none``      -- action expert integrates the full flow (``--disable_tactile 1``).
      * ``deform``    -- tactile expert sees the 10 TacMap depth maps as deform fields.
      * ``f6``        -- simulated fingertip wrench (observation ``tactile_f6``, sent by the
                         client with TREX_FINGERTIP_F6=1) + VQ-VAE codes from its history,
                         no deform maps (--use_tactile_vec 1 --use_tactile_deform 0).
      * ``deform_f6`` -- deform maps + fingertip wrench + VQ-VAE codes (the checkpoint's
                         full tactile input).
    The wrench is calibrated with the stats' ``sim_f6`` scales (compute_stats.py --sim-f6-dir).
    """

    def __init__(self, usr_args: dict[str, Any]) -> None:
        import torch

        trex_root = usr_args.get("trex_root")
        ckpt = usr_args.get("checkpoint_path")
        stats_path = usr_args.get("stats_path")
        if not trex_root or not ckpt or not stats_path:
            raise ValueError("T-Rex deploy requires 'trex_root', 'checkpoint_path' and 'stats_path'.")
        self.tactile_mode = str(usr_args.get("tactile_mode") or "none").lower()
        if self.tactile_mode not in TACTILE_MODES:
            raise ValueError(f"tactile_mode must be one of {TACTILE_MODES}, got {self.tactile_mode!r}")
        srv = _import_trex_server(trex_root)

        self.statistic = _load_stats(stats_path, usr_args.get("dataset_name"))
        action_dim = int(self.statistic["action_min"].shape[-1])
        cfg_dim = usr_args.get("action_dim")
        if cfg_dim not in (None, "", "null") and int(cfg_dim) != action_dim:
            raise ValueError(f"action_dim={cfg_dim} does not match stats action dim {action_dim}")
        use_f6 = self.tactile_mode in ("f6", "deform_f6")
        self._use_f6 = use_f6
        self._use_deform = self.tactile_mode in ("deform", "deform_f6")
        if use_f6 and "sim_f6_cal" not in self.statistic:
            raise ValueError(f"tactile_mode={self.tactile_mode} needs a stats file with sim_f6 calibration "
                             "(compute_stats.py --sim-f6-dir, or the stats_data.json of an F6 checkpoint)")

        image_size = usr_args.get("image_size")
        args = SimpleNamespace(
            checkpoint_path=ckpt,
            action_dim=action_dim,
            action_chunk=int(usr_args.get("action_chunk", 16)),
            use_robot_state=int(_as_bool(usr_args.get("use_robot_state"), False)),
            use_tactile_deform=int(self._use_deform),
            use_tactile_vec=int(use_f6),
            use_tactile_code=0,
            tactile_intermediate_size=0,
            n_flare_tokens_per_frame=0,
            n_flare_steps=0,
            vqvae_codebook_size=64,
            use_tactile_vqvae=0,
            vqvae_config=None,
            cascaded_total_steps=int(usr_args.get("num_flow_steps", 10)),
            cascaded_split_step=int(usr_args.get("cascaded_split_step", 6)),
            disable_tactile=int(self.tactile_mode == "none"),
            image_size=list(image_size) if image_size else None,
            cuda="0",
        )
        if args.use_robot_state and "state_mask" not in self.statistic:
            raise ValueError("use_robot_state=true but stats file has no 'state' entry")
        # T-Rex native 62-D action space (convert_bench2dex_to_trex_json.py --action-space eef62):
        # the model sees the FK end-effector state and predicts delta-base EEF chunks, which
        # are resolved here to the runner's active joint targets by IK.
        meta = self.statistic.get("meta", {})
        self.eef = None
        if meta.get("action_space") in ("eef62", "eef62abs"):
            self.eef = eef_kinematics.Eef62Mapper(meta["joint_names"], ik_limits=meta.get("ik_limits"),
                                                  posture=meta.get("posture"),
                                                  posture_gain=float(usr_args.get("ik_posture_gain") or 0.2),
                                                  absolute=meta["action_space"] == "eef62abs")
            print(f"[trex] action space {meta['action_space']}: {action_dim}-D "
                  f"{'absolute' if self.eef.absolute else 'delta-base'} EEF -> {self.eef.dim} joints via IK", flush=True)

        # Flare / VQ-VAE / cascaded-split settings come from the checkpoint's training args.
        ta_path = os.path.join(ckpt, "training_args.json")
        if os.path.exists(ta_path):
            with open(ta_path) as f:
                ta = json.load(f)
            for key in ("use_robot_state", "tactile_intermediate_size", "n_flare_tokens_per_frame", "n_flare_steps",
                        "use_tactile_vqvae", "vqvae_codebook_size", "cascaded_total_steps",
                        "cascaded_split_step"):
                if ta.get(key):
                    setattr(args, key, ta[key])
            if ta.get("vqvae_config") is not None:
                args.vqvae_config = ta["vqvae_config"]
            # VQ-VAE code tokens only in the F6 modes (codes are derived from F6 history).
            args.use_tactile_code = int(use_f6 and bool(ta.get("use_tactile_code")))

        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(os.path.join(ckpt, "processor"), trust_remote_code=True)
        model = srv._build_qwen3vl_from_config(os.path.join(ckpt, "config.json"), args)

        sd = torch.load(os.path.join(ckpt, "model.pt"), map_location="cpu")
        if "state_dict" in sd:
            sd = sd["state_dict"]
        model_sd = model.state_dict()
        skipped = [k for k, v in sd.items() if k in model_sd and model_sd[k].shape != v.shape]
        for k in skipped:
            sd.pop(k)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"[trex] tactile_mode={self.tactile_mode} checkpoint loaded: skipped(shape)={len(skipped)} "
              f"missing={len(missing)} unexpected={len(unexpected)}", flush=True)
        if unexpected:
            print(f"[trex]   unexpected modules (unused in this mode): "
                  f"{sorted({k.split('.')[0] for k in unexpected})}", flush=True)
        if skipped:
            print(f"[trex]   shape-mismatched (re-initialized): {skipped}", flush=True)
            print("[trex]   WARNING: action heads are untrained for this action space -- "
                  "actions are meaningless until the model is post-trained on Bench2Dex.", flush=True)

        model = model.to(torch.bfloat16)
        if getattr(model, "tactile_vqvae", None) is not None:
            model.tactile_vqvae.float().eval()
            model.tacf6_vqvae_min = model.tacf6_vqvae_min.float()
            model.tacf6_vqvae_max = model.tacf6_vqvae_max.float()
        self.device = "cuda:0"
        _keeper_release()
        model = model.to(self.device).eval()

        self.args = args
        self.server = srv.CascadedServer(args, model, processor, self.statistic)
        self.instruction = usr_args.get("instruction_override") or ""
        self._default_instruction = self.instruction
        self.exec_horizon = min(int(usr_args.get("exec_horizon") or args.action_chunk), args.action_chunk)
        self.fast_every = max(1, min(int(usr_args.get("fast_every") or self.exec_horizon), self.exec_horizon))
        self.clip_actions = _as_bool(usr_args.get("clip_actions"), True)
        # Chunk-transition smoothing (both off by default):
        #   chunk_blend_steps K -- cross-fade the first K actions of each new chunk from the
        #     previous chunk's unexecuted remainder (or the last executed action when the
        #     previous chunk was used up), weights ramping 1/(K+1) .. K/(K+1).
        #   max_step_delta d    -- per-step, per-joint rate limit (rad) on the emitted targets.
        self.blend_steps = max(0, int(usr_args.get("chunk_blend_steps") or 0))
        # fast_aggregate (T-Rex hardware_code/eval/eval_trex_async.py, use_temporal_aggregation with
        # temporal_agg_k 0): every slow tick starts a fresh buffer with its chunk, every fast tick appends
        # its refined chunk, and the executed chunk is the uniform mean of the buffer.  Off = the refined
        # chunk replaces the current one (upstream's legacy splice).
        self.fast_agg = _as_bool(usr_args.get("fast_aggregate"), False)
        self._agg = []
        msd = usr_args.get("max_step_delta")
        self.max_step_delta = float(msd) if msd not in (None, "", "null", 0) else None
        # Wrist-path smoothing before IK (0 = off): Savitzky-Golay window n (odd) over the wrist
        # targets, centered, so it adds no lag.  Each tick smooths the steps it emits using the
        # n // 2 wrist targets emitted before (FK of the sent joints) and the next n // 2 of the
        # current (refined) chunk, so it needs exec_horizon + n // 2 <= action_chunk.
        n = int(usr_args.get("wrist_smooth_window") or 0)
        if n and (n % 2 == 0 or self.eef is None or not self.eef.absolute
                  or self.exec_horizon + n // 2 > args.action_chunk):
            raise ValueError("wrist_smooth_window needs an odd window, an eef62abs checkpoint and "
                             f"exec_horizon + window // 2 <= {args.action_chunk}")
        self.smooth_w = eef_kinematics.savgol_weights(n) if n > 1 else None
        self.use_wrist = _as_bool(usr_args.get("use_wrist_cameras"), True)
        self.head_candidates = tuple(usr_args.get("head_cameras") or _HEAD_CANDIDATES)
        self.f6_window = int(getattr(self.server, "vqvae_window", 16))
        print(f"[trex] cadence: slow every {self.exec_horizon} steps, fast every {self.fast_every}; "
              f"blend={self.blend_steps} fast_aggregate={self.fast_agg} max_step_delta={self.max_step_delta} wrist_smooth_window={n}; "
              f"head={self.head_candidates} wrist={self.use_wrist}", flush=True)
        # Optional tactile diagnostics (off unless tactile_log_dir is set; never changes the
        # emitted actions).  Per policy step: downsampled TacMaps + contact stats.  Per fast
        # tick: the tactile expert's chunk and, with tactile_log_counterfactual (default on),
        # the chunk it gives for an all-zero (no-contact) tactile input.  One .npz per episode.
        self._tlog_dir = usr_args.get("tactile_log_dir") or None
        # Ablation: feed the tactile expert all-zero F6 / deform (the tactile log still records
        # the real TacMaps and wrench).
        self.zero_tactile = _as_bool(usr_args.get("zero_tactile"), False)
        if self.zero_tactile:
            print("[trex] zero_tactile: the tactile expert sees all-zero F6 / deform", flush=True)
        self._tlog_cf = _as_bool(usr_args.get("tactile_log_counterfactual"), True)
        self._tlog_ds = max(1, int(usr_args.get("tactile_log_downsample") or 4))
        self._tlog_ep = 0
        self._tlog_reset_buffers()
        if self._tlog_dir and self.tactile_mode != "none":
            os.makedirs(self._tlog_dir, exist_ok=True)
            atexit.register(lambda: self._tlog_flush(wait=True))
            if signal.getsignal(signal.SIGTERM) in (signal.SIG_DFL, None):
                signal.signal(signal.SIGTERM, lambda *_: (self._tlog_flush(wait=True), sys.exit(0)))
            print(f"[trex] tactile log -> {self._tlog_dir} (counterfactual={self._tlog_cf}, "
                  f"downsample={self._tlog_ds})", flush=True)
        else:
            self._tlog_dir = None
        self._reset_state()

    def _reset_state(self) -> None:
        self._chunk: np.ndarray | None = None
        self._offset = 0
        self._last_action: np.ndarray | None = None   # last emitted target
        self._blend_ref: np.ndarray | None = None     # [K, D] targets to fade the new chunk from
        self._f6_history: list[np.ndarray] = []
        self._latest_maps: np.ndarray | None = None
        self._q_base: np.ndarray | None = None
        self._ik_warm: np.ndarray | None = None
        self._eef_cache = None
        self._wrist_sent: list[np.ndarray] = []      # [2, 9] wrist poses of the last emitted targets

    # -- tactile diagnostics log ---------------------------------------------------
    def _tlog_reset_buffers(self) -> None:
        self._tlog = {"maps": [], "depth": [], "contact_px": [], "f6_raw": [],
                      "fast_step": [], "action": [], "action_cf": []}
        self._tlog_step = 0

    def _tlog_flush(self, wait: bool = False) -> None:
        """Write the episode's tactile log.  The (compressed) write runs in a background thread:
        on a busy disk it can take longer than the client's 30 s RPC timeout, which made a reset
        request time out and the eval die."""
        import threading

        d = self._tlog
        if not self._tlog_dir or not d["maps"]:
            return
        path = os.path.join(self._tlog_dir, f"episode_{max(self._tlog_ep, 1):06d}.npz")
        arrays = dict(
            maps=np.stack(d["maps"]).astype(np.uint8),            # [T, 10, H/ds, W/ds]
            depth=np.asarray(d["depth"], np.float32),              # [T, 10] mean depth in [0, 1]
            contact_px=np.asarray(d["contact_px"], np.int32),      # [T, 10] pixels in contact
            fast_step=np.asarray(d["fast_step"], np.int32),        # [F] policy step of each fast tick
            action=np.asarray(d["action"], np.float32),            # [F, chunk, D] tactile expert output
            action_cf=np.asarray(d["action_cf"], np.float32),      # [F, chunk, D] no-contact counterfactual
            # [T, 10, 6] uncalibrated fingertip wrench, when the client sends it (TREX_FINGERTIP_F6=1)
            f6_raw=np.asarray(d["f6_raw"], np.float32).reshape(-1, fingertip_f6.N_FINGERS, 6),
            finger_order=np.asarray(tacmap.TREX_SITE_ORDER),
        )

        def _write():
            tmp = path[:-4] + f".tmp{threading.get_ident()}.npz"
            try:
                np.savez_compressed(tmp, **arrays)
                os.replace(tmp, path)
            except Exception as exc:  # diagnostics must never break the eval
                print(f"[trex] tactile log flush failed: {exc}", flush=True)

        prev = getattr(self, "_tlog_thread", None)
        if prev is not None and prev.is_alive():
            prev.join()          # keep writes of the same episode in order
        self._tlog_thread = threading.Thread(target=_write, daemon=not wait)
        self._tlog_thread.start()
        if wait:
            self._tlog_thread.join()

    def _tlog_observe(self, maps: np.ndarray) -> None:
        if self._tlog_ep == 0:
            self._tlog_ep = 1
        ds = self._tlog_ds
        self._tlog["maps"].append(np.asarray(maps)[:, ::ds, ::ds].copy())
        self._tlog["depth"].append(np.asarray(maps, np.float32).mean(axis=(1, 2)) / 255.0)
        self._tlog["contact_px"].append((np.asarray(maps) > 0).sum(axis=(1, 2)))
        self._tlog_step += 1
        if self._tlog_step % 100 == 0:
            self._tlog_flush()

    def _tlog_fast(self, f6, deform, actions) -> None:
        import torch

        cf = np.full_like(np.asarray(actions, np.float32), np.nan)
        if self._tlog_cf:
            try:
                with torch.inference_mode():
                    cf_actions, _ = self.server._run_fast(
                        None if f6 is None else np.zeros_like(f6),
                        None if deform is None else np.zeros_like(deform))
                cf = np.asarray(cf_actions, np.float32)
            except Exception as exc:
                print(f"[trex] counterfactual fast tick failed: {exc}", flush=True)
                self._tlog_cf = False
        self._tlog["fast_step"].append(self._tlog_step - 1)
        self._tlog["action"].append(np.asarray(actions, np.float32))
        self._tlog["action_cf"].append(cf)

    def reset_model(self) -> None:
        if self._tlog_dir and self._tlog["maps"]:
            self._tlog_flush()
            self._tlog_ep += 1
        self._tlog_reset_buffers()
        self.server.chunk_id = -1
        self.server.last_actions = None
        self.server.cached_kv = None
        self.server.x_split = None
        self.instruction = self._default_instruction
        self._reset_state()

    # -- tactile ---------------------------------------------------------------
    def _observe_tactile(self, obs: dict[str, Any]) -> None:
        """Record this policy step's TacMap and fingertip-F6 history."""
        if self.tactile_mode == "none":
            return
        mapping = tacmap.tacmap_mapping(obs)
        if mapping is None:
            raise KeyError("tactile_mode needs TacMap observations: run the client with the "
                           "tactile runner (policy/TRex/eval_tactile_channels.sh)")
        maps = tacmap.ordered_tacmaps(mapping)
        self._latest_maps = maps
        if self._tlog_dir:
            self._tlog_observe(maps)
            if obs.get("tactile_f6") is not None:
                self._tlog["f6_raw"].append(np.asarray(obs["tactile_f6"], np.float32).reshape(-1, 6))
        if self._use_f6:
            raw = obs.get("tactile_f6")
            if raw is None:
                raise KeyError(f"tactile_mode={self.tactile_mode} needs observation['tactile_f6']: run the "
                               "client with TREX_FINGERTIP_F6=1 (eval_tactile_channels.sh does for F6 modes)")
            raw = np.asarray(raw, dtype=np.float32).reshape(fingertip_f6.N_FINGERS, 6)
            self._f6_history.append(fingertip_f6.calibrate(raw, self.statistic["sim_f6_cal"]))
            if len(self._f6_history) > self.f6_window:
                self._f6_history = self._f6_history[-self.f6_window:]

    def _tactile_inputs(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        if self.tactile_mode == "none" or self._latest_maps is None:
            return None, None
        deform = tacmap.deform_from_tacmaps(self._latest_maps) if self._use_deform else None
        f6 = np.stack(self._f6_history, axis=0) if self._f6_history else None  # [T, 10, 6] dense window
        if self.zero_tactile:
            f6 = None if f6 is None else np.zeros_like(f6)
            deform = None if deform is None else np.zeros_like(deform)
        return f6, deform

    def update_obs(self, obs: dict[str, Any]) -> None:
        self._observe_tactile(obs)

    # -- action ------------------------------------------------------------------
    def get_action(self, obs: dict[str, Any]) -> np.ndarray:
        import torch

        self._observe_tactile(obs)
        f6, deform = self._tactile_inputs()
        slow = self._chunk is None or self._offset >= self.exec_horizon

        with torch.inference_mode():
            if slow:
                root = obs.get("observation", obs)
                head = _to_pil(_pick_rgb(root, self.head_candidates))
                fast_imgs = []
                if self.use_wrist:
                    fast_imgs = [_to_pil(_pick_rgb(root, _WRIST_RIGHT_CANDIDATES)),
                                 _to_pil(_pick_rgb(root, _WRIST_LEFT_CANDIDATES))]
                instruction = self._default_instruction or obs.get("instruction") or obs.get("language") or ""
                state = None
                if self.args.use_robot_state or self.eef is not None:
                    ja = obs.get("joint_action", {})
                    state = _maybe_select_active(np.asarray(ja.get("vector", ja.get("qpos")), dtype=np.float32))
                if self.eef is not None:
                    self._q_base = np.asarray(state, dtype=np.float64)       # chunk base (FK at chunk start)
                    self._ik_warm = (self._last_action.astype(np.float64) if self._last_action is not None
                                     else self._q_base)                     # continuity across chunks
                    self._eef_cache = None
                    state = self.eef.state62(self._q_base).astype(np.float32)
                self.server._run_slow(instruction, [head], fast_imgs,
                                      state_fast=state if self.args.use_robot_state else None)
                self._blend_ref = self._make_blend_ref()
                self._offset = 0
            # Fast tick: tactile expert continues the cached flow (returns the cached
            # full-flow chunk when tactile is disabled).
            actions, _ = self.server._run_fast(f6, deform)
        if self.fast_agg:
            self._agg = [np.asarray(actions, np.float32)] if slow else self._agg + [np.asarray(actions, np.float32)]
            actions = np.mean(self._agg, axis=0)
        if self._tlog_dir and (f6 is not None or deform is not None):
            self._tlog_fast(f6, deform, actions)

        chunk = np.asarray(actions, dtype=np.float32)
        if self.clip_actions:
            st = self.statistic
            chunk = np.where(st["action_mask"], np.clip(chunk, st["action_min"], st["action_max"]), chunk)
        if self.smooth_w is not None:
            chunk = self._smooth_wrists(chunk)
        if self.eef is not None:
            chunk = self._eef_to_joints(chunk)
        chunk = self._blend(chunk)
        self._chunk = chunk
        end = min(self._offset + self.fast_every, self.exec_horizon)
        out = self._rate_limit(chunk[self._offset:end])
        self._offset = end
        if self.smooth_w is not None:
            for q in out:
                P = self.eef.eef_poses(q)
                self._wrist_sent.append(np.stack([eef_kinematics.pose_to_9d(P["left"]),
                                                  eef_kinematics.pose_to_9d(P["right"])]))
            self._wrist_sent = self._wrist_sent[-(len(self.smooth_w) // 2):]
        return out

    def _smooth_wrists(self, chunk62: np.ndarray) -> np.ndarray:
        """Smooth the wrist targets of the steps this tick emits (see __init__)."""
        h = len(self.smooth_w) // 2
        a, b = self._offset, min(self._offset + self.fast_every, self.exec_horizon)
        wrists = np.stack([chunk62[:, 0:9], chunk62[:, 31:40]], axis=1).astype(np.float64)   # [C, 2, 9]
        past = np.asarray(self._wrist_sent) if self._wrist_sent else wrists[a:a + 1]
        past = np.concatenate([np.repeat(past[:1], h - len(past), 0), past])
        path = np.concatenate([past, wrists[a:b + h]])
        out = np.array(chunk62, dtype=np.float32, copy=True)
        for side, off in ((0, 0), (1, 31)):
            out[a:b, off:off + 9] = eef_kinematics.smooth_pose9_path(path[:, side], self.smooth_w)
        return out

    def _eef_to_joints(self, chunk62: np.ndarray) -> np.ndarray:
        """Delta-base EEF chunk -> joint targets by IK (cached while the chunk is unchanged,
        e.g. every fast tick of a visual-only run)."""
        key = chunk62.tobytes()
        if self._eef_cache is not None and self._eef_cache[0] == key:
            return self._eef_cache[1]
        joints, pos_err, rot_err = self.eef.chunk_to_joints(chunk62, self._q_base, q_warm=self._ik_warm)
        if pos_err > 5e-3 or rot_err > 0.05:
            print(f"[trex] IK residual {1000 * pos_err:.1f} mm / {np.degrees(rot_err):.1f} deg "
                  "(target outside the reachable range)", flush=True)
        joints = joints.astype(np.float32)
        self._eef_cache = (key, joints)
        return joints

    # -- chunk-transition smoothing -----------------------------------------------
    def _make_blend_ref(self) -> np.ndarray | None:
        """Targets the next chunk fades in from: the old chunk's unexecuted tail,
        padded with the last emitted action (hold) up to K steps."""
        if self.blend_steps <= 0 or self._last_action is None:
            return None
        tail = self._chunk[self._offset:] if self._chunk is not None else np.zeros((0, len(self._last_action)))
        ref = list(tail[: self.blend_steps])
        ref += [ref[-1] if ref else self._last_action] * (self.blend_steps - len(ref))
        return np.asarray(ref, dtype=np.float32)

    def _blend(self, chunk: np.ndarray) -> np.ndarray:
        if self._blend_ref is None:
            return chunk
        k = min(len(self._blend_ref), len(chunk))
        w = (np.arange(1, k + 1, dtype=np.float32) / (self.blend_steps + 1))[:, None]
        out = chunk.copy()
        out[:k] = w * chunk[:k] + (1.0 - w) * self._blend_ref[:k]
        return out

    def _rate_limit(self, actions: np.ndarray) -> np.ndarray:
        out = np.array(actions, dtype=np.float32, copy=True)
        if self.max_step_delta is not None and self._last_action is not None:
            prev = self._last_action
            for i in range(len(out)):
                out[i] = prev + np.clip(out[i] - prev, -self.max_step_delta, self.max_step_delta)
                prev = out[i]
        if len(out):
            self._last_action = out[-1].copy()
        return out


def _maybe_select_active(qpos: np.ndarray) -> np.ndarray:
    if _ACTIVE_DOF_INFO is None or qpos.shape[-1] != _ACTIVE_DOF_INFO.full_dof:
        return qpos
    from robots.active_dof_utils import select_active

    return select_active(qpos, _ACTIVE_DOF_INFO)


def get_model(usr_args: dict[str, Any]) -> TRexPolicy:
    global _ACTIVE_DOF_INFO
    _ACTIVE_DOF_INFO = None
    if _as_bool(usr_args.get("use_active_dof"), True) and usr_args.get("robot_key"):
        from robots.active_dof_utils import get_active_dof_info

        _ACTIVE_DOF_INFO = get_active_dof_info(usr_args["robot_key"])
        print(f"[trex] Active DOF: robot={usr_args['robot_key']} dims={_ACTIVE_DOF_INFO.active_dof} "
              f"(full={_ACTIVE_DOF_INFO.full_dof})", flush=True)
    return TRexPolicy(usr_args)


def reset_model(model: TRexPolicy) -> None:
    model.reset_model()
