"""Convert Bench2Dex replay HDF5 episodes into T-Rex post-training JSON (visual-only).

Output layout (``--output-dir``)::

    <name>.json              samples read by T-Rex ``SftDataset`` — JSON Lines (one
                             object per line), which ``HFDataset.from_json`` streams
                             instead of loading a multi-GB array into memory
    <name>_statistics.json   q01/q99 stats (action, state, dummy tactile_f6)
    images/<episode>/image{j}_{view}.jpg

Each sample at kept frame ``j`` of an episode::

    input_prompt       scenes/<task>.yaml ``description`` (what the eval runner sends as the
                       language prompt, and what Pi0.5's finetune.sh trains on); --instruction
                       overrides it, --instruction-source hdf5 uses meta/instruction instead
    input_image_slow   [image{j}_head.jpg]                    (cam_stereo_left by default, the
                                                               head camera deploy_policy.yml uses)
    input_image_fast   [image{j}_wrist_right.jpg, image{j}_wrist_left.jpg]
    action             [action_chunk, D]  action/commanded[j .. j+chunk-1] (last frame repeated)
    state_slow/fast    robot/qpos[j]
    tactile_f6         60 zeros, or with ``--f6-dir`` the calibrated simulated fingertip
                       wrench of frame j (T-Rex finger order, see fingertip_f6.py)
    tactile_image_deform  (``--tactile`` only) 10 grayscale PNGs
                       tactile/<episode>/image{j}_deform{k}.png: the raw TacMap uint8
                       maps in T-Rex order (left, right) x (thumb..pinky) -- exactly what
                       the eval adapter feeds (tacmap.deform_from_tacmaps)

``--f6-dir`` holds one ``policy/TRex/f6_sim/replay_f6.py`` output per episode
(``<episode>.npz``); ``--tactile-stats <stats.json>`` (a compute_stats.py --sim-f6-dir
output) then provides the real-sensor ``tactile_f6`` q01/q99 of the midtrain checkpoint
(so normalization matches what the tactile expert was pre-trained on) and the ``sim_f6``
calibration scales.  ``--skip-rgb`` skips writing camera JPEGs (e.g. when ``images/``
is a symlink to an existing visual-only dataset with the same frames).
``--tactile-pack`` writes the 10 maps of a frame side by side into one [H, 10*H] PNG
(tactile/<episode>/image{j}_deform.png); T-Rex's dataloader splits it back.  This cuts
the file count 10x (faster transfer and data loading).

Conventions follow the other Bench2Dex converters: observation t pairs with
``action/commanded[t]``; only frames with frame_valid & action_valid & finite
actions are kept; the episode is cut before ``meta/homing_start_sim_step``;
joints are reduced to the robot's active DOF.  Kept frames are renumbered
contiguously (``j``) so T-Rex's flare lookup (``image{j + k*stride}_``) walks
the same timeline the policy sees.  RGB frames are written as the recorded
JPEG bytes (no re-encode) unless ``--resize W H`` is given.

    python policy/TRex/convert_bench2dex_to_trex_json.py \
        --data-dir <teleopdata>/dataset/26_canned_food_tray_line_arrangement/replay-generalization \
        --robot-key multi_iiwa7_with_sharpa \
        --output-dir ../trex_data/26_iiwa7_sharpa \
        --name 26_iiwa7_sharpa
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from robots.active_dof_utils import get_active_dof_info_for_hdf5, select_active  # noqa: E402
from policy.TRex import eef_kinematics, fingertip_f6, tacmap  # noqa: E402

TACTILE_F6_DIM = fingertip_f6.F6_DIM  # 10 fingertips x 6 (T-Rex layout)
VIEWS = ("head", "wrist_right", "wrist_left")


def _decode(value) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray) and value.shape == ():
        return _decode(value.item())
    return str(value)


def _scene_description(data_dir: str) -> str:
    """``description`` of scenes/<task>.yaml, <task> being the replay dir's parent
    (the prompt the eval runner sends; same lookup as policy/pi05/finetune.sh)."""
    task = os.path.basename(os.path.dirname(os.path.abspath(data_dir).rstrip("/")))
    path = os.path.join(REPO_ROOT, "scenes", f"{task}.yaml")
    if not os.path.isfile(path):
        raise SystemExit(f"Scene file {path} not found: pass --instruction or --instruction-source hdf5")
    with open(path) as fh:
        for line in fh:
            if line.startswith("description:"):
                return line.split(":", 1)[1].strip().strip("'\"")
    raise SystemExit(f"{path} has no 'description:' line: pass --instruction or --instruction-source hdf5")


def _kept_indices(f: h5py.File) -> np.ndarray:
    """Valid frame indices before the homing marker."""
    n = int(f["robot/qpos"].shape[0])
    frame_valid = np.asarray(f["frame_valid"][:], dtype=bool) if "frame_valid" in f else np.ones(n, bool)
    action_valid = (np.asarray(f["action/action_valid"][:], dtype=bool)
                    if "action/action_valid" in f else np.ones(n, bool))
    finite = np.isfinite(np.asarray(f["action/commanded"][:], dtype=np.float32)).all(axis=1)
    keep = frame_valid & action_valid & finite

    if "meta/homing_start_sim_step" in f and "time/sim_step" in f:
        marker = int(f["meta/homing_start_sim_step"][()])
        if marker >= 0:
            cutoff = int(np.searchsorted(np.asarray(f["time/sim_step"][:]), marker))
            if 1 <= cutoff < n:
                keep[cutoff:] = False
    return np.nonzero(keep)[0]


def _write_jpeg(raw: bytes, path: str, resize: tuple[int, int] | None) -> None:
    if os.path.exists(path):
        return
    if resize is None:
        data = bytes(raw)
    else:
        from PIL import Image

        img = Image.open(io.BytesIO(bytes(raw))).convert("RGB").resize(resize, Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=95)
        data = buf.getvalue()
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


def load_replay_f6(npz_path: str, idx: np.ndarray) -> np.ndarray:
    """Raw fingertip wrench [len(idx), 10, 6] of the kept frames from a replay_f6.py output."""
    d = np.load(npz_path, allow_pickle=True)
    f6 = fingertip_f6.align_to_frames(fingertip_f6.wrench_body(
        d["normal_w"], d["friction_w"], d["point_w"], d["body_pos_w"], d["body_quat_w"]))
    if idx.max() >= len(f6):
        raise ValueError(f"{npz_path}: {len(f6)} replay frames, kept index up to {idx.max()}")
    return f6[idx]


def _write_png(arr: np.ndarray, path: str) -> None:
    if os.path.exists(path):
        return
    from PIL import Image

    tmp = path + ".tmp"
    Image.fromarray(np.ascontiguousarray(arr, dtype=np.uint8), mode="L").save(tmp, format="PNG")
    os.replace(tmp, path)


def _convert_episode(task: dict) -> dict:
    path = task["path"]
    ep_name = os.path.splitext(os.path.basename(path))[0]
    try:
        with h5py.File(path, "r") as f:
            robot_key = _decode(f["meta/robot_key"][()])
            if robot_key != task["robot_key"]:
                return {"episode": ep_name, "skip": f"robot_key={robot_key}"}
            idx = _kept_indices(f)
            if len(idx) < task["min_frames"]:
                return {"episode": ep_name, "skip": f"only {len(idx)} kept frames"}

            instruction = task["instruction"] or _decode(f["meta/instruction"][()])
            action = np.asarray(f["action/commanded"][:], dtype=np.float32)[idx]
            qpos = np.asarray(f["robot/qpos"][:], dtype=np.float32)[idx]
            if task["action_space"] in ("eef62", "eef62abs"):
                # Active joints in the HDF5 (= runtime) order: exactly the qpos vector the eval
                # runner sends.  The 62-D layout's hand joints that are not active (thumb_MCP_AA,
                # pinky_CMC) are 0 in state and action, as they are at eval.
                info = get_active_dof_info_for_hdf5(path)
                if info is None:
                    return {"episode": ep_name, "skip": "eef62 needs robot/joint_names"}
                joint_names = list(info.active_joint_names)
                q_full = select_active(np.asarray(f["robot/qpos"][:], dtype=np.float64)[idx], info)
                c_full = select_active(np.asarray(f["action/commanded"][:], dtype=np.float64)[idx], info)
            elif task["active_dof"]:
                # Index by the HDF5's own joint order (= Isaac runtime order), not the
                # URDF order of active_dof_maps.yml: the two differ, and the policy's
                # actions are expanded at runtime in the runtime order.
                info = get_active_dof_info_for_hdf5(path)
                if info is None:
                    return {"episode": ep_name, "skip": "missing robot/joint_names for active-DOF mapping"}
                action = select_active(action, info)
                qpos = select_active(qpos, info)

            rel_dir = os.path.join("images", ep_name)
            abs_dir = os.path.join(task["output_dir"], rel_dir)
            os.makedirs(abs_dir, exist_ok=True)
            if not task["skip_rgb"]:
                cams = dict(zip(VIEWS, task["cameras"]))
                for view, cam in cams.items():
                    rgb = f[f"cameras/{cam}/rgb"]
                    for j, src in enumerate(idx):
                        _write_jpeg(rgb[src], os.path.join(abs_dir, f"image{j}_{view}.jpg"), task["resize"])

            tac_rel = os.path.join(task["tactile_subdir"], ep_name)
            if task["tactile"]:
                grp = f["robot/tactile/tacmap"]
                # [n, 10, H, W] uint8 in T-Rex fingertip order (the HDF5 lists right hand first).
                maps = np.stack([np.asarray(grp[site][:])[idx] for site in tacmap.TREX_SITE_ORDER], axis=1)
                tac_abs = os.path.join(task["output_dir"], tac_rel)
                os.makedirs(tac_abs, exist_ok=True)
                for j in range(len(idx)):
                    if task["tactile_pack"]:
                        _write_png(np.concatenate(list(maps[j]), axis=1),
                                   os.path.join(tac_abs, f"image{j}_deform.png"))
                        continue
                    for k in range(tacmap.N_FINGERS):
                        _write_png(maps[j, k], os.path.join(tac_abs, f"image{j}_deform{k}.png"))
                del maps
        f6 = None
        if task["f6_dir"]:
            f6 = fingertip_f6.calibrate(load_replay_f6(os.path.join(task["f6_dir"], f"{ep_name}.npz"), idx),
                                        task["sim_f6_cal"])
            f6 = np.round(f6.reshape(len(idx), TACTILE_F6_DIM), 5)
    except (OSError, KeyError, ValueError) as exc:
        return {"episode": ep_name, "skip": f"{type(exc).__name__}: {exc}"}

    n, chunk = len(idx), task["action_chunk"]
    extra = {}
    if task["action_space"] in ("eef62", "eef62abs"):
        # T-Rex native layout (utils/gen_json_tac_deltabase_eef_bimanual_parallel.py):
        # state = absolute EEF 9-D + 22 hand joints per arm; action step k = target EEF pose
        # relative to the chunk-start EEF pose (in its frame) + absolute hand targets.
        mapper = eef_kinematics.Eef62Mapper(joint_names)
        state_all = np.stack([mapper.state62(q) for q in q_full])
        abs_target = np.stack([mapper.state62(c) for c in c_full])
        if task["action_space"] == "eef62abs":  # absolute EEF targets (no chunk-to-chunk compounding)
            chunks = np.stack([abs_target[np.minimum(np.arange(j, j + chunk), n - 1)]
                               for j in range(0, n, task["sample_stride"])])
        else:
            chunks = np.stack([mapper.delta_chunk62(q_full[j], c_full[np.minimum(np.arange(j, j + chunk), n - 1)])
                               for j in range(0, n, task["sample_stride"])])
        # tracking error: state[t] against the absolute target issued at t-1 (T-Rex cal_stats)
        extra["tracking_error"] = np.stack([eef_kinematics.tracking_error56(state_all[t], abs_target[t - 1])
                                            for t in range(1, n)])
        extra["joint_names"] = joint_names
        extra["arm_sum"] = {s: (q_full[:, mapper.arm_idx[s]].sum(0), len(q_full)) for s in ("left", "right")}
        extra["arm_range"] = {s: (np.minimum(q_full[:, mapper.arm_idx[s]].min(0), c_full[:, mapper.arm_idx[s]].min(0)),
                                  np.maximum(q_full[:, mapper.arm_idx[s]].max(0), c_full[:, mapper.arm_idx[s]].max(0)))
                              for s in ("left", "right")}
        state_r = np.round(state_all, 6)
        chunk_of = {j: np.round(chunks[i], 6) for i, j in enumerate(range(0, n, task["sample_stride"]))}
        action, qpos = chunks, state_all  # what main() computes the statistics over
    else:
        action_r = np.round(action, 5)
        state_r = np.round(qpos, 5)
        chunk_of = None
    zeros_f6 = [0.0] * TACTILE_F6_DIM
    samples = []
    for j in range(0, n, task["sample_stride"]):
        future = np.minimum(np.arange(j, j + chunk), n - 1)
        img = lambda view: os.path.join(rel_dir, f"image{j}_{view}.jpg")  # noqa: E731
        state = state_r[j].tolist()
        sample = {
            "episode_id": ep_name,
            "frame_index": j,
            "input_prompt": instruction,
            "input_image_slow": [img("head")],
            "input_image_fast": [img("wrist_right"), img("wrist_left")],
            "action": (chunk_of[j] if chunk_of is not None else action_r[future]).tolist(),
            "state_slow": state,
            "state_fast": state,
            "tactile_f6": zeros_f6 if f6 is None else f6[j].tolist(),
        }
        if task["tactile"]:
            sample["tactile_image_deform"] = (
                [os.path.join(tac_rel, f"image{j}_deform.png")] if task["tactile_pack"] else
                [os.path.join(tac_rel, f"image{j}_deform{k}.png") for k in range(tacmap.N_FINGERS)])
        samples.append(sample)
    return {"episode": ep_name, "samples": samples, "action": action, "state": qpos, "f6": f6, **extra}


def _tracking_error_stats(err: np.ndarray) -> dict:
    """T-Rex cal_stats tracking_error entry (56-D), read by train.py's state-noise injection."""
    return {"mean": err.mean(0).tolist(), "std": err.std(0).tolist(),
            "mean_abs": np.abs(err).mean(0).tolist(), "mask": [True] * err.shape[-1]}


def _stats(data: np.ndarray) -> dict:
    q01 = np.quantile(data, 0.01, axis=0)
    q99 = np.quantile(data, 0.99, axis=0)
    return {
        "mean": data.mean(axis=0).tolist(),
        "std": data.std(axis=0).tolist(),
        "max": data.max(axis=0).tolist(),
        "min": data.min(axis=0).tolist(),
        "q01": q01.tolist(),
        "q99": q99.tolist(),
        # Constant dims stay unnormalized so they pass through unchanged.
        "mask": ((q99 - q01) > 1e-6).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", required=True, help="Directory of replay episode_*.hdf5 files.")
    parser.add_argument("--robot-key", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--name", required=True, help="Basename of the output JSON.")
    parser.add_argument("--dataset-name", default="bench2dex", help="Top-level key in the statistics JSON.")
    parser.add_argument("--action-chunk", type=int, default=16)
    parser.add_argument("--sample-stride", type=int, default=1,
                        help="Emit a training sample every N kept frames (images are always written for all).")
    parser.add_argument("--head-camera", default="cam_stereo_left",
                        help="Slow-stream camera; must match deploy_policy.yml head_cameras.")
    parser.add_argument("--wrist-right-camera", default="cam_wrist_right")
    parser.add_argument("--wrist-left-camera", default="cam_wrist_left")
    parser.add_argument("--resize", type=int, nargs=2, default=None, metavar=("W", "H"),
                        help="Re-encode frames at this size (default: copy recorded JPEG bytes).")
    parser.add_argument("--instruction", default="", help="Fixed prompt for every sample (overrides --instruction-source).")
    parser.add_argument("--instruction-source", choices=("scene", "hdf5"), default="scene",
                        help="scene: scenes/<task>.yaml description, as sent at eval (default); "
                             "hdf5: each episode's meta/instruction (can differ from the eval prompt).")
    parser.add_argument("--no-active-dof", action="store_true")
    parser.add_argument("--action-space", choices=("joint", "eef62", "eef62abs"), default="joint",
                        help="joint: active joint targets (default); eef62: T-Rex native 62-D -- per arm\n"
                             "9-D EEF pose (iiwa FK) + 22 hand joints, delta-base actions (resolved by IK at eval); "
                             "eef62abs: same layout with absolute EEF targets.")
    parser.add_argument("--max-episodes", type=int, default=0, help="Convert only the first N episodes (0 = all).")
    parser.add_argument("--min-frames", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--tactile", action="store_true", help="Also write TacMap deform PNGs per frame.")
    parser.add_argument("--f6-dir", default="",
                        help="replay_f6.py outputs (<episode>.npz): write the calibrated fingertip F6 per frame.")
    parser.add_argument("--tactile-stats", default="",
                        help="compute_stats.py --sim-f6-dir output: real-sensor tactile_f6 stats + sim_f6 scales.")
    parser.add_argument("--tactile-subdir", default="tactile")
    parser.add_argument("--tactile-pack", action="store_true",
                        help="One [H, 10*H] PNG per frame instead of 10 PNGs.")
    parser.add_argument("--skip-rgb", action="store_true", help="Do not write camera JPEGs.")
    args = parser.parse_args()

    tac_entry = None
    if args.f6_dir:
        if not args.tactile_stats:
            parser.error("--f6-dir requires --tactile-stats")
        with open(args.tactile_stats) as fh:
            ts = json.load(fh)
        tac_entry = ts[next(iter(ts))]
        if "sim_f6" not in tac_entry or "tactile_f6" not in tac_entry:
            parser.error(f"{args.tactile_stats} lacks tactile_f6 / sim_f6 (run compute_stats.py --sim-f6-dir)")

    if not args.instruction and args.instruction_source == "scene":
        args.instruction = _scene_description(args.data_dir)
    print(f"[prompt] {args.instruction or '(per-episode meta/instruction)'}", flush=True)

    files = sorted(glob.glob(os.path.join(args.data_dir, "*.hdf5")))
    if args.max_episodes > 0:
        files = files[: args.max_episodes]
    if not files:
        raise SystemExit(f"No HDF5 files in {args.data_dir}")
    os.makedirs(args.output_dir, exist_ok=True)

    common = {
        "robot_key": args.robot_key,
        "output_dir": os.path.abspath(args.output_dir),
        "action_chunk": args.action_chunk,
        "sample_stride": max(1, args.sample_stride),
        "cameras": (args.head_camera, args.wrist_right_camera, args.wrist_left_camera),
        "resize": tuple(args.resize) if args.resize else None,
        "instruction": args.instruction,
        "active_dof": not args.no_active_dof,
        "min_frames": args.min_frames,
        "tactile": args.tactile,
        "tactile_subdir": args.tactile_subdir,
        "tactile_pack": args.tactile_pack,
        "skip_rgb": args.skip_rgb,
        "action_space": args.action_space,
        "f6_dir": os.path.abspath(args.f6_dir) if args.f6_dir else "",
        "sim_f6_cal": tac_entry["sim_f6"] if tac_entry else None,
    }
    tasks = [{**common, "path": p} for p in files]

    json_path = os.path.join(args.output_dir, f"{args.name}.json")
    stats_path = os.path.join(args.output_dir, f"{args.name}_statistics.json")
    actions, states, f6s, n_ok, n_samples = [], [], [], 0, 0
    track_errs, arm_lo, arm_hi, eef_names, arm_sum = [], {}, {}, None, {}
    with open(json_path + ".tmp", "w") as out, ProcessPoolExecutor(max_workers=args.num_workers) as pool:
        for res in pool.map(_convert_episode, tasks):
            if "skip" in res:
                print(f"[skip] {res['episode']}: {res['skip']}", flush=True)
                continue
            for sample in res["samples"]:
                out.write(json.dumps(sample, separators=(",", ":")) + "\n")
            n_samples += len(res["samples"])
            actions.append(res["action"])
            states.append(res["state"])
            if "tracking_error" in res:
                track_errs.append(res["tracking_error"])
                for s_, (sm, cnt) in res["arm_sum"].items():
                    acc = arm_sum.get(s_, (0.0, 0))
                    arm_sum[s_] = (acc[0] + sm, acc[1] + cnt)
                if eef_names is None:
                    eef_names = res["joint_names"]
                elif list(res["joint_names"]) != list(eef_names):
                    raise SystemExit(f"{res['episode']}: joint order differs from the first episode")
                for s_, (lo, hi) in res["arm_range"].items():
                    arm_lo[s_] = np.minimum(arm_lo.get(s_, lo), lo)
                    arm_hi[s_] = np.maximum(arm_hi.get(s_, hi), hi)
            if res.get("f6") is not None:
                f6s.append(res["f6"])
            n_ok += 1
            print(f"[ok] {res['episode']}: {len(res['action'])} frames, {len(res['samples'])} samples", flush=True)
    if not n_samples:
        os.remove(json_path + ".tmp")
        raise SystemExit("No usable episodes.")
    os.replace(json_path + ".tmp", json_path)

    action = np.concatenate(actions, axis=0)
    state = np.concatenate(states, axis=0)
    stats = {
        args.dataset_name: {
            "action": _stats(action),
            "state": _stats(state),
            # With --f6-dir: the midtrain real-sensor stats, so the simulated wrench is
            # normalized the way the pre-trained tactile expert expects.
            "tactile_f6": ({k: tac_entry["tactile_f6"][k] for k in ("q01", "q99", "mask")} if tac_entry else {
                "q01": [0.0] * TACTILE_F6_DIM,
                "q99": [1.0] * TACTILE_F6_DIM,
                "mask": [False] * TACTILE_F6_DIM,
            }),
            "tracking_error": (_tracking_error_stats(np.concatenate(track_errs, axis=0)) if track_errs else {}),
            **({"sim_f6": {**tac_entry["sim_f6"],
                           "data_stats": _stats(np.concatenate(f6s, axis=0))}} if f6s else {}),
            "num_transitions": int(action.shape[0]),
            "num_trajectories": n_ok,
            "meta": {
                "robot_key": args.robot_key,
                "active_dof": not args.no_active_dof,
                "action_dim": int(action.shape[-1]),
                "action_space": args.action_space,
                # IK joint limits for eval (eef62): the simulated arms go past the URDF/USD
                # limits, so keep the observed range (+-0.05 rad) next to the stats.
                **({"joint_names": list(eef_names)} if eef_names else {}),
                # nominal arm posture (mean qpos): IK pulls toward it in the EEF null space
                **({"posture": {s_: (sm / cnt).tolist() for s_, (sm, cnt) in arm_sum.items()}} if arm_sum else {}),
                **({"ik_limits": {s_: [(arm_lo[s_] - 0.05).tolist(), (arm_hi[s_] + 0.05).tolist()]
                                  for s_ in arm_lo}} if arm_lo else {}),
                "action_chunk": args.action_chunk,
                "cameras": dict(zip(VIEWS, common["cameras"])),
                "source_dir": os.path.abspath(args.data_dir),
                "tactile": bool(args.tactile),
                "f6": "sim_contact" if args.f6_dir else "none",
            },
        }
    }

    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"[done] {n_ok}/{len(files)} episodes, {n_samples} samples, action_dim={action.shape[-1]}")
    print(f"[done] {json_path}\n[done] {stats_path}")


if __name__ == "__main__":
    main()
