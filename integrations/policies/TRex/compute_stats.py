"""Compute T-Rex q01/q99 normalization stats from Bench2Dex replay HDF5 episodes.

Writes a ``stats_data.json`` in the T-Rex sidecar format
(``{dataset_name: {"action": {q01,q99,mask,...}, "state": {...}}}``) for the
joint-space (active-DOF) action space used by the Bench2Dex T-Rex adapter.

Each episode is truncated at ``meta/homing_start_sim_step`` (first frame whose
``time/sim_step`` >= marker) so return-to-home motion is excluded, as the
Bench2Dex README requires.

    python policy/TRex/compute_stats.py \
        --data-dir <teleopdata>/dataset/26_canned_food_tray_line_arrangement/replay-generalization \
        --robot-key multi_iiwa7_with_sharpa \
        --output policy/TRex/stats/26_iiwa7_sharpa_stats.json

With ``--sim-f6-dir <dir> --reference-stats <ckpt>/stats_data.json`` it also reads the
``policy/TRex/f6_sim/replay_f6.py`` outputs (``<episode>.npz``), fits the sim -> real
fingertip-F6 calibration against the checkpoint's real-sensor ``tactile_f6`` stats
(see ``fingertip_f6.py``) and stores both in the output.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import h5py
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from robots.active_dof_utils import get_active_dof_info_for_hdf5, select_active  # noqa: E402
from policy.TRex import fingertip_f6  # noqa: E402


def _cutoff_index(f: h5py.File) -> int:
    n = int(f["robot/qpos"].shape[0])
    if "meta/homing_start_sim_step" not in f or "time/sim_step" not in f:
        return n
    marker = int(f["meta/homing_start_sim_step"][()])
    if marker < 0:
        return n
    sim_step = np.asarray(f["time/sim_step"][:])
    hits = np.nonzero(sim_step >= marker)[0]
    return int(hits[0]) if hits.size else n


def _stats(data: np.ndarray) -> dict:
    q01 = np.quantile(data, 0.01, axis=0)
    q99 = np.quantile(data, 0.99, axis=0)
    # Constant dims stay unnormalized (mask False) so they pass through as-is.
    mask = (q99 - q01) > 1e-6
    return {
        "mean": data.mean(axis=0).tolist(),
        "std": data.std(axis=0).tolist(),
        "min": data.min(axis=0).tolist(),
        "max": data.max(axis=0).tolist(),
        "q01": q01.tolist(),
        "q99": q99.tolist(),
        "mask": mask.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", required=True, help="Directory of replay episode_*.hdf5 files.")
    parser.add_argument("--robot-key", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dataset-name", default="bench2dex")
    parser.add_argument("--no-active-dof", action="store_true", help="Keep full DOF instead of active DOF.")
    parser.add_argument("--sim-f6-dir", default=None,
                        help="replay_f6.py outputs (<episode>.npz): fit the fingertip-F6 calibration.")
    parser.add_argument("--reference-stats", default=None,
                        help="Checkpoint stats_data.json holding the real-sensor tactile_f6 stats.")
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.data_dir, "*.hdf5")))
    if not files:
        raise SystemExit(f"No HDF5 files in {args.data_dir}")

    if args.sim_f6_dir and not args.reference_stats:
        parser.error("--sim-f6-dir requires --reference-stats")

    actions, states, f6_raw, f6_contact = [], [], [], []
    used = 0
    for path in files:
        try:
            with h5py.File(path, "r") as f:
                robot_key = f["meta/robot_key"][()]
                robot_key = robot_key.decode() if isinstance(robot_key, bytes) else str(robot_key)
                if robot_key != args.robot_key:
                    print(f"[skip] {os.path.basename(path)}: robot_key={robot_key}")
                    continue
                end = _cutoff_index(f)
                valid = np.asarray(f["action/action_valid"][:end], dtype=bool)
                act = np.asarray(f["action/commanded"][:end], dtype=np.float32)[valid]
                qpos = np.asarray(f["robot/qpos"][:end], dtype=np.float32)[valid]
            if args.sim_f6_dir:
                npz = os.path.join(args.sim_f6_dir, os.path.splitext(os.path.basename(path))[0] + ".npz")
                if not os.path.exists(npz):
                    print(f"[skip] {os.path.basename(path)}: no fingertip-F6 replay {npz}")
                    continue
                d = np.load(npz, allow_pickle=True)
                f6_raw.append(fingertip_f6.wrench_body(d["normal_w"], d["friction_w"], d["point_w"],
                                                       d["body_pos_w"], d["body_quat_w"]))
                f6_contact.append(fingertip_f6.normal_magnitude(d["normal_w"]) > fingertip_f6.CONTACT_N)
        except OSError as exc:
            print(f"[skip] {os.path.basename(path)}: {exc}")
            continue
        if not args.no_active_dof:
            # Active joints indexed in the HDF5's own (runtime) joint order, not URDF order.
            info = get_active_dof_info_for_hdf5(path)
            if info is None:
                print(f"[skip] {os.path.basename(path)}: no robot/joint_names for active-DOF mapping")
                continue
            act = select_active(act, info)
            qpos = select_active(qpos, info)
        actions.append(act)
        states.append(qpos)
        used += 1

    if not actions:
        raise SystemExit("No usable episodes.")
    action = np.concatenate(actions, axis=0)
    state = np.concatenate(states, axis=0)
    out = {args.dataset_name: {"action": _stats(action), "state": _stats(state)}}
    out[args.dataset_name]["meta"] = {
        "robot_key": args.robot_key,
        "active_dof": not args.no_active_dof,
        "action_dim": int(action.shape[1]),
        "num_episodes": used,
        "num_frames": int(action.shape[0]),
        "source_dir": os.path.abspath(args.data_dir),
    }
    if args.sim_f6_dir:
        with open(args.reference_stats) as f:
            ref = json.load(f)
        ref_f6 = next(iter(ref.values()))["tactile_f6"]
        raw, contact = np.concatenate(f6_raw, axis=0), np.concatenate(f6_contact, axis=0)
        cal = fingertip_f6.fit_calibration(raw, contact, ref_f6["q01"], ref_f6["q99"])
        calibrated = fingertip_f6.calibrate(raw, cal)
        out[args.dataset_name]["tactile_f6"] = {k: ref_f6[k] for k in ("q01", "q99", "mask")}
        out[args.dataset_name]["sim_f6"] = {
            **cal,
            "tip_bodies": list(fingertip_f6.TIP_BODIES),
            "reference_stats": os.path.abspath(args.reference_stats),
            "replay_dir": os.path.abspath(args.sim_f6_dir),
            "num_frames": int(len(raw)),
            "contact_frame_fraction": float(contact.any(axis=1).mean()),
            "calibrated_contact_q01": np.quantile(calibrated[contact], 0.01, axis=0).tolist(),
            "calibrated_contact_q99": np.quantile(calibrated[contact], 0.99, axis=0).tolist(),
        }
        print(f"[stats] sim F6: {len(raw)} frames, contact fraction "
              f"{out[args.dataset_name]['sim_f6']['contact_frame_fraction']:.3f}, "
              f"scale + {np.round(cal['pos'], 3).tolist()} - {np.round(cal['neg'], 3).tolist()}")
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[stats] {used} episodes, {action.shape[0]} frames, action_dim={action.shape[1]} -> {args.output}")


if __name__ == "__main__":
    main()
