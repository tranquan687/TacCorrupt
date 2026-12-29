"""Convert Bench2Dex HDF5 demos to a DeCAL LeRobot v3.0 dataset (robot_type b2d_iiwa7_sharpa).

Per kept frame (same filter as the T-Rex converter: valid, before the homing marker):
  observation.state    [58] robot/qpos        left arm 7 | right arm 7 | left hand 22 | right hand 22
  action               [58] action/commanded  same order (absolute joint targets)
  observation.tactile  [60] raw simulated fingertip wrench, (left, right) x (thumb..pinky) x 6
  observation.images.{cam_front, cam_left_wrist, cam_right_wrist}   480x640 RGB
  observation.tactile_deforms.<finger>_deform                      240x240 TacMap as RGB
  task                 meta/instruction

Run in the decal env (writes ${HF_LEROBOT_HOME}/<repo_id>):
  HF_LEROBOT_HOME=<lerobot data dir> python policy/DeCAL/convert_b2d_to_lerobot.py \
      --src <task>/replay-generalization --f6-dir <f6_sim/rg> --repo-id b2d/t26_replay
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import sys

import cv2
import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "TRex"))
sys.path.insert(0, os.path.join(HERE, "..", "ViTacFormer"))
import fingertip_f6  # noqa: E402
from prepare_cache import kept_indices  # noqa: E402

import b2d_register as reg  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.utils.constants import HF_LEROBOT_HOME  # noqa: E402


def features() -> dict:
    def video(h, w):
        return {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channel"]}

    names58 = ["left_arm", "right_arm", "left_hand", "right_hand"]
    out = {
        "observation.state": {"dtype": "float32", "shape": (reg.STATE_DIM,), "names": names58},
        "observation.tactile": {"dtype": "float32", "shape": (60,), "names": ["left_tactile", "right_tactile"]},
        "action": {"dtype": "float32", "shape": (reg.STATE_DIM,), "names": names58},
    }
    out.update({f"observation.images.{cam}": video(480, 640) for cam in reg.CAMERAS})
    out.update({f"observation.tactile_deforms.{f}_deform": video(240, 240) for f in reg.FINGERS})
    return out


def episode(path: str, f6_dir: str) -> dict:
    name = os.path.splitext(os.path.basename(path))[0]
    with h5py.File(path, "r") as f:
        idx = kept_indices(f)
        names = [n.decode() if isinstance(n, bytes) else str(n) for n in f["robot/joint_names"][:]]
        perm = reg.state_permutation(names)
        sites = [s.decode() if isinstance(s, bytes) else str(s) for s in f["robot/tactile/meta/site_names"][:]]
        instr = f["meta/instruction"][()]
        out = {
            "name": name,
            "task": instr.decode() if isinstance(instr, bytes) else str(instr),
            "state": np.asarray(f["robot/qpos"][:], np.float32)[idx][:, perm],
            "action": np.asarray(f["action/commanded"][:], np.float32)[idx][:, perm],
            "rgb": {cam: [bytes(f[f"cameras/{src}/rgb"][i]) for i in idx] for cam, src in reg.CAMERAS.items()},
            "tacmap": {},
        }
        for finger in reg.FINGERS:  # site names: <side>_<finger>_elastomer, right side may carry multi_
            site = next(s for s in sites if s.removeprefix("multi_").startswith(finger + "_"))
            out["tacmap"][finger] = np.asarray(f[f"robot/tactile/tacmap/{site}"][:])[idx]
    d = np.load(os.path.join(f6_dir, name + ".npz"), allow_pickle=True)
    f6 = fingertip_f6.align_to_frames(fingertip_f6.wrench_body(
        d["normal_w"], d["friction_w"], d["point_w"], d["body_pos_w"], d["body_quat_w"]))
    out["tactile"] = f6[idx].reshape(len(idx), 60).astype(np.float32)  # already (left, right) x fingers
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--f6-dir", required=True)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--image-writer-processes", type=int, default=8)
    ap.add_argument("--image-writer-threads", type=int, default=4)
    args = ap.parse_args()

    root = HF_LEROBOT_HOME / args.repo_id
    if root.exists():
        shutil.rmtree(root)
    ds = LeRobotDataset.create(
        repo_id=args.repo_id, fps=reg.FPS, robot_type=reg.ROBOT_TYPE, features=features(), use_videos=True,
        image_writer_processes=args.image_writer_processes, image_writer_threads=args.image_writer_threads)
    paths = sorted(glob.glob(os.path.join(args.src, "episode_*.hdf5")))
    for k, path in enumerate(paths):
        ep = episode(path, args.f6_dir)
        for t in range(len(ep["state"])):
            frame = {"observation.state": ep["state"][t], "action": ep["action"][t],
                     "observation.tactile": ep["tactile"][t], "task": ep["task"]}
            for cam, frames in ep["rgb"].items():
                frame[f"observation.images.{cam}"] = cv2.cvtColor(
                    cv2.imdecode(np.frombuffer(frames[t], np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            for finger, maps in ep["tacmap"].items():
                frame[f"observation.tactile_deforms.{finger}_deform"] = cv2.cvtColor(maps[t], cv2.COLOR_GRAY2RGB)
            ds.add_frame(frame)
        ds.save_episode()
        print(f"[{k + 1}/{len(paths)}] {ep['name']}: {len(ep['state'])} frames", flush=True)
    ds.finalize()
    print(f"{len(paths)} episodes -> {root}")


if __name__ == "__main__":
    main()
