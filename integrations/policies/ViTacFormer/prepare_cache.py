"""Extract a compact ViTacFormer training cache from Bench2Dex HDF5 demos.

The raw demos are ~160 MB each (occupancy grids, tacmaps, 6 cameras) and live on NFS; training
only needs the 4 ViTacFormer cameras, joint state/targets and the fingertip wrench.  One output
file per demo, holding only the kept frames (same filter as the T-Rex converter):

  qpos    [K, 58]  robot/qpos        in ViTacFormer order (see layout.py)
  action  [K, 58]  action/commanded  same order
  f6      [K, 60]  fingertip wrench  (right, left) x (thumb..pinky) x (Fx Fy Fz Mx My Mz), raw sim
  rgb/<cam> [K]    JPEG bytes as recorded (640x480)
  frames  [K]      source frame indices

  python policy/ViTacFormer/prepare_cache.py --src <task>/replay-generalization \
      --f6-dir <f6_sim/rg> --out <cache dir>/<task>
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from multiprocessing import Pool

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "TRex"))
import fingertip_f6  # noqa: E402
from layout import CAMERAS, f6_to_vitac, joint_permutation  # noqa: E402


def kept_indices(f: h5py.File) -> np.ndarray:
    """Valid frame indices before the homing marker (= convert_bench2dex_to_trex_json._kept_indices)."""
    n = int(f["robot/qpos"].shape[0])
    keep = np.asarray(f["frame_valid"][:], dtype=bool) if "frame_valid" in f else np.ones(n, bool)
    if "action/action_valid" in f:
        keep &= np.asarray(f["action/action_valid"][:], dtype=bool)
    keep &= np.isfinite(np.asarray(f["action/commanded"][:], dtype=np.float32)).all(axis=1)
    if "meta/homing_start_sim_step" in f and "time/sim_step" in f:
        marker = int(f["meta/homing_start_sim_step"][()])
        if marker >= 0:
            cutoff = int(np.searchsorted(np.asarray(f["time/sim_step"][:]), marker))
            if 1 <= cutoff < n:
                keep[cutoff:] = False
    return np.nonzero(keep)[0]


def convert(task: tuple[str, str, str]) -> str:
    path, f6_dir, out_dir = task
    name = os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(out_dir, name + ".h5")
    if os.path.exists(out):
        return f"{name}: exists"
    with h5py.File(path, "r") as f:
        idx = kept_indices(f)
        perm = joint_permutation([n.decode() if isinstance(n, bytes) else str(n) for n in f["robot/joint_names"][:]])
        qpos = np.asarray(f["robot/qpos"][:], np.float32)[idx][:, perm]
        action = np.asarray(f["action/commanded"][:], np.float32)[idx][:, perm]
        rgb = {cam: [bytes(f[f"cameras/{src}/rgb"][i]) for i in idx] for cam, src in CAMERAS}
    d = np.load(os.path.join(f6_dir, name + ".npz"), allow_pickle=True)
    f6 = fingertip_f6.align_to_frames(fingertip_f6.wrench_body(
        d["normal_w"], d["friction_w"], d["point_w"], d["body_pos_w"], d["body_quat_w"]))
    if idx.max() >= len(f6):
        raise ValueError(f"{name}: {len(f6)} replay frames, kept index up to {idx.max()}")
    f6 = f6_to_vitac(f6[idx]).astype(np.float32)

    tmp = out + ".tmp"
    with h5py.File(tmp, "w") as g:
        g["qpos"], g["action"], g["f6"], g["frames"] = qpos, action, f6, idx
        for cam, frames in rgb.items():
            ds = g.create_dataset(f"rgb/{cam}", (len(frames),), dtype=h5py.vlen_dtype(np.uint8))
            for i, b in enumerate(frames):
                ds[i] = np.frombuffer(b, np.uint8)
    os.replace(tmp, out)
    return f"{name}: {len(idx)} frames"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="dir of Bench2Dex episode_*.hdf5")
    ap.add_argument("--f6-dir", required=True, help="replay_f6.py outputs (<episode>.npz)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(args.src, "episode_*.hdf5")))
    with h5py.File(paths[0], "r") as f:  # Bench2Dex order of robot/qpos (= the eval client's joint vector)
        names = [n.decode() if isinstance(n, bytes) else str(n) for n in f["robot/joint_names"][:]]
    with open(os.path.join(args.out, "joint_names.json"), "w") as fh:
        json.dump(names, fh)
    with Pool(args.workers) as pool:
        for msg in pool.imap_unordered(convert, [(p, args.f6_dir, args.out) for p in paths]):
            print(msg, flush=True)
    print(f"{len(paths)} episodes -> {args.out}")


if __name__ == "__main__":
    main()
