"""Per-channel 1st / 99th percentiles of the simulated fingertip F6 over contact frames (|force| > 1e-3), from
replayed demonstrations -> the stats JSON used by TacCorrupt to scale the faults.

    python scripts/f6_stats.py <replay npz dir> <out.json> [--stride 4]

The paper's file (assets/f6_stats_t26.json) used every 4th replay of the canned-food task.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from taccorrupt.f6 import align_to_frames, wrench_body  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("replay_dir")
ap.add_argument("out")
ap.add_argument("--stride", type=int, default=4)
a = ap.parse_args()
rows = []
for p in sorted(glob.glob(os.path.join(a.replay_dir, "*.npz")))[:: a.stride]:
    d = np.load(p, allow_pickle=True)
    rows.append(align_to_frames(wrench_body(d["normal_w"], d["friction_w"], d["point_w"], d["body_pos_w"],
                                            d["body_quat_w"])))
f6 = np.concatenate(rows)                                   # [N, 10, 6]
q01, q99, n = np.zeros((10, 6)), np.zeros((10, 6)), []
for s in range(10):
    c = np.linalg.norm(f6[:, s, :3], axis=1) > 1e-3
    n.append(int(c.sum()))
    q01[s], q99[s] = np.percentile(f6[c, s], 1, axis=0), np.percentile(f6[c, s], 99, axis=0)
print("frames", len(f6), "contact frames per pad", n)
with open(a.out, "w") as f:
    json.dump({"bench2dex": {"tactile_f6": {"q01": q01.reshape(-1).tolist(), "q99": q99.reshape(-1).tolist(),
                                            "contact_frames": n}}}, f, indent=1)
