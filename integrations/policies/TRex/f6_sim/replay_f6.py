r"""Dynamic commanded replay of a Bench2Dex episode with fingertip contact sensors.

Re-plays ``action/commanded`` through the PD controller exactly like
``tools/replay/replay_commanded.py`` (objects dynamic, same PhysX settings as
``main.py``), and records per 20 Hz frame, for the 10 Sharpa fingertip
elastomer bodies, the PhysX contact data needed for a real 6-axis wrench:

  normal_w   [T, 10, M, 3]  normal contact force per filter object (N, world)
  friction_w [T, 10, M, 3]  friction (shear) force per filter object (N, world)
  point_w    [T, 10, M, 3]  mean contact point per filter object (world, NaN if none)
  body_pos_w / body_quat_w  elastomer body pose (wxyz)

Forces are averaged over the ``step_stride`` physics steps of a frame. It also
records robot qpos / applied torque (HDF5 joint order) and object poses, so the
replay can be checked against the source episode.

    python policy/TRex/f6_sim/replay_f6.py --hdf5 <episode.hdf5> --out <ep.npz> \
        --restore-generalization --headless
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

try:
    import pinocchio  # noqa: F401  (mirrors run_policy.py – pre-Isaac import)
except ImportError:
    pass

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Commanded replay with fingertip contact sensors.")
parser.add_argument("--hdf5", type=str, required=True)
parser.add_argument("--out", type=str, required=True, help="Output .npz path.")
parser.add_argument("--scene", type=str, default=None)
parser.add_argument("--warmup-steps", type=int, default=60)
parser.add_argument("--max-frames", type=int, default=0)
parser.add_argument("--restore-generalization", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = False

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import h5py  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.sensors import ContactSensor, ContactSensorCfg  # noqa: E402
from isaaclab.utils.io import load_yaml  # noqa: E402

from build import (  # noqa: E402
    build_scene,
    dict_to_generalization_sample,
    parse_scene_generalization_config,
    resolve_sample_paths,
)
from robots.gravity_compensation import GravityCompensator  # noqa: E402
from utils.episode_runtime import initialize_scene_runtime_state  # noqa: E402
from utils.runtime_helpers import (  # noqa: E402
    is_kinematic_rigid_object,
    update_sim_objects,
    write_articulation_targets,
)
from utils.scene_paths import resolve_scene_yaml_path  # noqa: E402

from policy.TRex.fingertip_f6 import TIP_BODIES, find_tip_prims  # noqa: E402


def _names(arr) -> list[str]:
    return [n.decode() if isinstance(n, bytes) else str(n) for n in arr]


def _joint_map(src: list[str], dst: list[str]) -> dict[int, int]:
    lookup = {n: i for i, n in enumerate(dst)}
    return {s: lookup[n] for s, n in enumerate(src) if n in lookup}


def main() -> None:
    hdf5_path = os.path.abspath(args_cli.hdf5)
    with h5py.File(hdf5_path, "r") as f:
        recorded_scene_file = f["meta/scene_file"][()].decode()
        scene_name = f["meta/scene_name"][()].decode() if "meta/scene_name" in f else None
        robot_key = f["meta/robot_key"][()].decode()
        data_fps = int(f["meta/fps"][()])
        frame_count = int(f["meta/frame_count"][()])
        stride = int(f["meta/step_stride"][()])
        qpos_rec = f["robot/qpos"][:]
        joint_names = _names(f["robot/joint_names"][:])
        commanded = f["action/commanded"][:]
        action_names = _names(f["action/action_names"][:]) if "action/action_names" in f else joint_names
        action_valid = f["action/action_valid"][:].astype(bool)
        obj_ids = list(f["objects"].keys())
        obj_pose_rec = {o: f[f"objects/{o}/pose_world"][:] for o in obj_ids}
        sample_json = config_json = None
        if "meta/scene_generalization_sample" in f:
            raw = f["meta/scene_generalization_sample"][()]
            sample_json = json.loads(raw.decode() if isinstance(raw, bytes) else str(raw))
        if "meta/scene_generalization_config" in f:
            raw = f["meta/scene_generalization_config"][()]
            config_json = json.loads(raw.decode() if isinstance(raw, bytes) else str(raw))
    scene_file = resolve_scene_yaml_path(
        cli_scene_path=args_cli.scene, recorded_scene_path=recorded_scene_file,
        recorded_scene_name=scene_name, script_dir=REPO_ROOT,
    )
    if args_cli.max_frames > 0:
        frame_count = min(frame_count, args_cli.max_frames)

    physics_dt = 1.0 / (data_fps * stride)
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(
        dt=physics_dt, device=args_cli.device,
        physx=sim_utils.PhysxCfg(  # same as main.py (data collection)
            enable_ccd=True, enable_stabilization=True, bounce_threshold_velocity=0.01,
            gpu_max_rigid_contact_count=2**23, gpu_max_rigid_patch_count=2**22,
        ),
    ))
    task = load_yaml(scene_file)

    gen_cfg = gen_sample = None
    if args_cli.restore_generalization:
        from build.generalization import ObjectGeneralizationCfg, _find_dataset_root
        sample_json = resolve_sample_paths(sample_json, _find_dataset_root(REPO_ROOT))
        gen_cfg = parse_scene_generalization_config(config_json)
        gen_cfg.spatial.object_pose = ObjectGeneralizationCfg(enabled=False)
        gen_sample = dict_to_generalization_sample(sample_json)
        gen_sample.robot_key = robot_key

    runtime = build_scene(
        task, os.path.dirname(scene_file), robot_key=robot_key,
        generalization_enabled=gen_cfg is not None,
        generalization_cfg=gen_cfg, generalization_sample=gen_sample,
    )
    objects = runtime["interactive_objects"]
    object_prim_paths = runtime["object_prim_paths"]

    # Fingertip contact sensors (must exist before sim.reset()). Friction forces and
    # contact points need explicit filter prims: every task object (not the robot).
    robot_prim = str(runtime.get("robot_pose", {}).get("prim_path", "/World/Objects/GlobalRobot"))
    filters = [p for o, p in object_prim_paths.items() if o in obj_ids]
    tip_paths = find_tip_prims(robot_prim)
    sensors = []
    for path in tip_paths:
        sim_utils.activate_contact_sensors(path, threshold=0.0)
        sensors.append(ContactSensor(ContactSensorCfg(
            prim_path=path, update_period=0.0, filter_prim_paths_expr=filters,
            track_contact_points=True, track_friction_forces=True,
            max_contact_data_count_per_prim=32,
        )))
    print(f"[replay_f6] tips: {tip_paths[0]} ... ({len(tip_paths)})")
    print(f"[replay_f6] filters ({len(filters)}): {filters}")

    sim.reset()
    groups, controlled, _, _, hold_targets = initialize_scene_runtime_state(
        sim=sim, physics_dt=physics_dt, interactive_objects=objects,
        object_prim_paths=object_prim_paths,
        object_display_colors=runtime.get("object_display_colors", {}),
        collector=None, app_running_state_fn=lambda: simulation_app.is_running(),
    )
    robot = groups.robot_articulation
    gravity_comp = GravityCompensator(robot)
    robot_names = list(robot.joint_names)
    qmap = _joint_map(joint_names, robot_names)
    amap = _joint_map(action_names, robot_names)
    tip_idx = [list(robot.body_names).index(b) for b in TIP_BODIES]

    # Initial state from frame 0 (measured qpos, recorded object poses).
    q0 = robot.data.default_joint_pos.clone()
    for h, r in qmap.items():
        q0[0, r] = float(qpos_rec[0, h])
    robot.write_joint_state_to_sim(q0, torch.zeros_like(q0))
    for o in obj_ids:
        obj = objects.get(o)
        if obj is None or not hasattr(obj, "write_root_pose_to_sim"):
            continue
        p = obj_pose_rec[o][0]
        obj.write_root_pose_to_sim(torch.tensor([[p[0], p[1], p[2], p[6], p[3], p[4], p[5]]],
                                                dtype=torch.float32, device=sim.device))
        if hasattr(obj, "write_root_velocity_to_sim") and not is_kinematic_rigid_object(obj):
            obj.write_root_velocity_to_sim(torch.zeros((1, 6), dtype=torch.float32, device=sim.device))
    target = hold_targets.get(id(robot))
    if target is None:
        target = robot.data.joint_pos.clone()
        hold_targets[id(robot)] = target
    target.copy_(q0)

    def step_physics():
        gravity_comp.apply()
        write_articulation_targets(controlled, hold_targets)
        sim.step()
        update_sim_objects(objects.values(), physics_dt)
        for s in sensors:
            s.update(physics_dt, force_recompute=True)

    for _ in range(args_cli.warmup_steps):
        step_physics()

    M = len(filters)
    T = frame_count
    rec = {
        "normal_w": np.zeros((T, 10, M, 3), np.float32),
        "friction_w": np.zeros((T, 10, M, 3), np.float32),
        "point_w": np.full((T, 10, M, 3), np.nan, np.float32),
        "body_pos_w": np.zeros((T, 10, 3), np.float32),
        "body_quat_w": np.zeros((T, 10, 4), np.float32),
        "qpos": np.zeros((T, len(joint_names)), np.float32),
        "torque": np.zeros((T, len(joint_names)), np.float32),
        "obj_pose": np.zeros((T, len(obj_ids), 7), np.float32),  # xyz + xyzw, like the HDF5
    }
    h_of_r = np.array([qmap[h] for h in range(len(joint_names))])
    prev = target[0].detach().cpu().numpy().copy()
    cur = prev.copy()
    t0 = time.monotonic()
    for t in range(T):
        if action_valid[t]:
            nxt = cur.copy()
            for a, r in amap.items():
                v = float(commanded[t, a])
                if not np.isnan(v):
                    nxt[r] = v
            prev, cur = cur, nxt
        n_acc = np.zeros((10, M, 3)); f_acc = np.zeros((10, M, 3))
        p_acc = np.zeros((10, M, 3)); p_cnt = np.zeros((10, M, 1))
        for k in range(stride):  # 20 Hz -> 60 Hz linear interpolation, as replay_commanded.py
            a = (k + 1) / stride
            target[0, :] = torch.from_numpy((1 - a) * prev + a * cur).to(target)
            step_physics()
            for i, s in enumerate(sensors):
                d = s.data
                n_acc[i] += d.force_matrix_w[0, 0].cpu().numpy()
                f_acc[i] += d.friction_forces_w[0, 0].cpu().numpy()
                p = d.contact_pos_w[0, 0].cpu().numpy()
                ok = np.isfinite(p).all(-1, keepdims=True)
                p_acc[i] += np.where(ok, p, 0.0); p_cnt[i] += ok
        rec["normal_w"][t] = n_acc / stride
        rec["friction_w"][t] = f_acc / stride
        rec["point_w"][t] = np.where(p_cnt > 0, p_acc / np.maximum(p_cnt, 1), np.nan)
        rec["body_pos_w"][t] = robot.data.body_pos_w[0, tip_idx].cpu().numpy()
        rec["body_quat_w"][t] = robot.data.body_quat_w[0, tip_idx].cpu().numpy()
        rec["qpos"][t] = robot.data.joint_pos[0].cpu().numpy()[h_of_r]
        rec["torque"][t] = robot.data.applied_torque[0].cpu().numpy()[h_of_r]
        for j, o in enumerate(obj_ids):
            obj = objects.get(o)
            if obj is not None and hasattr(obj, "data"):
                pw = obj.data.root_pos_w[0].cpu().numpy(); qw = obj.data.root_quat_w[0].cpu().numpy()
                rec["obj_pose"][t, j] = np.r_[pw, qw[1:], qw[:1]]
        if (t + 1) % 100 == 0:
            err = np.abs(rec["qpos"][t] - qpos_rec[t]).max()
            print(f"[replay_f6] {t + 1}/{T}  wall {time.monotonic() - t0:.0f}s  max|q-q_rec| {err:.3f}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args_cli.out)), exist_ok=True)
    np.savez_compressed(
        args_cli.out, **rec, tip_bodies=np.array(TIP_BODIES), filters=np.array(filters),
        obj_ids=np.array(obj_ids), joint_names=np.array(joint_names), hdf5=hdf5_path,
    )
    print(f"[replay_f6] wrote {args_cli.out} ({T} frames, {time.monotonic() - t0:.0f}s)", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
