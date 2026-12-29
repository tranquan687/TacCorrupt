"""Train ViTacFormer on Bench2Dex with the upstream training loop (imitate_episodes.train_bc).

Only the data side is replaced: Bench2DexViTac instead of their HaPipelineV2 dataset, and a
forward_pass that normalizes the Bench2Dex 58-D layout (layout.py) as one field and skips their
21-joint hand mask.  Model, losses, future-tactile curriculum, LR schedule and checkpoint format
are upstream's.

  python policy/ViTacFormer/train_b2d.py --vitac-root <ViTacFormer clone> \
      --cache <cache dir>/<task> --ckpt-dir <dir> --use_tactile \
      --num_epochs 100 --batch_size 16

A run killed part-way continues from its last 5-epoch checkpoint with the same arguments plus
--resume_path <run dir>/policy_resume.ckpt (same run dir, optimizer / scheduler / epoch restored).
"""

from __future__ import annotations

import argparse
import os
import pickle
import shutil
import sys
import types
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def import_upstream(vitac_root: str):
    """Import imitate_episodes without its HaPipelineV2 data configs (they query the GPU and
    need the ha_data package at import time)."""
    sys.path.insert(0, vitac_root)
    for name, attrs in {
        "dataset.data": {"data": {"train": {}, "val": {}}},
        "dataset.data_tactile": {"data_tactile": {"train": {}, "val": {}}},
        "dataset.ha_pipelinev2_dataset": {"HaPipelineV2DatasetD020": None},
    }.items():
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        sys.modules[name] = mod
    # Under the Bench2Dex policy server, Bench2Dex's own top-level packages (utils, ...) are already
    # imported and would shadow upstream's: set them aside while upstream imports, then restore them
    # (upstream keeps references to its own modules).
    top = {os.path.splitext(e)[0] for e in os.listdir(vitac_root) if e.endswith(".py") or
           os.path.isdir(os.path.join(vitac_root, e))}
    shadowed = {k: v for k, v in sys.modules.items()
                if k.split(".")[0] in top and k not in ("dataset",) and not k.startswith("dataset.")
                and not os.path.abspath(getattr(v, "__file__", None) or "").startswith(os.path.abspath(vitac_root))}
    for k in shadowed:
        del sys.modules[k]
    try:
        import imitate_episodes
    finally:
        sys.modules.update(shadowed)

    return imitate_episodes


def make_forward_pass(b2d):
    def forward_pass(data, policy, normalizer, device, use_tactile, use_gt_tactile=None):
        qpos = normalizer[b2d.QPOS_KEY].normalize(data["lowdim"])
        qpos = qpos.reshape(qpos.shape[0], -1).to(device)
        action = normalizer[b2d.ACTION_KEY].normalize(data["action"]).to(device)
        image, is_pad = data["image"].to(device), data["action_mask"].to(device)
        if not use_tactile:
            return policy(qpos, image, action, is_pad, device)
        if use_gt_tactile is None:
            raise ValueError("use_gt_tactile must be specified for tactile training/evaluation")
        tactile = normalizer[b2d.TAC_KEY].normalize(data["tactile"])
        tactile = tactile.reshape(tactile.shape[0], -1).to(device)
        tactile_next = normalizer[b2d.TAC_NEXT_KEY].normalize(data["tactile_next"]).to(device)
        return policy(qpos, image, action, is_pad, device, tactile, tactile_next, use_gt_tactile=use_gt_tactile)

    return forward_pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vitac-root", default=os.environ.get("VITAC_ROOT", "ViTacFormer"))
    ap.add_argument("--cache", required=True, help="prepare_cache.py output dir")
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--task_name", default="b2d")
    ap.add_argument("--use_tactile", action="store_true")
    ap.add_argument("--tactile_teacher_forcing_epochs", type=int, default=75)
    ap.add_argument("--num_epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--kl_weight", type=int, default=10)
    ap.add_argument("--chunk_size", type=int, default=100)
    ap.add_argument("--hidden_dim", type=int, default=512)
    ap.add_argument("--dim_feedforward", type=int, default=3200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--max_batches", type=int, default=0, help="smoke test: stop each epoch after N batches")
    ap.add_argument("--keep_periodic", action="store_true", help="keep upstream's every-5-epoch checkpoints")
    ap.add_argument("--resume_path", default=None, help="policy_resume.ckpt of a killed run: continue that run")
    args = ap.parse_args()

    ie = import_upstream(args.vitac_root)
    import torch
    from torch.utils.data import DataLoader, Subset

    import b2d_dataset as b2d
    from layout import CAMERAS

    ie.set_seed(1)
    if args.resume_path:  # continue in the killed run's dir, with its saved statistics
        ckpt_dir = os.path.dirname(os.path.abspath(args.resume_path))
        run = os.path.basename(ckpt_dir)
    else:
        run = datetime.now().strftime("%Y%m%d_%H%M%S") + ("_tactile" if args.use_tactile else "")
        ckpt_dir = os.path.join(args.ckpt_dir, run)
    os.makedirs(ckpt_dir, exist_ok=True)

    dataset = b2d.Bench2DexViTac(args.cache, train=True)
    if args.resume_path:
        with open(os.path.join(ckpt_dir, "normalize.pkl"), "rb") as f:
            normalizer = pickle.load(f)
    else:
        stats = dataset.norm_stats()
        normalizer = b2d.make_normalizer(stats)
        with open(os.path.join(ckpt_dir, "dataset_stats.pkl"), "wb") as f:
            pickle.dump(stats, f)
        with open(os.path.join(ckpt_dir, "normalize.pkl"), "wb") as f:
            pickle.dump(normalizer, f)

    train_set = dataset
    if args.max_batches:
        train_set = Subset(dataset, torch.randperm(len(dataset))[: args.max_batches * args.batch_size].tolist())
        train_set.postprocess = dataset.postprocess
    loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                        pin_memory=False, persistent_workers=args.num_workers > 0, drop_last=True)

    camera_names = [cam for cam, _ in CAMERAS]
    policy_config = {
        "lr": args.lr, "num_queries": args.chunk_size, "kl_weight": args.kl_weight,
        "hidden_dim": args.hidden_dim, "dim_feedforward": args.dim_feedforward,
        "lr_backbone": 1e-5, "backbone": "resnet18", "enc_layers": 4, "dec_layers": 7, "nheads": 8,
        "camera_names": camera_names, "use_tactile": args.use_tactile,
    }
    curriculum = ({"version": 1, "mode": "hard_switch",
                   "teacher_forcing_epochs": args.tactile_teacher_forcing_epochs} if args.use_tactile else None)
    config = {
        "num_epochs": args.num_epochs, "ckpt_dir": ckpt_dir, "episode_len": 10000, "state_dim": 58,
        "lr": args.lr, "policy_class": "ACT", "onscreen_render": False, "policy_config": policy_config,
        "task_name": args.task_name, "seed": args.seed, "temporal_agg": False, "camera_names": camera_names,
        "use_tactile": args.use_tactile, "future_tactile_curriculum": curriculum,
        "lr_config": {"policy": "CosineAnnealing", "warmup": "linear", "warmup_iters": 1000,
                      "warmup_ratio": 0.1, "min_lr_ratio": 0.1},
        "normalization": ie._normalization_metadata(ckpt_dir),
    }
    with open(os.path.join(ckpt_dir, "b2d_args.txt"), "a" if args.resume_path else "w") as f:
        f.write(" ".join(sys.argv) + "\n")
    shutil.copy2(os.path.join(args.cache, "joint_names.json"), ckpt_dir)  # deploy maps the client vector with it

    if not args.keep_periodic:
        # Keep only policy_last.ckpt for eval: train_bc also saves a policy_best copy of the last
        # one (no validation split here), and a full checkpoint every 5 epochs, which overwrites
        # a single policy_resume.ckpt (atomically) so a killed run can continue.
        torch_save = torch.save

        def save(obj, f, *a, **kw):
            name = os.path.basename(str(f))
            if name == "policy_best.ckpt":
                return None
            if name.startswith("policy_epoch_"):
                dst = os.path.join(os.path.dirname(str(f)), "policy_resume.ckpt")
                torch_save(obj, dst + ".tmp", *a, **kw)
                os.replace(dst + ".tmp", dst)
                print(f"[b2d] resume checkpoint: epoch {obj['epoch']} -> {dst}", flush=True)
                return None
            return torch_save(obj, f, *a, **kw)

        torch.save = save

    ie.forward_pass = make_forward_pass(b2d)
    checkpoint_info = (ie._prepare_training_checkpoint(args.resume_path, policy_config, curriculum)
                       if args.resume_path else None)
    epoch, metric, selection = ie.train_bc(loader, normalizer, train_set, run, config,
                                           checkpoint_info=checkpoint_info)
    print(f"Checkpoint selection: {selection}, metric {metric:.6f} @ epoch{epoch} -> {ckpt_dir}")


if __name__ == "__main__":
    main()
