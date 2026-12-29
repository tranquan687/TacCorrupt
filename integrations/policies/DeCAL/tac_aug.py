"""Fault-augmented (FA) DeCAL training on Bench2Dex: TacCorrupt faults on the tactile inputs of each sample.

Enabled by b2d_register.py when DECAL_B2D_TAC_AUG is set, for example (the two FA baselines of the paper)::

    DECAL_B2D_TAC_AUG="p_clean=0.5,faults=taxel_dropout/site_loss/bias_drift/crosstalk,sev=1-5"
    DECAL_B2D_TAC_AUG="p_clean=0.8,faults=taxel_dropout/site_loss/bias_drift/crosstalk,sev=1-5"
    DECAL_B2D_TAC_AUG_STATS=<taccorrupt>/assets/f6_stats_t26.json

Each sample draws its fault with its own numpy RNG (seeded per DataLoader worker; torch's RNG, data order and image
augmentation are untouched). The corruptor acts on the policy INPUTS only, in time order: frame 0 (t - FRAME_OFFSET)
and frame 1 (t) of the ten deformation maps and of the F6 wrench, with its step counter set to the frame index (20 fps,
the policy rate), so bias drift ramps as in an evaluation episode. Frame 2 (t + FRAME_OFFSET) is the future-force /
future-deformation target and stays clean. The settings are saved as tac_aug.json next to every checkpoint.
"""

from __future__ import annotations

import json
import os

import numpy as np
import torch

from taccorrupt.augment import SEED_BASE, FaultAugmenter, parse_spec

AUG_FILE = "tac_aug.json"


class Augmenter(FaultAugmenter):
    def __init__(self, cfg: dict, f6_stats: str, fingers: list[str], deform_key: str, force_key: str) -> None:
        super().__init__(cfg, f6_stats)
        self.stats_path = f6_stats
        self.deform_keys = [deform_key.format(f) for f in fingers]  # (left, right) x thumb..pinky
        self.force_key = force_key
        self._rng = None
        self._pid = None

    def rng(self) -> np.random.Generator:
        if self._rng is None or self._pid != os.getpid():
            info = torch.utils.data.get_worker_info()
            seed = info.seed if info is not None else torch.initial_seed()
            self._rng = np.random.default_rng([seed % 2 ** 63, 0x7AC])
            self._pid = os.getpid()
        return self._rng

    def __call__(self, item: dict) -> dict:
        c = self.draw(self.rng())
        if c is None:
            return item
        deforms = [item[k] for k in self.deform_keys]          # each [3 frames, 3, H, W], gray RGB in [0, 1]
        force = item[self.force_key]                            # [3 frames, 60] raw wrench
        t_now = int(item["frame_index"])
        new_maps = [d.clone() for d in deforms]
        new_force = force.clone()
        for j, t in ((0, t_now - _offset()), (1, t_now)):      # inputs only, in time order; frame 2 = target
            c.t = max(t, 0)
            maps = np.stack([np.clip(np.round(d[j, 0].numpy() * 255.0), 0, 255).astype(np.uint8) for d in deforms])
            f6 = force[j].numpy().astype(np.float64).reshape(10, 6)
            maps, f6 = c.apply(maps, f6)
            for i, d in enumerate(new_maps):
                d[j] = torch.from_numpy(maps[i].astype(np.float32) / 255.0).to(d.dtype)[None].expand_as(d[j])
            new_force[j] = torch.from_numpy(f6.reshape(60)).to(force.dtype)
        item = dict(item)
        item.update(dict(zip(self.deform_keys, new_maps)))
        item[self.force_key] = new_force
        return item

    def describe(self) -> dict:
        return {**self.cfg, "f6_stats": self.stats_path, "seed_base": SEED_BASE, "frame_offset": _offset(),
                "corrupted": "input frames 0, 1 (t - offset, t); frame 2 (t + offset, target) clean"}


def _offset() -> int:
    import b2d_register
    return b2d_register.FRAME_OFFSET


def install(fingers: list[str]) -> Augmenter | None:
    spec = os.environ.get("DECAL_B2D_TAC_AUG", "")
    if not spec:
        return None
    from lerobot.datasets import transformed_dataset
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.DeCAL import modeling_decal

    stats = os.environ.get("DECAL_B2D_TAC_AUG_STATS")
    if not stats or not os.path.isfile(stats):
        raise FileNotFoundError(f"DECAL_B2D_TAC_AUG needs DECAL_B2D_TAC_AUG_STATS (f6 stats json), got {stats!r}")
    aug = Augmenter(parse_spec(spec), stats, fingers, "observation.tactile_deforms.{}_deform", "observation.tactile")

    def __getitem__(self, idx):
        return self._transform(aug(LeRobotDataset.__getitem__(self, idx)))

    transformed_dataset.TransformedLeRobotDataset.__getitem__ = __getitem__
    save = modeling_decal.DeCALPolicy._save_pretrained

    def _save_pretrained(self, save_directory):
        save(self, save_directory)
        with open(os.path.join(save_directory, AUG_FILE), "w") as f:
            json.dump(aug.describe(), f, indent=1)

    modeling_decal.DeCALPolicy._save_pretrained = _save_pretrained
    print(f"[b2d] TacCorrupt training augmentation: {aug.describe()}", flush=True)
    return aug
