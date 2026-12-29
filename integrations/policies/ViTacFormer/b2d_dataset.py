"""ViTacFormer training samples from a prepare_cache.py cache (Bench2Dex, 20 Hz).

Mirrors ViTacFormer's dataset/data_tactile.py pipeline, with its 30 Hz strides mapped to time:
  lowdim       [6, 58]   qpos history, stride 2 frames (0.1 s, theirs: 3 @ 30 Hz), ends at t
  action       [100, 58] commanded[t : t+100] - qpos[t]   (5 s; theirs 3.3 s)
  tactile      [18, 120] wrench[t-17 : t+1], abs | abs - first frame
  tactile_next [18, 120] wrench[t : t+18],   abs | abs - first frame (future-tactile target)
  image        [4, 3, 224, 320] ImageNet-normalized, crop/rotate/colour jitter when training
Windows past either end repeat the closest frame (their padding_value="closest"), and the
action pad mask is all False as in theirs.
"""

from __future__ import annotations

import glob
import os
import random

import cv2
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from layout import CAMERAS

HIST, HIST_STRIDE = 6, 2
TAC_HIST = 18
CHUNK = 100
IMG_HW = (224, 320)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

QPOS_KEY = "/state/qpos"
ACTION_KEY = "/action/rel"
TAC_KEY = "/observe/tactile/total_force"
TAC_NEXT_KEY = TAC_KEY + "/next"


def _window(n: int, start: int, stop: int, step: int = 1) -> np.ndarray:
    return np.clip(np.arange(start, stop, step), 0, n - 1)


def _tactile(f6: np.ndarray, idx: np.ndarray) -> np.ndarray:
    w = f6[idx]
    return np.concatenate([w, w - w[:1]], axis=-1)


class Augment:
    """ViTacFormer's ImageProcess train-time augmentation (crop 0.98, rotate +-0.3 deg,
    brightness +-20, contrast 0.8-1.2, saturation 0.8-1.2), on a BGR uint8 image."""

    def __call__(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        r = 0.98
        hs, ws = random.randint(0, int(h * (1 - r))), random.randint(0, int(w * (1 - r)))
        img = cv2.resize(img[hs:hs + int(h * r), ws:ws + int(w * r)], (w, h))
        m = cv2.getRotationMatrix2D((w // 2, h // 2), np.random.uniform(-0.3, 0.3), 1.0)
        img = cv2.warpAffine(img, m, (w, h))

        def scale(x, alpha=1.0, beta=0.0):
            return np.clip(x.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        # Same flags as theirs: contrast (mode 1 and flag) is applied before and after the HSV step;
        # hsv_mode 1/3 jitters saturation (hue is not configured in their data_tactile.py).
        contrast = np.random.randint(2) == 1 and np.random.randint(2) == 1
        alpha = np.random.uniform(0.8, 1.2)
        if np.random.randint(2):
            img = scale(img, beta=np.random.uniform(-20, 20))
        if contrast:
            img = scale(img, alpha=alpha)
        if np.random.randint(4) in (1, 3):
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            hsv[..., 1] = scale(hsv[..., 1], alpha=np.random.uniform(0.8, 1.2))
            img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        if contrast:
            img = scale(img, alpha=alpha)
        return img


def decode_image(jpeg: np.ndarray, augment: Augment | None) -> np.ndarray:
    """JPEG bytes -> [3, 224, 320] float32, ImageNet-normalized RGB."""
    return preprocess_bgr(cv2.imdecode(np.asarray(jpeg, np.uint8), cv2.IMREAD_COLOR), augment)


def preprocess_bgr(img: np.ndarray, augment: Augment | None = None) -> np.ndarray:
    """BGR uint8 [H, W, 3] -> [3, 224, 320] float32, ImageNet-normalized RGB (train and deploy)."""
    if augment is not None:
        img = augment(img)
    img = cv2.resize(img, (IMG_HW[1], IMG_HW[0]), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return ((img - MEAN) / STD).transpose(2, 0, 1)


class Bench2DexViTac(Dataset):
    def __init__(self, cache_dir: str, train: bool = True, episodes: list[str] | None = None):
        self.paths = sorted(glob.glob(os.path.join(cache_dir, "*.h5")))
        if episodes is not None:
            self.paths = [p for p in self.paths if os.path.splitext(os.path.basename(p))[0] in episodes]
        if not self.paths:
            raise FileNotFoundError(f"no cache files in {cache_dir}")
        # One OpenCV thread per DataLoader worker: its default pool (one thread per core) in every
        # worker oversubscribes a shared host and slows decoding down.
        cv2.setNumThreads(1)
        self.augment = Augment() if train else None
        self.lowdim = []
        for p in self.paths:
            with h5py.File(p, "r") as f:
                self.lowdim.append({k: f[k][:] for k in ("qpos", "action", "f6")})
        self.index = [(e, t) for e, d in enumerate(self.lowdim) for t in range(len(d["qpos"]))]
        self._files: dict[int, h5py.File] = {}
        print(f"[b2d-vitac] {len(self.paths)} episodes, {len(self.index)} samples from {cache_dir}")

    def __len__(self) -> int:
        return len(self.index)

    def lowdim_sample(self, e: int, t: int) -> dict[str, np.ndarray]:
        d = self.lowdim[e]
        n = len(d["qpos"])
        qpos = d["qpos"][_window(n, t - (HIST - 1) * HIST_STRIDE, t + 1, HIST_STRIDE)]
        action = d["action"][_window(n, t, t + CHUNK)] - d["qpos"][t]
        return {
            "lowdim": qpos,
            "action": action,
            "tactile": _tactile(d["f6"], _window(n, t - TAC_HIST + 1, t + 1)),
            "tactile_next": _tactile(d["f6"], _window(n, t, t + TAC_HIST)),
        }

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        e, t = self.index[i]
        out = {k: torch.from_numpy(v.astype(np.float32)) for k, v in self.lowdim_sample(e, t).items()}
        f = self._files.get(e)
        if f is None:  # opened lazily so each DataLoader worker has its own handles
            f = self._files[e] = h5py.File(self.paths[e], "r")
        out["image"] = torch.from_numpy(np.stack(
            [decode_image(f[f"rgb/{cam}"][t], self.augment) for cam, _ in CAMERAS]))
        out["action_mask"] = torch.zeros(CHUNK, dtype=torch.bool)
        return out

    @staticmethod
    def postprocess(batch, device, use_tactile):
        keys = ["image", "lowdim", "action", "action_mask"] + (["tactile", "tactile_next"] if use_tactile else [])
        return {k: batch[k].to(device) for k in keys}

    def norm_stats(self, sample_step: int = 10) -> dict[str, dict[str, np.ndarray]]:
        """mean/std/min/max per key over every sample_step-th sample (theirs: stat_sample_step=10)."""
        acc: dict[str, list[np.ndarray]] = {QPOS_KEY: [], ACTION_KEY: [], TAC_KEY: [], TAC_NEXT_KEY: []}
        for e, t in self.index[::sample_step]:
            s = self.lowdim_sample(e, t)
            acc[QPOS_KEY].append(s["lowdim"])
            acc[ACTION_KEY].append(s["action"])
            acc[TAC_KEY].append(s["tactile"])
            acc[TAC_NEXT_KEY].append(s["tactile_next"])
        stats = {}
        for k, v in acc.items():
            x = np.concatenate(v).astype(np.float64)
            stats[k] = {"mean": x.mean(0), "std": x.std(0), "min": x.min(0), "max": x.max(0)}
        return stats


def make_normalizer(stats, range_eps: float = 1e-4):
    """Gaussian LinearNormalizer as in ViTacFormer's HaBaseV2Dataset.get_normalizer."""
    from dataset.normalizer import LinearNormalizer, SingleFieldLinearNormalizer

    normalizer = LinearNormalizer()
    for key, s in stats.items():
        mean, std = (torch.tensor(s[k], dtype=torch.float32) for k in ("mean", "std"))
        scale = std.clone()
        scale[std < range_eps] = 1.0
        scale = 1.0 / scale
        normalizer[key] = SingleFieldLinearNormalizer.create_manual(
            scale=scale, offset=-mean * scale,
            input_stats_dict={k: torch.tensor(s[k], dtype=torch.float32) for k in ("mean", "std", "min", "max")})
    return normalizer
