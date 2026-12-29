"""Fault-augmented (FA) training baseline: corrupt the tactile *inputs* of training samples with TacCorrupt faults.

Each training sample is left clean with probability ``p_clean``; otherwise one fault is drawn uniformly from
``faults`` (only :data:`~taccorrupt.faults.TRAIN_FAULTS` are allowed, the held-out faults stay unseen) with a severity
uniform in ``sev``. One :class:`~taccorrupt.faults.TacCorrupt` instance per sample corrupts the input frames in time
order, with its step counter set to each frame's index so that bias drift ramps as in an evaluation episode.
Prediction targets (for example a future-force target) must stay clean.

The policy-specific hook for DeCAL / LeRobot is in ``integrations/policies/decal/tac_aug.py``.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from .faults import TRAIN_FAULTS, TacCorrupt, load_f6_stats

SEED_BASE = 10 ** 9   # per-sample fault seeds, disjoint from the evaluation seeds (500000 + episode)


def parse_spec(spec: str) -> dict:
    """``"p_clean=0.5,faults=taxel_dropout/site_loss,sev=1-5"`` -> config dict (missing keys use the defaults)."""
    kv = dict(p.split("=", 1) for p in spec.split(",") if p.strip())
    faults = tuple(kv.pop("faults", "/".join(TRAIN_FAULTS)).split("/"))
    bad = [f for f in faults if f not in TRAIN_FAULTS]
    if bad:
        raise ValueError(f"{bad} not in TRAIN_FAULTS {TRAIN_FAULTS} (held-out faults must stay unseen)")
    lo, hi = (int(x) for x in kv.pop("sev", "1-5").split("-"))
    if not 1 <= lo <= hi <= 5:
        raise ValueError(f"bad severity range {lo}-{hi}")
    cfg = {"p_clean": float(kv.pop("p_clean", "0.5")), "faults": list(faults), "sev": [lo, hi]}
    if kv:
        raise ValueError(f"unknown keys {sorted(kv)}")
    return cfg


class FaultAugmenter:
    """Draws a per-sample fault and applies it to a sample's input frames."""

    def __init__(self, cfg: dict, f6_stats: str | Mapping) -> None:
        self.cfg = cfg
        self.stats = load_f6_stats(f6_stats)
        self.counts: dict[str, int] = {"clean": 0}

    def draw(self, rng: np.random.Generator) -> TacCorrupt | None:
        """Return a fresh corruptor for one sample, or None if the sample stays clean."""
        if rng.random() < self.cfg["p_clean"]:
            self.counts["clean"] += 1
            return None
        fault = self.cfg["faults"][rng.integers(len(self.cfg["faults"]))]
        sev = int(rng.integers(self.cfg["sev"][0], self.cfg["sev"][1] + 1))
        key = f"{fault}:{sev}"
        self.counts[key] = self.counts.get(key, 0) + 1
        return TacCorrupt(fault, sev, seed=SEED_BASE + int(rng.integers(2 ** 31)), f6_stats=self.stats)

    @staticmethod
    def corrupt_frames(c: TacCorrupt, frames: Sequence[tuple[int, np.ndarray | None, np.ndarray | None]]):
        """Corrupt ``[(t, maps [10,H,W] uint8 | None, f6 [10,6] | None), ...]`` given in time order."""
        out = []
        for t, maps, f6 in frames:
            c.t = max(int(t), 0)
            out.append(c.apply(maps, f6))
        return out
