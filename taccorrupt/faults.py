"""TacCorrupt fault models: stateful tactile sensor faults applied to a policy's tactile input.

Create one :class:`TacCorrupt` per episode and call it once per policy step, in time order, on the observation the
policy is about to read. It corrupts both tactile channels (fingertip wrench ``tactile_f6`` and TacMap) with the same
fault and severity. Joint torques and all other observation entries are left untouched.

Faults (severity ``s = 1..5``, parameters in :data:`SEVERITY`)::

    effect           fault          what the policy receives
    false contact    stuck_value    k pads report a constant contact (F6: q01 + 0.75 range; TacMap: central disc)
                     bias_drift     offset growing from c/2 to c over EPISODE_STEPS (fixed random sign per channel)
    missing contact  site_loss      k fixed pads read zero
                     taxel_dropout  F6: each pad reads zero at random steps with probability p;
                                    TacMap: a fixed random fraction p of taxels reads zero
                     saturation     clipped and coarsely quantised reading
    timing or shape  latency        the reading from d steps ago
                     hysteresis     x~_t = a x~_{t-1} + (1 - a) x_t
                     crosstalk      F6: mixed with same-hand neighbouring pads; TacMap: Gaussian blur

Scales come from the demonstrations: F6 statistics are the per-channel 1st/99th percentiles over contact frames
(``assets/f6_stats_t26.json``, made by ``scripts/f6_stats.py``); TacMap constants are from the canned-food task.

Example::

    c = TacCorrupt("stuck_value", 3, seed=500000 + episode, f6_stats="assets/f6_stats_t26.json")
    obs = c(obs)  # every policy step
"""

from __future__ import annotations

import copy
import json
from typing import Any, Mapping

import numpy as np

from .sites import N_PADS, read_tactile, write_tactile

EPISODE_STEPS = 400          # drift ramp length (policy steps at 20 Hz)
CONTACT_DEPTH = 138          # median nonzero TacMap value in the demonstrations
STUCK_RADIUS = 0.25          # stuck disc radius / map side (~20% of the map, the median contact area)
TRAIN_FAULTS = ("taxel_dropout", "site_loss", "bias_drift", "crosstalk")    # seen by fault-augmented training
HELDOUT_FAULTS = ("stuck_value", "hysteresis", "saturation", "latency")     # never seen in training
FAULTS = TRAIN_FAULTS + HELDOUT_FAULTS
SEVERITY = {
    "taxel_dropout": [{"p": p} for p in (0.1, 0.25, 0.5, 0.75, 0.9)],
    "site_loss": [{"k": k} for k in (1, 2, 3, 5, 10)],
    "bias_drift": [{"c": c, "f6": f} for c, f in ((8, 0.1), (16, 0.2), (32, 0.4), (64, 0.8), (128, 1.6))],
    "crosstalk": [{"sigma": s, "lam": lam} for s, lam in ((1, 0.1), (2, 0.2), (4, 0.3), (8, 0.4), (16, 0.5))],
    "stuck_value": [{"k": k} for k in (1, 2, 3, 5, 10)],
    "hysteresis": [{"a": a} for a in (0.5, 0.7, 0.85, 0.9, 0.95)],
    "saturation": [{"clip": c, "levels": n, "f": f} for c, n, f in
                   ((213, 64, 0.8), (170, 32, 0.6), (138, 16, 0.4), (100, 8, 0.25), (64, 4, 0.1))],
    "latency": [{"d": d} for d in (1, 2, 5, 10, 20)],
}


def load_f6_stats(f6_stats: str | Mapping) -> Mapping:
    """Accept a path to a stats JSON or an already loaded ``{"q01": [60], "q99": [60]}`` mapping."""
    if isinstance(f6_stats, str):
        with open(f6_stats) as f:
            return json.load(f)["bench2dex"]["tactile_f6"]
    return f6_stats


def _blur(x: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur of ``[N, H, W]`` float maps with zero padding."""
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(x, ((0, 0), (r, r), (0, 0)))
    x = sum(k[i] * pad[:, i: i + x.shape[1]] for i in range(2 * r + 1))
    pad = np.pad(x, ((0, 0), (0, 0), (r, r)))
    return sum(k[i] * pad[:, :, i: i + x.shape[2]] for i in range(2 * r + 1))


class TacCorrupt:
    """Stateful per-episode tactile fault. ``fault="clean"`` or ``severity=0`` passes observations through.

    All random draws (faulty pads, drift signs, taxel mask) are made from ``seed`` and fixed for the episode, so
    every method evaluated with the same seed sees the same fault.
    """

    def __init__(self, fault: str, severity: int, seed: int = 0, f6_stats: str | Mapping | None = None) -> None:
        if fault != "clean" and fault not in FAULTS:
            raise ValueError(f"fault must be 'clean' or one of {FAULTS}, got {fault!r}")
        if not 0 <= int(severity) <= 5:
            raise ValueError(f"severity must be 0..5, got {severity}")
        self.fault, self.severity = fault, int(severity)
        self.on = fault != "clean" and self.severity > 0
        self.p = SEVERITY[fault][self.severity - 1] if self.on else {}
        self.rng = np.random.default_rng(seed)
        if f6_stats is not None:
            st = load_f6_stats(f6_stats)
            q01 = np.asarray(st["q01"], np.float64).reshape(N_PADS, 6)
            q99 = np.asarray(st["q99"], np.float64).reshape(N_PADS, 6)
            self.f6_mid, self.f6_scale = (q99 + q01) / 2, np.maximum((q99 - q01) / 2, 1e-6)
            self.f6_range = np.maximum(np.maximum(np.abs(q01), np.abs(q99)), 1e-6)
        else:
            self.f6_mid = self.f6_scale = self.f6_range = None
        self.t = 0                    # policy step; drives the bias_drift ramp
        self._ema_map = self._ema_f6 = None
        self._hist: list[tuple[Any, Any]] = []
        # Per-episode draws, in this order (kept fixed so that seeds reproduce the paper's fault draws).
        self.sites = self.rng.permutation(N_PADS)[: self.p.get("k", 0)]
        self._taxel_mask = None
        self._sign = self.rng.choice([-1.0, 1.0], size=(N_PADS, 6))

    def __call__(self, obs: Mapping[str, Any]) -> Mapping[str, Any]:
        """Corrupt one observation (advances the fault state by one step)."""
        if not self.on:
            return obs
        maps, f6 = read_tactile(obs)
        maps, f6 = self.apply(maps, f6)
        self.t += 1
        return write_tactile(obs, maps, f6)

    def apply(self, maps: np.ndarray | None, f6: np.ndarray | None):
        """Corrupt raw arrays: ``maps [10, H, W] uint8`` and/or ``f6 [10, 6]``. Does not advance :attr:`t`."""
        p, fault = self.p, self.fault
        m = maps.astype(np.float32) if maps is not None else None
        if fault == "latency":
            self._hist.append((maps, f6))
            self._hist = self._hist[-(p["d"] + 1):]
            return copy.deepcopy(self._hist[0])
        if fault == "taxel_dropout":
            if m is not None:
                if self._taxel_mask is None:
                    self._taxel_mask = self.rng.random(m.shape) >= p["p"]
                m = m * self._taxel_mask
            if f6 is not None:
                f6 = f6 * (self.rng.random((N_PADS, 1)) >= p["p"])
        elif fault == "site_loss":
            if m is not None:
                m[self.sites] = 0
            if f6 is not None:
                f6 = f6.copy()
                f6[self.sites] = 0
        elif fault == "bias_drift":
            ramp = 0.5 + 0.5 * min(self.t / EPISODE_STEPS, 1.0)
            if m is not None:
                m = m + p["c"] * ramp
            if f6 is not None:
                f6 = f6 + self._scale() * p["f6"] * ramp * self._sign
        elif fault == "crosstalk":
            if m is not None:
                m = _blur(m, p["sigma"])
            if f6 is not None:
                mixed = f6.copy()
                for hand in (range(0, 5), range(5, 10)):
                    idx = list(hand)
                    for j, i in enumerate(idx):
                        nb = [idx[j + d] for d in (-1, 1) if 0 <= j + d < 5]
                        mixed[i] = (1 - p["lam"]) * f6[i] + p["lam"] * f6[nb].mean(0)
                f6 = mixed
        elif fault == "stuck_value":
            if m is not None:
                h, w = m.shape[1:]
                yy, xx = np.mgrid[:h, :w]
                disc = ((yy - h / 2) ** 2 + (xx - w / 2) ** 2) <= (STUCK_RADIUS * min(h, w)) ** 2
                m[self.sites] = np.maximum(m[self.sites], CONTACT_DEPTH * disc)
            if f6 is not None:
                f6 = f6.copy()
                f6[self.sites] = (self.f6_mid + 0.5 * self._scale())[self.sites]
        elif fault == "hysteresis":
            a = p["a"]
            if m is not None:
                self._ema_map = m if self._ema_map is None else a * self._ema_map + (1 - a) * m
                m = self._ema_map
            if f6 is not None:
                self._ema_f6 = f6 if self._ema_f6 is None else a * self._ema_f6 + (1 - a) * f6
                f6 = self._ema_f6
        elif fault == "saturation":
            if m is not None:
                step = p["clip"] / (p["levels"] - 1)
                m = np.round(np.clip(m, 0, p["clip"]) / step) * step
            if f6 is not None:
                self._scale()
                half = p["f"] * self.f6_range
                step = half / p["levels"]
                f6 = np.round(np.clip(f6, -half, half) / step) * step
        if m is not None:
            m = np.clip(np.round(m), 0, 255).astype(np.uint8)
        return m, f6

    def _scale(self) -> np.ndarray:
        if self.f6_scale is None:
            raise ValueError(f"{self.fault} on tactile_f6 needs f6_stats (see scripts/f6_stats.py)")
        return self.f6_scale
