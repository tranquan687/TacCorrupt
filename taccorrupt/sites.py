"""Fingertip pad layout and helpers to read/write tactile channels of a Bench2Dex observation.

Pads are ordered (left, right) x (thumb, index, middle, ring, pinky). Two tactile channels are supported:

* ``tactile_f6``: fingertip contact wrench, ``[10, 6]`` (or flat ``[60]``), in raw simulator units (N, N m).
* TacMap: ``site -> uint8 [H, W]`` penetration-depth maps, found under ``obs["tactile"]["tacmap"]``,
  ``obs["tactile"]`` or ``obs["tacmap"]``.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
SITES = tuple(f"{side}_{finger}_elastomer" for side in ("left", "right") for finger in FINGERS)
N_PADS = len(SITES)


def tacmap_mapping(obs: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """Return the ``site -> uint8 map`` dict of an observation, or None if it has no TacMap."""
    tactile = obs.get("tactile")
    if isinstance(tactile, Mapping):
        inner = tactile.get("tacmap")
        return inner if isinstance(inner, Mapping) else tactile
    tacmap = obs.get("tacmap")
    return tacmap if isinstance(tacmap, Mapping) else None


def read_tactile(obs: Mapping[str, Any]) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return ``(maps [10, H, W] uint8 or None, f6 [10, 6] float64 or None)``."""
    mapping = tacmap_mapping(obs)
    maps = np.stack([np.asarray(mapping[s], np.uint8) for s in SITES]) if mapping is not None else None
    raw = obs.get("tactile_f6")
    f6 = np.asarray(raw, np.float64).reshape(N_PADS, 6) if raw is not None else None
    return maps, f6


def write_tactile(obs: Mapping[str, Any], maps: np.ndarray | None, f6: np.ndarray | None) -> dict[str, Any]:
    """Return a shallow copy of ``obs`` with the tactile channels replaced, keeping the original layout and dtype."""
    out = dict(obs)
    if maps is not None:
        mapping = tacmap_mapping(obs)
        new = dict(mapping)
        new.update({s: maps[i] for i, s in enumerate(SITES)})
        tactile = obs.get("tactile")
        if isinstance(tactile, Mapping) and isinstance(tactile.get("tacmap"), Mapping):
            out["tactile"] = dict(tactile, tacmap=new)
        elif isinstance(tactile, Mapping):
            out["tactile"] = new
        else:
            out["tacmap"] = new
    if f6 is not None:
        raw = np.asarray(obs["tactile_f6"])
        out["tactile_f6"] = np.asarray(f6).astype(raw.dtype).reshape(raw.shape)
    return out
