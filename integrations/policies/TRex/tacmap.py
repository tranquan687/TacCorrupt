"""Bench2Dex TacMap -> T-Rex deform input.

T-Rex was trained on real Sharpa Wave fingertip sensors that provide, per fingertip,
a 240x240 deformation field (and a 6-axis wrench, see ``fingertip_f6.py``).  Bench2Dex
simulates the deformation with a TacMap ray-cast sensor: a 240x240 uint8 map of
penetration depth along the pad normal, fed to T-Rex as the deform field.

Layout follows T-Rex: ``(left, right) x (thumb, index, middle, ring, pinky)``.
Bench2Dex orders TacMap sites right hand first, so sites are re-ordered here.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
# T-Rex fingertip order -> Bench2Dex (Sharpa) TacMap site names.
TREX_SITE_ORDER = tuple(f"{side}_{finger}_elastomer" for side in ("left", "right") for finger in FINGERS)
N_FINGERS = len(TREX_SITE_ORDER)


def tacmap_mapping(observation: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """Return the ``site -> uint8 map`` dict from a remote observation, if present."""
    tactile = observation.get("tactile")
    if isinstance(tactile, Mapping):
        inner = tactile.get("tacmap")
        return inner if isinstance(inner, Mapping) else tactile
    tacmap = observation.get("tacmap")
    return tacmap if isinstance(tacmap, Mapping) else None


def ordered_tacmaps(mapping: Mapping[str, Any]) -> np.ndarray:
    """Stack TacMap sites in T-Rex fingertip order -> ``[10, H, W]`` uint8."""
    missing = [name for name in TREX_SITE_ORDER if name not in mapping]
    if missing:
        raise KeyError(f"TacMap observation is missing sites {missing}; got {sorted(mapping)}")
    return np.stack([np.asarray(mapping[name], dtype=np.uint8) for name in TREX_SITE_ORDER], axis=0)


def deform_from_tacmaps(maps: np.ndarray) -> np.ndarray:
    """``[10, H, W]`` uint8 -> ``[10, H, W]`` float32 in [0, 1] (T-Rex deform input)."""
    return np.asarray(maps, dtype=np.float32) / 255.0
