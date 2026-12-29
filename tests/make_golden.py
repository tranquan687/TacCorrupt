"""Regenerate tests/golden.npz. Only needed after an intended change to the fault or gate code."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from _cases import FAULT_CASES, GATE_CASES, run_fault, run_gate  # noqa: E402

ASSETS = os.path.join(os.path.dirname(HERE), "assets")
STATS = os.path.join(ASSETS, "f6_stats_t26.json")
WEIGHTS = os.path.join(ASSETS, "contact_net_t26.npz")

if __name__ == "__main__":
    out = {}
    for f, s in FAULT_CASES:
        out[f"fault/{f}/{s}/f6"], out[f"fault/{f}/{s}/maps"] = run_fault(f, s, STATS)
    for m, f, s in GATE_CASES:
        out[f"gate/{m}/{f}/{s}/f6"], out[f"gate/{m}/{f}/{s}/flag"] = run_gate(m, WEIGHTS, f, s, STATS)
    out["gate/tvcg/stuck_value/5/noise/f6"], _ = run_gate("tvcg", WEIGHTS, "stuck_value", 5, STATS, (1.0, 1.0))
    np.savez_compressed(os.path.join(HERE, "golden.npz"), **out)
    print(f"wrote {len(out)} arrays")
