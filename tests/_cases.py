"""Deterministic inputs shared by the golden-file generator and the tests."""
import numpy as np

from taccorrupt import FAULTS, TVCG, TacCorrupt
from taccorrupt.sites import N_PADS

STEPS = 30


def tactile_sequence(seed: int = 0):
    rng = np.random.default_rng(seed)
    f6 = rng.normal(0.0, 3.0, (STEPS, N_PADS, 6)).astype(np.float32)
    maps = rng.integers(0, 200, (STEPS, N_PADS, 8, 8)).astype(np.uint8)
    return f6, maps


def joint_sequence(seed: int = 1):
    rng = np.random.default_rng(seed)
    return (rng.normal(0.0, 0.5, (STEPS, 54)).astype(np.float32),
            rng.normal(0.0, 0.3, (STEPS, 54)).astype(np.float32))


def run_fault(fault: str, severity: int, f6_stats, seed: int = 500001):
    c = TacCorrupt(fault, severity, seed=seed, f6_stats=f6_stats)
    f6, maps = tactile_sequence()
    out_f6, out_maps = [], []
    for t in range(STEPS):
        m, f = c.apply(maps[t], f6[t])
        c.t += 1
        out_f6.append(f)
        out_maps.append(m)
    return np.stack(out_f6).astype(np.float32), np.stack(out_maps)


def run_gate(mode: str, weights: str, fault: str, severity: int, f6_stats, tq_noise=(0.0, 0.0)):
    gate = TVCG(weights, mode=mode, tq_noise=tq_noise)
    f6, _ = run_fault(fault, severity, f6_stats)
    qe, qp = joint_sequence()
    outs, flags = [], []
    for t in range(STEPS):
        o, _, info = gate.step(f6[t], None, qe[t], qp[t])
        outs.append(o)
        flags.append(info["flag"])
    return np.stack(outs), np.stack(flags)


FAULT_CASES = [(f, s) for f in FAULTS for s in (1, 3, 5)]
GATE_CASES = [(m, f, 5) for m in ("tvcg", "torque", "filter", "filter_zero")
              for f in ("clean", "stuck_value", "bias_drift", "site_loss")]
