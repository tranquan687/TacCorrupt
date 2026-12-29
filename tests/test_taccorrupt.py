"""Unit tests. Run from the repository root: ``python -m pytest tests``.

``golden.npz`` was produced by the original research code that generated the paper's results; the package must
reproduce it exactly.
"""
import os
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from _cases import FAULT_CASES, GATE_CASES, STEPS, run_fault, run_gate, tactile_sequence  # noqa: E402
from taccorrupt import FAULTS, TVCG, TacCorrupt  # noqa: E402
from taccorrupt.augment import FaultAugmenter, parse_spec  # noqa: E402
from taccorrupt.sites import SITES, read_tactile  # noqa: E402

STATS = os.path.join(ROOT, "assets", "f6_stats_t26.json")
WEIGHTS = os.path.join(ROOT, "assets", "contact_net_t26.npz")
GOLDEN = np.load(os.path.join(HERE, "golden.npz"))


@pytest.mark.parametrize("fault,sev", FAULT_CASES)
def test_fault_golden(fault, sev):
    f6, maps = run_fault(fault, sev, STATS)
    np.testing.assert_array_equal(f6, GOLDEN[f"fault/{fault}/{sev}/f6"])
    np.testing.assert_array_equal(maps, GOLDEN[f"fault/{fault}/{sev}/maps"])


@pytest.mark.parametrize("mode,fault,sev", GATE_CASES)
def test_gate_golden(mode, fault, sev):
    f6, flag = run_gate(mode, WEIGHTS, fault, sev, STATS)
    np.testing.assert_array_equal(f6, GOLDEN[f"gate/{mode}/{fault}/{sev}/f6"])
    np.testing.assert_array_equal(flag, GOLDEN[f"gate/{mode}/{fault}/{sev}/flag"])


def test_gate_torque_noise_golden():
    f6, _ = run_gate("tvcg", WEIGHTS, "stuck_value", 5, STATS, tq_noise=(1.0, 1.0))
    np.testing.assert_array_equal(f6, GOLDEN["gate/tvcg/stuck_value/5/noise/f6"])


def test_clean_is_identity():
    f6, maps = tactile_sequence()
    for fault, sev in [("clean", 0), ("stuck_value", 0)]:
        c = TacCorrupt(fault, sev, seed=1, f6_stats=STATS)
        obs = {"tactile_f6": f6[0].reshape(-1), "tactile": {"tacmap": {s: maps[0, i] for i, s in enumerate(SITES)}}}
        assert c(obs) is obs


def test_site_loss_and_stuck_value_hit_k_pads():
    f6, maps = tactile_sequence()
    for sev, k in zip(range(1, 6), (1, 2, 3, 5, 10)):
        c = TacCorrupt("site_loss", sev, seed=3, f6_stats=STATS)
        m, f = c.apply(maps[0], f6[0])
        assert sorted(np.where(~f.any(1))[0]) == sorted(c.sites) and len(c.sites) == k
        assert not m[c.sites].any()
        s = TacCorrupt("stuck_value", sev, seed=3, f6_stats=STATS)
        _, f2 = s.apply(maps[0], f6[0])
        _, f3 = s.apply(maps[1], f6[1])
        np.testing.assert_array_equal(f2[s.sites], f3[s.sites])       # stuck pads ignore the input


def test_same_seed_same_draws():
    a = TacCorrupt("bias_drift", 3, seed=500007, f6_stats=STATS)
    b = TacCorrupt("bias_drift", 3, seed=500007, f6_stats=STATS)
    np.testing.assert_array_equal(a._sign, b._sign)
    c = TacCorrupt("bias_drift", 3, seed=500008, f6_stats=STATS)
    assert not np.array_equal(a._sign, c._sign)


def test_latency_delays_by_d_steps():
    f6, maps = tactile_sequence()
    c = TacCorrupt("latency", 2, f6_stats=STATS)
    d = c.p["d"]
    outs = [c.apply(maps[t], f6[t])[1] for t in range(d + 3)]
    np.testing.assert_array_equal(outs[d + 2], f6[2])


def test_bad_arguments():
    with pytest.raises(ValueError):
        TacCorrupt("melting", 1)
    with pytest.raises(ValueError):
        TacCorrupt("site_loss", 6)
    with pytest.raises(ValueError):
        TacCorrupt("bias_drift", 1).apply(None, np.zeros((10, 6)))   # needs f6 stats
    with pytest.raises(ValueError):
        TVCG(WEIGHTS, mode="always")


def test_torque_mode_ignores_tactile():
    f6, _ = tactile_sequence()
    g1, g2 = TVCG(WEIGHTS, mode="torque"), TVCG(WEIGHTS, mode="torque")
    q = np.zeros(54, np.float32)
    for t in range(5):
        o1, _, _ = g1.step(f6[t], None, q, q)
        o2, _, _ = g2.step(np.zeros_like(f6[t]), None, q, q)
        np.testing.assert_array_equal(o1, o2)


def test_gate_reset_restores_state():
    f6, _ = run_fault("stuck_value", 5, STATS)
    g = TVCG(WEIGHTS)
    q = np.zeros(54, np.float32)
    first = [g.step(f6[t], None, q, q)[0] for t in range(STEPS)]
    g.reset()
    second = [g.step(f6[t], None, q, q)[0] for t in range(STEPS)]
    np.testing.assert_array_equal(np.stack(first), np.stack(second))


def test_augmenter():
    cfg = parse_spec("p_clean=0.5,faults=taxel_dropout/site_loss/bias_drift/crosstalk,sev=1-5")
    aug = FaultAugmenter(cfg, STATS)
    rng = np.random.default_rng(0)
    draws = [aug.draw(rng) for _ in range(400)]
    n_clean = sum(d is None for d in draws)
    assert 150 < n_clean < 250
    assert {d.fault for d in draws if d is not None} <= set(cfg["faults"])


def test_read_tactile_roundtrip():
    f6, maps = tactile_sequence()
    obs = {"tactile_f6": f6[0].reshape(-1), "tactile": {"tacmap": {s: maps[0, i] for i, s in enumerate(SITES)}}}
    m, f = read_tactile(obs)
    np.testing.assert_array_equal(m, maps[0])
    np.testing.assert_array_equal(f, f6[0])


def test_tables_match_paper():
    out = subprocess.run([sys.executable, os.path.join(ROOT, "analysis", "make_tables.py")],
                         capture_output=True, text=True, check=True).stdout
    with open(os.path.join(ROOT, "results", "tables.txt")) as f:
        assert out == f.read()
    for line in ("mean, 7 faults      10.6    17.6    17.6    12.7    22.4    22.7",
                 "brush    DeCAL        16   2",
                 "stuck_value                0 -> 27           0 -> 34           0 -> 13"):
        assert line in out


def test_all_faults_listed():
    assert len(FAULTS) == 8 and len(set(FAULTS)) == 8
