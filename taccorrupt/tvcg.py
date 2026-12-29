"""Torque-Verified Contact Gate (TVCG) and the Torque / Filter baselines.

Each policy step, for every fingertip pad ``i``:

1. A contact net reads the joint torques and angles of that finger (now, and their changes over 1 and 3 steps) and
   predicts a contact probability ``p_i`` and a wrench estimate ``F_hat_i`` (:class:`ContactNet`).
2. The pad's own reading says "contact" when ``|F_i[:3]| > CONTACT_N``.
3. The pad *disagrees* with the net when it reports a contact the torques do not explain (phantom: contact and
   ``p_i < P_PHANTOM``), misses one they do explain (missing: no contact and ``p_i > P_MISSING``), or, when both
   say contact, ``| |F_i| - |F_hat_i| | > max(GATE_TA, GATE_TR |F_hat_i|)``.
4. ``mode="tvcg"``: the real reading is passed only after ``GATE_K`` consecutive agreeing steps (one disagreement
   resets the count, and the count starts at zero after reset, so a fault present from the first step never reaches
   the policy). A pad with ``RUN_LEN`` consecutive phantom or missing steps is latched and never trusted again in
   the episode. Untrusted pads receive ``F_hat_i`` if ``p_i > 0.5`` and zero otherwise.

Other modes (baselines in the paper):

* ``"torque"``: ignore the tactile sensor; every pad receives the torque estimate (``F_hat_i`` or zero).
* ``"filter"``: detect-then-replace; only latched pads are replaced, all others pass through.
* ``"filter_zero"``: as ``"filter"``, but latched pads read zero (design-history baseline).

The gate sees only the (possibly faulty) tactile reading and proprioception, never a clean signal. It is pure
numpy: two small MLPs per step on the CPU.
"""

from __future__ import annotations

import numpy as np

from .sites import N_PADS

CONTACT_N = 1.34                  # |F| (N) above which the tactile reading says "contact"
P_PHANTOM, P_MISSING = 0.1, 0.95  # contact-net probabilities that make a tactile reading implausible
RUN_LEN = 10                      # consecutive phantom/missing steps that latch a pad
SKIP = 5                          # steps after reset without latching (torque transient)
GATE_K = 3                        # consecutive agreeing steps before the real reading is trusted
GATE_TA, GATE_TR = 2.0, 0.5       # force agreement tolerance: max(2 N, 50% of |F_hat|)
MAP_AREA, MAP_LEVEL = 50, 30      # TacMap-only contact test: > MAP_AREA px above MAP_LEVEL
CONTACT_DEPTH = 138               # TacMap substitute: contact disc depth (as the stuck_value fault)
DISC_RADIUS = 0.25
NONE, PHANTOM, MISSING, ORACLE, GATED = 0, 1, 2, 4, 5   # per-pad flag codes reported in ``info["flag"]``
MODES = ("tvcg", "torque", "filter", "filter_zero")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def _mlp(w: dict, tag: str, x: np.ndarray) -> np.ndarray:
    """Normalise, then Linear-SiLU-Linear-SiLU-Linear (weights exported from torch)."""
    h = (x - w[f"{tag}_mu"]) / w[f"{tag}_sd"]
    for k in (0, 2):
        h = h @ w[f"{tag}_{k}_weight"].T + w[f"{tag}_{k}_bias"]
        h = h * _sigmoid(h)
    return h @ w[f"{tag}_4_weight"].T + w[f"{tag}_4_bias"]


class ContactNet:
    """Per-pad contact probability and wrench estimate from finger joint torques and angles.

    Weights are an ``.npz`` written by ``scripts/train_contact_net.py``. Optional torque corruption (``tq_noise =
    (sigma, bias)``, in units of the mean per-joint torque std of the training data) reproduces the robustness test of
    the paper: Gaussian noise every step plus a per-episode constant offset, seen by the contact net only.
    """

    def __init__(self, weights: str, tq_noise: tuple[float, float] = (0.0, 0.0), seed: int = 12345) -> None:
        z = np.load(weights)
        self.w = {k: z[k].astype(np.float32) for k in z.files if k[:2] in ("c_", "f_")}
        lens = z["jidx_len"]
        flat = z["jidx_flat"].tolist()
        self.jidx = [flat[sum(lens[:i]):sum(lens[:i + 1])] for i in range(len(lens))]  # joints of each finger
        self.n_joint = int(z["NJ"])
        self.m54 = z["map54to58"]        # observation joint order (54 used) -> 58-joint simulator order
        self.f6_ysd = z["f6_ysd"]
        self.f6_tpl = z["f6_tpl"].astype(np.float32)
        self.tq_sig, self.tq_bias = (float(v) for v in tq_noise)
        self.tq_scale = float(np.mean(self.w["c_sd"][: self.n_joint]))
        self.rng = np.random.default_rng(seed)
        self.hist: list[tuple[np.ndarray, np.ndarray]] = []
        self.tq_b = None  # drawn at reset(); call reset() at every episode start

    def reset(self) -> None:
        self.hist: list[tuple[np.ndarray, np.ndarray]] = []
        self.tq_b = (self.rng.normal(0.0, self.tq_bias * self.tq_scale, 58).astype(np.float32)
                     if self.tq_bias else None)

    def _to58(self, x: np.ndarray) -> np.ndarray:
        y = np.zeros(58, np.float32)
        y[self.m54] = np.asarray(x, np.float32).reshape(-1)[: len(self.m54)]
        return y

    def features(self, tq: np.ndarray, q: np.ndarray) -> np.ndarray:
        """``tq, q``: ``[4, 58]`` windows (last row = now) -> ``[10, D]`` features."""
        out = []
        for i, j in enumerate(self.jidx):
            x = [tq[-1, j], q[-1, j]]
            for h in (1, 3):
                x += [tq[-1, j] - tq[-1 - h, j], q[-1, j] - q[-1 - h, j]]
            x = np.concatenate(x)
            x = np.pad(x, (0, 6 * self.n_joint - len(x)))
            out.append(np.concatenate([x, np.eye(N_PADS, dtype=np.float32)[i]]))
        return np.stack(out).astype(np.float32)

    def __call__(self, qeffort: np.ndarray, qpos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """One step: joint efforts and positions -> ``(p [10], F_hat [10, 6])``."""
        tq = self._to58(qeffort)
        if self.tq_sig:
            tq = tq + self.rng.normal(0.0, self.tq_sig * self.tq_scale, 58).astype(np.float32)
        if self.tq_b is not None:
            tq = tq + self.tq_b
        self.hist.append((tq, self._to58(qpos)))
        self.hist = self.hist[-4:]
        win = [self.hist[0]] * (4 - len(self.hist)) + self.hist   # pad the start with the first frame
        x = self.features(np.stack([a for a, _ in win]), np.stack([b for _, b in win]))
        p = _sigmoid(_mlp(self.w, "c", x)[:, 0])
        f6 = _mlp(self.w, "f", x) * self.f6_ysd
        return p, f6.astype(np.float32)


class TVCG:
    """Stateful per-episode gate; call :meth:`reset` at every episode start and :meth:`step` once per policy step."""

    def __init__(self, weights: str, mode: str = "tvcg", tq_noise: tuple[float, float] = (0.0, 0.0),
                 seed: int = 12345) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self.net = ContactNet(weights, tq_noise, seed)
        self.reset()

    def reset(self) -> None:
        self.net.reset()
        self.t = 0
        self.run = np.zeros((2, N_PADS), int)       # consecutive phantom / missing steps
        self.flag = np.zeros(N_PADS, int)
        self.flag_step = np.full(N_PADS, -1)
        self.agree = np.zeros(N_PADS, int)          # consecutive agreeing steps (tvcg)
        self.oracle = None

    def set_oracle(self, mask) -> None:
        """Baseline, call after :meth:`reset`: treat exactly the truly faulty pads as latched from step 0."""
        self.oracle = np.asarray(mask, bool)
        self.flag = np.where(self.oracle, ORACLE, NONE)
        self.flag_step = np.where(self.oracle, 0, -1)

    def step(self, f6: np.ndarray | None, maps: np.ndarray | None, qeffort: np.ndarray, qpos: np.ndarray):
        """Gate one step of (possibly faulty) tactile input.

        ``f6``: ``[10, 6]`` or None; ``maps``: ``[10, H, W]`` uint8 or None; ``qeffort``, ``qpos``: joint vectors.
        Returns ``(f6_out, maps_out, info)`` with ``info = {"p", "flag", "f6_hat"}``.
        """
        p, f6_hat = self.net(qeffort, qpos)
        if f6 is not None:
            tac = np.linalg.norm(np.asarray(f6, np.float32)[:, :3], axis=1) > CONTACT_N
        elif maps is not None:
            tac = (maps > MAP_LEVEL).reshape(N_PADS, -1).sum(1) > MAP_AREA
        else:
            tac = np.zeros(N_PADS, bool)
        if self.t >= SKIP and self.oracle is None:          # latch on long phantom / missing runs
            self.run[0] = np.where(tac & (p < P_PHANTOM), self.run[0] + 1, 0)
            self.run[1] = np.where(~tac & (p > P_MISSING), self.run[1] + 1, 0)
            for kind, r in ((PHANTOM, self.run[0]), (MISSING, self.run[1])):
                new = (self.flag == NONE) & (r >= RUN_LEN)
                self.flag[new], self.flag_step[new] = kind, self.t
        self.t += 1

        if self.mode == "torque":
            untrusted = np.ones(N_PADS, bool)
            self.flag = flag = np.full(N_PADS, GATED)
        elif self.mode == "tvcg":
            ok = ~((tac & (p < P_PHANTOM)) | (~tac & (p > P_MISSING)))
            if f6 is not None:
                mag = np.linalg.norm(np.asarray(f6, np.float32)[:, :3], axis=1)
                mag_hat = np.linalg.norm(f6_hat[:, :3], axis=1)
                both = tac & (p > 0.5)
                ok &= ~both | (np.abs(mag - mag_hat) <= np.maximum(GATE_TA, GATE_TR * mag_hat))
            self.agree = np.where(ok, self.agree + 1, 0)
            latched = np.isin(self.flag, (PHANTOM, MISSING))
            untrusted = (self.agree < GATE_K) | latched
            flag = np.where(latched, self.flag, np.where(untrusted, GATED, NONE))
        else:                                               # filter, filter_zero
            untrusted = self.flag != NONE
            flag = self.flag.copy()

        on = p > 0.5 if self.mode != "filter_zero" else np.zeros(N_PADS, bool)
        out_f6 = out_maps = None
        if f6 is not None:
            out_f6 = np.array(f6, np.float32, copy=True)
            out_f6[untrusted] = np.where(on[untrusted, None], f6_hat[untrusted], 0.0)
        if maps is not None:
            out_maps = np.array(maps, copy=True)
            if untrusted.any():                             # TacMap substitute: contact disc scaled by |F_hat|
                h, w = maps.shape[1:]
                yy, xx = np.mgrid[:h, :w]
                disc = ((yy - h / 2) ** 2 + (xx - w / 2) ** 2) <= (DISC_RADIUS * min(h, w)) ** 2
                ref = np.linalg.norm(self.net.f6_tpl[:, :3], axis=1) + 1e-6
                scale = np.clip(np.linalg.norm(f6_hat[:, :3], axis=1) / ref, 0, 1.5)
                for i in np.where(untrusted)[0]:
                    out_maps[i] = np.clip(CONTACT_DEPTH * scale[i] * disc, 0, 255).astype(np.uint8) if on[i] else 0
        return out_f6, out_maps, {"p": p.astype(np.float32), "flag": np.array(flag), "f6_hat": f6_hat}
