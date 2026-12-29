"""Closed-loop wrapper: inject a TacCorrupt fault (and optionally TVCG) between the simulator and a frozen policy.

:class:`FaultySession` wraps any policy session object with the Bench2Dex remote-policy interface
(``reset``, ``get_action_chunk``, ``update_after_action``, ``close``). Every observation the client sends passes
through the fault, then through the gate, before the policy sees it. The fault is re-created at every reset with seed
``seed0 + episode``, so a given episode gets the same fault draw for every policy and method.

:func:`maybe_wrap` builds the wrapper from environment variables, so an unmodified evaluation client can be used::

    TAC_FAULT=<fault>:<severity>   e.g. stuck_value:5 (unset or clean:0 = no fault)
    TAC_FAULT_EP0=<int>            index of the first episode served (the client's --start-episode), default 1
    TAC_FAULT_SEED0=<int>          fault seed offset, default 500000 (the paper's setting)
    TAC_FAULT_F6_STATS=<json>      F6 statistics, default assets/f6_stats_t26.json
    TAC_GATE=tvcg|torque|filter|filter_zero    apply the gate (needs joint efforts in the observation)
    TAC_GATE_WEIGHTS=<npz>         contact-net weights, default assets/contact_net_t26.npz
    TAC_GATE_ORACLE=1              baseline: latch the truly faulty pads from step 0 (filter modes)
    TAC_GATE_TQ_NOISE=<sigma>,<bias>   corrupt the torques seen by the contact net (robustness test)
    TAC_LOG_DIR=<dir>              per-episode npz log of clean / faulty / gated tactile, p and flags
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from .faults import TacCorrupt
from .sites import N_PADS, read_tactile, tacmap_mapping, write_tactile
from .tvcg import TVCG

ASSETS = Path(__file__).resolve().parents[1] / "assets"
DEFAULT_F6_STATS = str(ASSETS / "f6_stats_t26.json")
DEFAULT_WEIGHTS = str(ASSETS / "contact_net_t26.npz")
POOL = 8  # TacMap log resolution: 240 x 240 -> 30 x 30


def _joint_vec(obs: dict[str, Any], key: str) -> np.ndarray | None:
    v = obs.get(key)
    if v is None and key == "qpos":
        ja = obs.get("joint_action")
        v = ja.get("vector", ja.get("qpos")) if isinstance(ja, dict) else None
    return None if v is None else np.asarray(v, np.float32).reshape(-1)


def apply_gate(gate: TVCG, obs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the gate on one observation and write the result back in the same layout."""
    maps, f6 = read_tactile(obs)
    if f6 is not None:
        f6 = f6.astype(np.float32)
    qe, qp = _joint_vec(obs, "qeffort"), _joint_vec(obs, "qpos")
    if qe is None or qp is None:
        raise KeyError("the gate needs joint efforts ('qeffort') and positions ('qpos') in the observation")
    f6_out, maps_out, info = gate.step(f6, maps, qe, qp)
    return write_tactile(obs, maps_out, f6_out), info


class EpisodeLog:
    """Per-episode log: clean / faulty / gated tactile (TacMap pooled to 30 px), joints, p and flags."""

    def __init__(self, out_dir: str) -> None:
        self.dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.episode: int | None = None
        self.rows: dict[str, list] = {}

    @staticmethod
    def _pooled(obs: dict[str, Any]) -> np.ndarray | None:
        if tacmap_mapping(obs) is None:
            return None
        x = read_tactile(obs)[0].astype(np.float32)
        n, h, w = x.shape
        return x.reshape(n, h // POOL, POOL, w // POOL, POOL).mean((2, 4)).round().astype(np.uint8)

    @staticmethod
    def _f6(obs: dict[str, Any]) -> np.ndarray | None:
        return None if obs.get("tactile_f6") is None else np.asarray(obs["tactile_f6"], np.float32).reshape(N_PADS, 6)

    def start(self, episode: int) -> None:
        self.flush()
        self.episode, self.rows = episode, {}

    def add(self, clean, seen, query: bool, gated=None, info=None) -> None:
        r = {"query": np.asarray(query), "map_clean": self._pooled(clean), "map_seen": self._pooled(seen),
             "f6_clean": self._f6(clean), "f6_seen": self._f6(seen),
             "qpos": _joint_vec(clean, "qpos"), "qeffort": _joint_vec(clean, "qeffort")}
        if gated is not None:
            r.update(map_filt=self._pooled(gated), f6_filt=self._f6(gated),
                     p_contact=info["p"], flag=info["flag"].astype(np.int8))
        for k, v in r.items():
            if v is not None:
                self.rows.setdefault(k, []).append(v)
        if len(self.rows.get("query", [])) % 100 == 0:
            self.flush()

    def flush(self) -> None:
        if self.episode is None or not self.rows:
            return
        n = min(len(v) for v in self.rows.values())
        tmp = os.path.join(self.dir, f".episode_{self.episode:06d}.tmp.npz")
        np.savez_compressed(tmp, **{k: np.stack(v[:n]) for k, v in self.rows.items()})
        os.replace(tmp, os.path.join(self.dir, f"episode_{self.episode:06d}.npz"))


class FaultySession:
    """Policy session wrapper that corrupts (and optionally gates) every observation before the policy sees it."""

    def __init__(self, session: Any, fault: str = "clean", severity: int = 0, first_episode: int = 1,
                 seed0: int = 500000, f6_stats: str = DEFAULT_F6_STATS, gate: TVCG | None = None,
                 oracle: bool = False, log_dir: str | None = None) -> None:
        self._session = session
        self.fault, self.severity, self.seed0, self.f6_stats = fault, int(severity), seed0, f6_stats
        self.gate, self.oracle = gate, oracle
        if oracle and gate is None:
            raise ValueError("oracle needs a gate")
        self.episode = first_episode - 1
        self._corrupt: TacCorrupt | None = None
        self._log = EpisodeLog(log_dir) if log_dir else None

    def reset(self, instruction: str | None = None, *, seed: int | None = None) -> Any:
        self.episode += 1
        s = self.seed0 + self.episode
        self._corrupt = TacCorrupt(self.fault, self.severity, seed=s, f6_stats=self.f6_stats)
        print(f"[taccorrupt] episode {self.episode}: {self.fault}:{self.severity} seed {s} "
              f"pads {list(self._corrupt.sites)}", flush=True)
        if self._log is not None:
            self._log.start(self.episode)
        if self.gate is not None:
            self.gate.reset()
            if self.oracle:
                mask = np.zeros(N_PADS, bool)
                if self.fault in ("site_loss", "stuck_value"):
                    mask[list(self._corrupt.sites)] = True
                elif self.fault != "clean":
                    mask[:] = True  # the other faults act on every pad
                self.gate.set_oracle(mask)
        return self._session.reset(instruction, seed=seed)

    def _process(self, observation: dict[str, Any], query: bool = False) -> dict[str, Any]:
        if self._corrupt is None:
            self.reset()
        seen = self._corrupt(observation)
        out, info = seen, None
        if self.gate is not None:  # errors must surface: a silently ungated run would be mislabelled
            out, info = apply_gate(self.gate, seen)
        if self._log is not None:
            try:
                self._log.add(observation, seen, query, out if info is not None else None, info)
            except Exception as e:  # logging must never break an evaluation
                print(f"[taccorrupt] log error: {e!r}", flush=True)
        return out

    def get_action_chunk(self, observation: dict[str, Any], instruction: str | None = None) -> Any:
        return self._session.get_action_chunk(self._process(observation, True), instruction=instruction)

    def update_after_action(self, observation: dict[str, Any], instruction: str | None = None) -> Any:
        return self._session.update_after_action(self._process(observation), instruction=instruction)

    def close(self) -> Any:
        if self._log is not None:
            self._log.flush()
        return self._session.close()


def maybe_wrap(session: Any) -> Any:
    """Wrap ``session`` according to the TAC_* environment variables; return it unchanged if none is set."""
    env = os.environ.get
    fault, sev = (env("TAC_FAULT", "").strip() or "clean:0").split(":")
    log_dir = env("TAC_LOG_DIR", "").strip() or None
    mode = env("TAC_GATE", "").strip() or None
    if (fault == "clean" or int(sev) == 0) and not log_dir and not mode:
        return session
    if fault == "clean" or int(sev) == 0:
        fault, sev = "clean", "0"
    gate = None
    if mode:
        noise = env("TAC_GATE_TQ_NOISE", "").strip()
        tq = tuple(float(v) for v in noise.split(",")) if noise else (0.0, 0.0)
        gate = TVCG(env("TAC_GATE_WEIGHTS", DEFAULT_WEIGHTS), mode=mode, tq_noise=tq)
    wrapped = FaultySession(session, fault, int(sev), first_episode=int(env("TAC_FAULT_EP0", "1")),
                            seed0=int(env("TAC_FAULT_SEED0", "500000")),
                            f6_stats=env("TAC_FAULT_F6_STATS", DEFAULT_F6_STATS), gate=gate,
                            oracle=env("TAC_GATE_ORACLE", "0").strip() == "1", log_dir=log_dir)
    print(f"[taccorrupt] fault {fault}:{sev}, gate {mode}, log {log_dir}", flush=True)
    return wrapped
