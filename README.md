# When Touch Lies: Tactile Faults in Dexterous Policies and Torque-Based Mitigation

Code, model assets and per-episode results for the paper. **Project page:** `docs/index.html` (served by GitHub Pages
from `docs/`).

Tactile sensors on robot hands fail in ordinary ways: a pad sticks at a false contact, a cable breaks, a reading
drifts. This repository contains:

* **TacCorrupt**: eight stateful tactile sensor faults with five severities each. They sit between the simulator and
  a frozen policy and use the same fault draws for every method.
* **TVCG** (Torque-Verified Contact Gate): a test-time gate that checks each fingertip reading against a contact net
  that reads only joint torques and angles. A reading reaches the policy only after the two agree. A pad whose
  disagreement persists is latched out and replaced by the torque estimate. The policy is not retrained, and the
  contact net is trained on clean replays only.
* A **Bench2Dex integration**: a patch for the benchmark, the evaluation script used for every result in the paper,
  and the fine-tuning code for DeCAL, ViTacFormer and T-Rex.
* **Per-episode results** for all 283 closed-loop runs of the paper, plus a script that recomputes every table from
  them.

The `taccorrupt` package needs only NumPy. It applies to any policy whose tactile input is a per-pad wrench (F6) or a
tactile image, provided the hand measures joint torque.

## Install

```bash
pip install -e .            # numpy only
pip install -e ".[train]"   # + torch, to retrain the contact net
pip install -e ".[test]"    # + pytest
python -m pytest tests      # 52 tests; the golden outputs come from the original research code
```

## Quick start

```python
import numpy as np
from taccorrupt import TacCorrupt, TVCG

fault = TacCorrupt("stuck_value", severity=5, seed=500000 + episode, f6_stats="assets/f6_stats_t26.json")
gate = TVCG("assets/contact_net_t26.npz", mode="tvcg")        # call gate.reset() at every episode start

for t in range(400):
    f6 = read_fingertip_wrench()                 # [10, 6] clean reading, pads in taccorrupt.sites.SITES order
    f6_faulty, _ = fault.apply(None, f6)         # or fault(obs) on a Bench2Dex observation dict
    fault.t += 1                                 # fault(obs) advances t itself
    f6_in, _, info = gate.step(f6_faulty, None, qeffort, qpos)   # joint efforts / positions, Bench2Dex observation order
    action = policy(f6_in, ...)
```

`info` holds the per-pad contact probability `p`, the torque wrench estimate `f6_hat` and the gate state `flag`
(0 trusted, 1 latched for phantom contact, 2 latched for missing contact, 4 oracle-latched, 5 not yet
trusted this step).

Gate modes (the baselines of the paper):

| mode | behaviour |
|---|---|
| `tvcg` | trust a pad after 3 agreeing steps, latch it after 10 disagreeing steps, substitute the torque estimate otherwise |
| `torque` | always use the torque estimate (`p > 0.5` → `f6_hat`, else zero); ignores the sensor |
| `filter` | pass the reading until the pad is latched, then substitute |
| `filter_zero` | as `filter`, but substitute zero |

## Faults

| effect | fault | what the policy receives | severity s = 1 → 5 |
|---|---|---|---|
| false contact | `stuck_value`† | constant contact reading on k pads | k = 1, 2, 3, 5, 10 |
| | `bias_drift` | offset growing over the episode | final offset 0.6 → 9.3 N |
| missing contact | `site_loss` | zero on k pads | k = 1, 2, 3, 5, 10 |
| | `taxel_dropout` | zero at random steps | p = 0.1 → 0.9 per step |
| | `saturation`† | clipped, coarsely quantised reading | range 80 → 10 %, 64 → 4 levels |
| timing or shape | `latency`† | reading from d steps ago | 50 ms → 1 s |
| | `hysteresis`† | reading lags the load | lag factor 0.5 → 0.95 |
| | `crosstalk` | mixed with neighbouring pads | mixing 0.1 → 0.5 |

† held out from the fault-augmented (FA) training baselines. Faults are scaled by the per-channel 1st and 99th
percentiles of the demonstration F6 (`scripts/f6_stats.py`). The exact parameters are in `taccorrupt/faults.py` and
the paper's appendix. Episode *e* uses fault seed 500000 + *e*.

## Repository layout

```
taccorrupt/            the package: faults.py, tvcg.py, session.py (closed-loop wrapper), augment.py (FA training)
assets/                F6 statistics, contact-net weights (canned-food task: t26; baking-tray task: t32)
scripts/               f6_stats.py, train_contact_net.py
integrations/bench2dex Bench2Dex patch, eval.sh (the evaluation protocol), start frames of the sub-task stages
integrations/policies  Bench2Dex adapters and fine-tuning code for DeCAL, ViTacFormer and T-Rex
results/               episodes.json (per-episode success of every run), tables.txt (output of make_tables.py)
analysis/              make_tables.py: recomputes the paper's tables from results/episodes.json
docs/                  project page
```

## Reproducing the paper

**Tables from the released results** (no simulator needed):

```bash
python analysis/make_tables.py    # RQ1, RQ2 grid, RQ3 (DeCAL milk), transfer, text numbers; same as results/tables.txt
```

**Closed-loop evaluation.** See [integrations/bench2dex/README.md](integrations/bench2dex/README.md). In short:

```bash
git clone https://github.com/Bench2Dex/Bench2Dex.git && cd Bench2Dex && git checkout fd90dcc && git apply <this repo>/integrations/bench2dex/bench2dex.patch
cp -r <this repo>/integrations/policies/{DeCAL,ViTacFormer,TRex} policy/
export B2D_ROOT=$PWD B2D_DATA=<teleop data> GPU=0
bash <this repo>/integrations/bench2dex/eval.sh DeCAL milk <ckpt> stuck_value:5 1 50                  # Orig
TAC_GATE=tvcg bash <this repo>/integrations/bench2dex/eval.sh DeCAL milk <ckpt> stuck_value:5 1 50    # TVCG
```

**Contact net.** Record clean replays of the demonstrations with
`integrations/policies/TRex/f6_sim/replay_f6.py`, then run
`python scripts/train_contact_net.py <replay dir> <out.npz>`. Retraining on the baking-tray replays reproduces
`assets/contact_net_t32.npz` exactly (seeded). The replays are about 50 MB per task and can be shared on request.

**Policies.** The recipes are in the paper's appendix and in `integrations/policies/*/train.sh`.

The simulator is not bit-reproducible across GPUs and hosts, so a re-run can differ from the released episodes by a
few successes out of 50. Within one host and batch, all methods share initial states and fault draws, so comparisons
stay paired.

## Citation

```bibtex
@inproceedings{taccorrupt2027,
  title     = {When Touch Lies: Tactile Faults in Dexterous Policies and Torque-Based Mitigation},
  author    = {Anonymous},
  booktitle = {Under review},
  year      = {2027}
}
```

## License

MIT (see [LICENSE](LICENSE)). The files under `integrations/` adapt code from Bench2Dex, DeCAL, ViTacFormer and
T-Rex, which keep their own licenses. The patches only work on top of those projects.
