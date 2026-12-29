# Bench2Dex integration

The evaluation protocol of the paper on Bench2Dex (`multi_iiwa7_with_sharpa`: two KUKA iiwa7 arms with Sharpa hands
and ten fingertip tactile pads).

## Setup

1. Clone Bench2Dex and check out the commit the patch was made against, then apply the patch:

   ```bash
   git clone https://github.com/Bench2Dex/Bench2Dex.git Bench2Dex && cd Bench2Dex
   git checkout fd90dcc625b66c2e535a8b25bcf75bc81c7b080d
   git apply <taccorrupt>/integrations/bench2dex/bench2dex.patch
   cp -r <taccorrupt>/integrations/policies/{DeCAL,ViTacFormer,TRex} policy/
   ```

2. Install Bench2Dex (Isaac Lab) and the environment of each policy as their READMEs describe. Install this package
   (`pip install -e <taccorrupt>`) in each policy environment, or let `eval.sh` add it to `PYTHONPATH`.

The patch changes:

| file | change |
|---|---|
| `script/policy_model_server.py` | wraps the loaded policy session with `taccorrupt.session.maybe_wrap`, so faults and the gate are set by environment variables (`TAC_FAULT`, `TAC_GATE`, ...) |
| `policy/GR00T_n15_Tactile/run_policy.py` | Isaac client: `--init-state-frames` (start a sub-task stage from a demonstration frame), `--success-stage` (score and stop on that stage), joint efforts in the observation (`HACO_JOINT_EFFORT=1`), simulated fingertip F6 |
| `policy/GR00T_n15_Tactile/tactile_deployment.py`, `benchmark/*.py` | stage-only success scoring and the matching records |
| `main.py` | clean exit after the last episode |

## Evaluation

```bash
export B2D_ROOT=<patched Bench2Dex> B2D_DATA=<teleop dataset root> GPU=0 OUT=eval_out
bash eval.sh <policy> <stage> <checkpoint> <fault:severity|clean> <first episode> <last episode>
```

* `policy`: `DeCAL`, `ViTacFormer`, `TRex`, or their `_notac` models.
* `stage`: `milk` (canned-food task, milk-box stage), `gelatin` or `brush` (baking-tray task).
* Gate: add `TAC_GATE=tvcg` (or `torque`, `filter`, `filter_zero`). The default contact net is the canned-food net
  (`assets/contact_net_t26.npz`). The paper used it for the milk and gelatin stages, and
  `TAC_GATE_WEIGHTS=assets/contact_net_t32.npz` for brush.
* Torque-noise test: `TAC_GATE_TQ_NOISE=1.0,1.0` (σ and per-episode bias, in units of the per-joint torque spread).

Episode *e* uses simulator seed 10^8 + *e* and fault seed 500000 + *e*. Each episode runs for at most 400 policy steps
at 20 Hz. The policy server and the simulator share one GPU. The script prints the success count and writes the
per-episode records to `$OUT/<run>/`. A stall guard kills the run's process group if the log stops changing for
15 minutes or shows a CUDA or PhysX failure. The run then resumes at the next episode, at most four times.

The paper evaluated episodes 1-50 of every configuration. Its results are in `results/episodes.json`.
