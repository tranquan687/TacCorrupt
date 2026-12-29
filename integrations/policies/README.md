# Policies

Bench2Dex adapters and fine-tuning code for the three policies of the paper. Copy each directory to
`Bench2Dex/policy/<name>` (see `../bench2dex/README.md`). The deploy files (`deploy_policy.py`, `.yml`) are what the
Bench2Dex policy server loads. Each policy needs its own upstream code:

| policy | upstream | what is here |
|---|---|---|
| DeCAL (arXiv:2609.09119) | [AureleoPKU/DeCAL](https://github.com/AureleoPKU/DeCAL), `DECAL_ROOT` | LeRobot conversion, norm stats, training entry point with the Bench2Dex robot registered, fault-augmented training (`tac_aug.py`), `train.sh` |
| ViTacFormer (RSS) | [RoboVerseOrg/ViTacFormer](https://github.com/RoboVerseOrg/ViTacFormer), `VITAC_ROOT` | training cache, dataset, training entry point, `train.sh` |
| T-Rex (arXiv:2606.17055) | [ZhuoyangLiu2005/T-Rex](https://github.com/ZhuoyangLiu2005/T-Rex) at `ba4047c`, `TREX_ROOT` | `trex_bench2dex.patch` (apply inside the T-Rex clone), data conversion, 62-D end-effector action space, tactile inputs, `train.sh` |

Recipes used in the paper (details in its appendix):

| | DeCAL | ViTacFormer | T-Rex |
|---|---|---|---|
| init | InternVLA-A1-3B | ImageNet ResNet-18 | public T-Rex mid-training checkpoint |
| trained | LoRA 16 / 16 / 32 (understanding / generation / action) | all | LoRA latent 16, action 32; tac: tactile expert + deformation encoder (lr 3e-5) |
| schedule | 32k steps, 4 GPUs x batch 4, lr 5e-5 | 100 epochs, batch 16, lr 1e-4 | 8 epochs, 4 GPUs x batch 8, lr 1e-4 |
| tac model | `TACTILE=1` | `--use_tactile --tactile_teacher_forcing_epochs 5` | `USE_TACTILE_VEC=1 USE_TACTILE_DEFORM=1 USE_TACTILE_VQVAE=1 TRAIN_DEFORM_ENCODER=1` |
| test-time chunking | 12 actions per query, 4-step blend | every 2 steps, temporal ensembling | 12 actions per query, 4-step blend |

**Fault-augmented (FA) baselines.** Train DeCAL again with `DECAL_B2D_TAC_AUG="p_clean=0.5"` (or `0.8`) and
`DECAL_B2D_TAC_AUG_STATS=assets/f6_stats_t26.json`. Each sample keeps its clean tactile input with probability
`p_clean`. Otherwise it gets one of the four training faults (bias drift, site loss, taxel dropout, crosstalk) at a
random severity, drawn by `taccorrupt.augment.FaultAugmenter`.

**Fingertip F6 and replays.** `TRex/fingertip_f6.py` computes the per-pad wrench from PhysX contacts.
`TRex/f6_sim/replay_f6.py` replays demonstrations and records the contacts, joint torques and angles that
`scripts/f6_stats.py` and `scripts/train_contact_net.py` use.
