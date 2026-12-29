#!/usr/bin/env bash
# DeCAL fine-tuning on Bench2Dex from InternVLA-A1-3B (the recipe of the paper: LoRA 16/16/32, 32k steps,
# 4 GPUs x batch 4). Run from the Bench2Dex root with this directory copied to policy/DeCAL.
#
#   TACTILE=1 OUTPUT_DIR=ckpt/decal_t26_tac   bash policy/DeCAL/train.sh       # tac model
#   TACTILE=0 OUTPUT_DIR=ckpt/decal_t26_notac bash policy/DeCAL/train.sh       # no-touch model
#   FA baselines: add DECAL_B2D_TAC_AUG="p_clean=0.5" (or 0.8) and DECAL_B2D_TAC_AUG_STATS=<f6 stats json>
#
# Needs: DECAL_ROOT (DeCAL clone), PRETRAINED (InternVLA-A1-3B snapshot), HF_LEROBOT_HOME with the dataset made by
# convert_b2d_to_lerobot.py and its stats from stats_b2d.py; PYTHONPATH must contain the taccorrupt repo for FA.
set -e
B2D=$(cd "$(dirname "$0")" && pwd)
DECAL_ROOT=${DECAL_ROOT:?set DECAL_ROOT}; PRETRAINED=${PRETRAINED:?set PRETRAINED}
TACTILE=${TACTILE:?set TACTILE=0 or 1}; STEPS=${STEPS:-32000}; BSZ=${BSZ:-4}
export DECAL_B2D_LORA=${DECAL_B2D_LORA:-und=16/gen=16/act=32}
REPO_ID=${REPO_ID:-b2d/t26_replay}; OUTPUT_DIR=${OUTPUT_DIR:?set OUTPUT_DIR}
NUM_GPUS=${NUM_GPUS:-$(nvidia-smi -L | wc -l)}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled PYTHONUNBUFFERED=1
if [ "$TACTILE" = 1 ]; then
    TAC_ARGS=(--policy.use_tactile_gen_branch=true --policy.use_tactile_gate=true --policy.use_tactile_force=true)
else
    TAC_ARGS=(--policy.use_tactile_gen_branch=false --policy.use_tactile_gate=false --policy.use_tactile_force=false
              --policy.lambda_tactile_encoder_deform=0)
fi
cd "$DECAL_ROOT"
accelerate launch --num_processes=$NUM_GPUS --num_machines=1 --mixed_precision=no "$B2D/train_b2d.py" \
    --output_dir=$OUTPUT_DIR --job_name=$(basename $OUTPUT_DIR) --num_workers=${NUM_WORKERS:-8} \
    --policy.type=decal --policy.repo_id=lerobot_lab/decal --policy.pretrained_path=$PRETRAINED \
    --policy.push_to_hub=false --policy.gradient_checkpointing=false --policy.dtype=bfloat16 \
    --policy.optimizer_lr=5.0e-5 --policy.scheduler_warmup_steps=$(( STEPS < 20000 ? STEPS / 10 : 2000 )) \
    --policy.scheduler_decay_steps=$STEPS --policy.scheduler_decay_lr=5.0e-6 \
    --policy.freeze_vision_encoder=false --policy.train_expert_only=false --policy.train_vlm_only=false \
    --policy.qwen3_vl_variant=qwen3_vl_28l --policy.action_expert_variant=qwen3_28l \
    --policy.chunk_size=50 --policy.n_action_steps=50 --policy.max_state_dim=58 --policy.max_action_dim=58 \
    --policy.split_arm_hand_action=true --policy.arm_action_dim=14 "${TAC_ARGS[@]}" \
    --dataset.type=decal --dataset.repo_id=$REPO_ID --dataset.action_mode=abs --dataset.use_external_stats=true \
    --dataset.external_stats_path=$HF_LEROBOT_HOME/stats/abs/$REPO_ID/stats.json --dataset.image_transforms.enable=true \
    --seed=${SEED:-42} --batch_size=$BSZ --steps=$STEPS --save_freq=$STEPS --log_freq=200 --wandb.enable=false "$@"
