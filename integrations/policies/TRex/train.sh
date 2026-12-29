#!/bin/bash
# T-Rex post-training on Bench2Dex (run inside a T-Rex clone patched with trex_bench2dex.patch).
# Defaults = the paper's no-touch recipe: resume the public mid-training checkpoint, 62-D absolute EEF action space,
# robot state (noise 0.02 rad, token dropout 0.2), LoRA latent r16 / action r32, 8 epochs, 4 GPUs x batch 8, lr 1e-4.
#
#   no-touch model:  TREX_ROOT=<T-Rex> DATA_JSON=<converted json> RESUME_CHECKPOINT=<midtrain> bash train.sh
#   tac model:       USE_TACTILE_VEC=1 USE_TACTILE_DEFORM=1 USE_TACTILE_VQVAE=1 TRAIN_DEFORM_ENCODER=1 \
#                    DEFORM_ENCODER_LR=3e-5 TREX_ROOT=... DATA_JSON=<json converted with --tactile> bash train.sh
# Data: policy/TRex/convert_bench2dex_to_trex_json.py --action-space eef62abs (add --tactile for the tac model).
set -e

export PATH=${TREX_ENV:+$TREX_ENV/bin:}$PATH

PROJECT_ROOT=${TREX_ROOT:?set TREX_ROOT to the patched T-Rex clone}
WORK=${WORK:-$PWD/trex_work}
cd ${PROJECT_ROOT}/scripts

export PYTHONPATH=${PROJECT_ROOT}:${PYTHONPATH:-}
export WANDB_MODE=${WANDB_MODE:-offline}
export WANDB_DIR=${WORK}/trex_logs
export HF_HOME=${WORK}/hf_home
export TRITON_CACHE_DIR=${WORK}/.cache/triton
export PYTHONUNBUFFERED=1

NUM_GPUS=${NUM_GPUS:-$(nvidia-smi -L | wc -l)}
ORIGIN_MODEL_PATH=${ORIGIN_MODEL_PATH:-${WORK}/trex_cache/Qwen3-VL-2B-Instruct}
RESUME_CHECKPOINT=${RESUME_CHECKPOINT:-${WORK}/trex_cache/T-Rex_midtrain_epoch6}
DATA_JSON=${DATA_JSON:-${WORK}/trex_data/26_iiwa7_sharpa_stereo_v2/26_iiwa7_sharpa_stereo_v2.json}
OUTPUT_DIR=${OUTPUT_DIR:-${WORK}/trex_ckpt}

EXPERIMENT_NAME=${EXPERIMENT_NAME:-trex_b2d_26}
RUN_NAME=${RUN_NAME:-${EXPERIMENT_NAME}_$(date +%m%d_%H%M)}

ACTION_DIM=${ACTION_DIM:-62}
ACTION_CHUNK=${ACTION_CHUNK:-16}
TRAIN_BSZ=${TRAIN_BSZ:-8}
GRAD_ACC=${GRAD_ACC:-1}
LR=${LR:-1e-4}
N_EPOCHS=${N_EPOCHS:-8}
SAVE_FREQ=${SAVE_FREQ:-8}
MAX_CKPTS=${MAX_CKPTS:-3}
VAL_RATIO=${VAL_RATIO:-0.02}
VAL_FREQ=${VAL_FREQ:-500}
NUM_WORKERS=${NUM_WORKERS:-4}         # train DataLoader workers per rank
MAX_STEPS=${MAX_STEPS:-0}             # >0: stop early without saving (benchmarking)

# Tactile inputs (defaults = visual-only R1). R2: USE_TACTILE_DEFORM=1 USE_TACTILE_VQVAE=0;
# R3: USE_TACTILE_VEC=1; R4: both. USE_TACTILE_VQVAE: -1 auto (on if the resume ckpt embeds
# a VQ-VAE), 0 off, 1 on. Tactile runs need a dataset converted with --tactile.
# Robot-state (qpos) input: R1s = R1 + USE_ROBOT_STATE=1. Joint-space noise (rad) and
# training-only state-token dropout guard against copying qpos into the action.
USE_ROBOT_STATE=${USE_ROBOT_STATE:-1}
STATE_NOISE_STD=${STATE_NOISE_STD:-0.02}
STATE_DROPOUT=${STATE_DROPOUT:-0.2}
USE_TACTILE_VEC=${USE_TACTILE_VEC:-0}
# Fine-tune the deform CNN (frozen by upstream design) with its own LR (wave 3).
TRAIN_DEFORM_ENCODER=${TRAIN_DEFORM_ENCODER:-0}
DEFORM_ENCODER_LR=${DEFORM_ENCODER_LR:-1e-5}
USE_TACTILE_DEFORM=${USE_TACTILE_DEFORM:-0}
USE_TACTILE_VQVAE=${USE_TACTILE_VQVAE:--1}

LORA_LATENT=${LORA_LATENT:-1}
LORA_ACTION=${LORA_ACTION:-1}
LORA_TACTILE=${LORA_TACTILE:-0}
LORA_RANK_LATENT=${LORA_RANK_LATENT:-16}
LORA_RANK_ACTION=${LORA_RANK_ACTION:-32}
LORA_RANK_TACTILE=${LORA_RANK_TACTILE:-128}
LORA_ALPHA_RATIO=${LORA_ALPHA_RATIO:-2.0}
LORA_TARGETS=${LORA_TARGETS:-attn,mlp}

mkdir -p ${WORK}/trex_logs ${TRITON_CACHE_DIR} ${OUTPUT_DIR}
MASTER_PORT=${MASTER_PORT:-$(python -c "import socket; s=socket.socket(); s.bind(('127.0.0.1', 0)); print(s.getsockname()[1])")}

echo "$(hostname): ${NUM_GPUS} GPUs, run ${RUN_NAME}"
nvidia-smi -L

accelerate launch \
    --config_file ../config/sft_qwen.yaml \
    --num_processes ${NUM_GPUS} \
    --num_machines 1 \
    --machine_rank 0 \
    --main_process_ip 127.0.0.1 \
    --main_process_port ${MASTER_PORT} \
    train.py \
    --model_path ${ORIGIN_MODEL_PATH} \
    --data_format json --data_path ${DATA_JSON} \
    --n_epochs ${N_EPOCHS} \
    --num_workers ${NUM_WORKERS} \
    --max_steps ${MAX_STEPS} \
    --save_freq ${SAVE_FREQ} \
    --max_ckpts ${MAX_CKPTS} \
    --action_dim ${ACTION_DIM} \
    --action_chunk ${ACTION_CHUNK} \
    --train_bsz_per_gpu ${TRAIN_BSZ} \
    --gradient_accumulation_steps ${GRAD_ACC} \
    --learning_rate ${LR} \
    --min_lr_ratio 0 \
    --warmup_rates 0.02 \
    --weight_decay 0 \
    --output_dir ${OUTPUT_DIR} \
    --log_dir ${OUTPUT_DIR} \
    --experiment_name ${EXPERIMENT_NAME} \
    --run_name ${RUN_NAME} \
    --use_robot_state ${USE_ROBOT_STATE} \
    --state_noise_std ${STATE_NOISE_STD} \
    --state_dropout ${STATE_DROPOUT} \
    --use_tactile_vec ${USE_TACTILE_VEC} \
    --use_tactile_deform ${USE_TACTILE_DEFORM} \
    --train_deform_encoder ${TRAIN_DEFORM_ENCODER} \
    --deform_encoder_lr ${DEFORM_ENCODER_LR} \
    --use_tactile_vqvae ${USE_TACTILE_VQVAE} \
    --tactile_intermediate_size 1536 \
    --training_stage 2 \
    --cascaded_total_steps 10 \
    --cascaded_split_step 6 \
    --resume_checkpoint ${RESUME_CHECKPOINT} \
    --resume_source midtrain \
    --use_flare 1 \
    --n_flare_tokens_per_frame 4 \
    --n_flare_steps 8 \
    --flare_loss_weight 0.5 \
    --flare_frame_stride 4 \
    --flare_layer_index -1 \
    --image_size 384 288 \
    --low_host_mem 1 \
    --val_ratio ${VAL_RATIO} \
    --val_freq ${VAL_FREQ} \
    --max_val_batches 30 \
    --lora_latent ${LORA_LATENT} \
    --lora_action ${LORA_ACTION} \
    --lora_tactile ${LORA_TACTILE} \
    --lora_rank_latent ${LORA_RANK_LATENT} \
    --lora_rank_action ${LORA_RANK_ACTION} \
    --lora_rank_tactile ${LORA_RANK_TACTILE} \
    --lora_alpha_ratio ${LORA_ALPHA_RATIO} \
    --lora_targets ${LORA_TARGETS}

echo ">>> Post-training finished."
