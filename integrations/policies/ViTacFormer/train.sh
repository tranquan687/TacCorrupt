#!/usr/bin/env bash
# ViTacFormer on Bench2Dex (cache from prepare_cache.py), one GPU, 100 epochs, batch 16 (the recipe of the paper).
# Run from the Bench2Dex root with this directory copied to policy/ViTacFormer.
#
#   bash policy/ViTacFormer/train.sh <cache dir> <checkpoint dir> --use_tactile --tactile_teacher_forcing_epochs 5   # tac
#   bash policy/ViTacFormer/train.sh <cache dir> <checkpoint dir>                   # no-touch model
set -e
CACHE=$1; CKPT_DIR=$2; shift 2
export VITAC_ROOT=${VITAC_ROOT:?set VITAC_ROOT to a ViTacFormer clone} PYTHONUNBUFFERED=1
python policy/ViTacFormer/train_b2d.py --cache "$CACHE" --ckpt-dir "$CKPT_DIR" --num_epochs ${EPOCHS:-100} \
    --num_workers ${NUM_WORKERS:-8} "$@"
