#!/usr/bin/env bash
# Closed-loop TacCorrupt evaluation of one policy on one task stage in Bench2Dex (the protocol of the paper).
#
#   bash eval.sh <policy> <stage> <checkpoint> <fault:severity|clean> <first episode> <last episode> [extra args]
#
#   policy  DeCAL | DeCAL_notac | ViTacFormer | ViTacFormer_notac | TRex | TRex_notac
#   stage   milk    canned-food task, milk-box stage (starts after the left-hand stage, scored by place_can_3)
#           brush   baking-tray task, brush stage (starts at the initial state, scored by place_brush)
#           gelatin baking-tray task, gelatin stage (starts after the spatula stage, scored by place_gelatin)
#
# Gate (TVCG and baselines): set TAC_GATE=tvcg|torque|filter and TAC_GATE_WEIGHTS=<npz> (see taccorrupt/session.py).
# Environment: B2D_ROOT (patched Bench2Dex checkout), B2D_DATA (Bench2Dex teleop dataset root, the directory that
# holds <task>/replay-generalization), OUT (output root, default ./eval_out), GPU (one GPU for server and simulator).
#
# Episode e uses simulator seed 100000000 + e and fault seed 500000 + e, so all methods see the same initial states
# and fault draws. 400 policy steps (20 Hz). A part that stops early (Isaac crash, stall) is resumed at the next
# episode, at most 4 times. A stall guard kills the process group when no output changes for 15 min or the log shows a
# CUDA / PhysX failure, so a hung simulator never holds the GPU.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
POLICY=$1; STAGE=$2; CKPT=$3; FS=$4; S=$5; E=$6; shift 6
B2D_ROOT=${B2D_ROOT:?set B2D_ROOT to the patched Bench2Dex checkout}
B2D_DATA=${B2D_DATA:?set B2D_DATA to the Bench2Dex teleop dataset root}
OUT=${OUT:-$PWD/eval_out}; GPU=${GPU:?set GPU}
export PYTHONPATH="$(cd "$HERE/../.." && pwd):${PYTHONPATH:-}"     # taccorrupt package for the policy server
export HDF5_USE_FILE_LOCKING=FALSE HACO_JOINT_EFFORT=1              # the client sends joint efforts (qeffort)

case $POLICY in
  DeCAL)             POL=DeCAL;       MODE=f6;        EXTRA=(--exec-horizon 12 --blend-steps 4) ;;
  DeCAL_notac)       POL=DeCAL;       MODE=none;      EXTRA=(--exec-horizon 12 --blend-steps 4) ;;
  ViTacFormer)       POL=ViTacFormer; MODE=f6;        EXTRA=() ;;
  ViTacFormer_notac) POL=ViTacFormer; MODE=none;      EXTRA=() ;;
  TRex)              POL=TRex;        MODE=deform_f6; EXTRA=(--stats "$CKPT/stats_data.json" --exec-horizon 12 --blend-steps 4) ;;
  TRex_notac)        POL=TRex;        MODE=none;      EXTRA=(--stats "$CKPT/stats_data.json" --exec-horizon 12 --blend-steps 4) ;;
  *) echo "unknown policy $POLICY"; exit 1 ;;
esac
case $STAGE in
  milk)    TASK=26_canned_food_tray_line_arrangement; SUCC=place_can_3
           EXTRA+=(--init-state-frames "$HERE/start_frames/milk_start_frames.json") ;;
  brush)   TASK=32_baking_tray_prep_with_tools; SUCC=place_brush; export B2D_SUCCESS_STAGE_NODEPS=1 ;;
  gelatin) TASK=32_baking_tray_prep_with_tools; SUCC=place_gelatin; export B2D_SUCCESS_STAGE_NODEPS=1
           EXTRA+=(--init-state-frames "$HERE/start_frames/gelatin_start_frames.json") ;;
  *) echo "unknown stage $STAGE"; exit 1 ;;
esac
f=${FS%%:*}; s=${FS##*:}; [ "$f" = clean ] && s=0
if [ "$f" = clean ]; then unset TAC_FAULT; else export TAC_FAULT=$FS; fi
NAME=${STAGE}_${POLICY}_${f}_s${s}${TAC_GATE:+_$TAC_GATE}
ANCHOR=$B2D_DATA/$TASK/replay-generalization
mkdir -p "$OUT"

run_part() {  # run_part <part name> <first> <last>
    local part=$1 a=$2 z=$3 dir=$OUT/$1
    mkdir -p "$dir"
    [ -n "${TAC_GATE:-}" ] && export TAC_LOG_DIR=$dir/taclog
    ( cd "$B2D_ROOT" && TAC_FAULT_EP0=$a exec setsid bash policy/TRex/eval_tactile_channels.sh $TASK multi_iiwa7_with_sharpa \
        $MODE --policy $POL --gpu $GPU --server-gpu $GPU --ckpt "$CKPT" --anchor-dir "$ANCHOR" --output-root "$dir" \
        --episodes $((z - a + 1)) --start-episode $a --channels none --seed 100000000 --success-stage $SUCC \
        --episode-steps 400 "${EXTRA[@]}" "$@" > "$dir/eval.log" 2>&1 < /dev/null ) &
    local pid=$!   # session and process-group leader (setsid replaces the subshell)
    while kill -0 $pid 2>/dev/null; do
        sleep 60
        if [ -z "$(find "$dir" -newermt '-15 minutes' -print -quit)" ] ||
           grep -aq "CUDA error\|CUDA out of memory\|PhysX has reported too many errors\|BrokenPipeError" "$dir/eval.log"; then
            echo "[eval] stalled or failed: killing process group $pid" >> "$dir/eval.log"
            kill -TERM -- -$pid 2>/dev/null; sleep 10; kill -KILL -- -$pid 2>/dev/null
        fi
    done
    wait $pid
}

for try in 0 1 2 3 4; do
    (( S > E )) && break
    part=${NAME}_ep${S}_${E}
    run_part "$part" "$S" "$E" "$@"
    last=$(grep -a "Episode finished" "$OUT/$part/eval.log" | tail -1 | sed -E 's/^\[ep ([0-9]+)\].*/\1/')
    [[ -z "$last" ]] && last=$((S - 1))
    S=$((last + 1))
done
cat "$OUT"/${NAME}_ep*/eval.log 2>/dev/null | grep -a "Episode finished" |
    sed -E 's/^\[ep ([0-9]+)\] Episode finished: (\w+).*/\1 \2/' | sort -un |
    awk -v n="$NAME" '{t++; if ($2 == "SUCCESS") s++} END {printf "%s: %d/%d successes\n", n, s, t}'
