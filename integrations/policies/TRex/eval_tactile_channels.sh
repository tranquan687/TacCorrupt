#!/usr/bin/env bash
# Evaluate T-Rex on one task across generalization channels with TacMap capture.
#
# Server: script/policy_model_server.py in the T-Rex env with policy/TRex/deploy_policy.yml.
# Client: the TacMap-capturing Isaac runner (policy/GR00T_n15_Tactile/run_policy.py via
#         tactile_eval_client.py) — it sends cam_stereo_{left,right}, both wrist cameras,
#         qpos and the 10 Sharpa fingertip TacMaps every policy step, so every tactile_mode
#         (none | deform | f6 | deform_f6) runs through the same client and the same seeds.
#         F6 modes also turn on the fingertip contact sensors (TREX_FINGERTIP_F6=1), which add
#         the simulated wrench to each observation (policy/TRex/fingertip_f6.py).
#
# Usage:
#   bash policy/TRex/eval_tactile_channels.sh TASK ROBOT_KEY TACTILE_MODE [options]
# Options:
#   --gpu ID               Isaac Sim GPU (default 0)
#   --server-gpu ID        T-Rex server GPU (default: --gpu)
#   --episodes N           Episodes per channel (default 3)
#   --start-episode N      First episode index (default 1; seeds follow the index, so a
#                          channel cut short can be finished with the same seeds)
#   --channels "a b ..."   Generalization profiles (default "none cov_only inv_only inv_cov")
#   --anchor-dir PATH      Replay HDF5 dir used as anchors (required by none/cov_only/inv_only)
#   --output-root PATH     Output dir (default ../output/trex_eval/<task>/<mode>_<timestamp>)
#   --episode-steps N      Policy-step budget (default: task budget from script/eval_budget.sh)
#   --ckpt PATH            Override checkpoint_path
#   --stats PATH           Override stats_path
#   --seed N               Base seed (default 100000000)
#   --no-video             Skip MP4 export
#   --exec-horizon N       Actions executed per slow tick (default from yml)
#   --blend-steps K        Cross-fade the first K actions of each new chunk (default 0 = off)
#   --max-step-delta D     Per-step joint-target rate limit in rad (default off)
#   --kit-args "ARGS"      Extra Omniverse Kit args for the Isaac client (default none)
#   --kit-multi-gpu        Leave Kit's multi-GPU renderer on (it then also opens a context on GPU 0)
#   --tactile-log          Save per-episode tactile diagnostics (<out>/<channel>/tactile_logs/*.npz):
#                          TacMaps, contact stats and the tactile expert's effect vs. a no-contact
#                          counterfactual (adds one extra fast tick per query, ~15-25% slower)
#   --zero-tactile         Ablation: feed the tactile expert all-zero F6 / deform (sensors and
#                          --tactile-log still see the real contacts)
#   --record-stride N      Record cameras every N policy steps (default 1); videos are
#                          exported at 20/N fps so they play back in real time
#   --init-state-frames F  JSON {anchor basename: frame}: start each episode from its anchor demo's
#                          recorded state at that frame (sub-task eval; channel none only)
#   --success-stage ID     Sub-task eval: success / early stop / success-failure records follow this
#                          metrics stage (e.g. place_can_3) instead of the full task
#   --policy NAME          Policy served (default TRex): policy/NAME/deploy_policy.{py,yml}, e.g.
#                          ViTacFormer or DeCAL (TACTILE_MODE f6 turns on the fingertip wrench they read)
# Env: SERVER_PYTHON (default: ~/miniconda3/envs/trex/bin/python for TRex, TREX_PYTHON kept as
#      an alias; envs/vitacformer for ViTacFormer, envs/decal for DeCAL,
#      envs/dextacwam for DexTacWAM),
#      ISAAC_PYTHON (default ~/miniconda3/envs/env_isaaclab/bin/python).
set -euo pipefail

if [[ $# -lt 3 ]]; then
    sed -n '2,48p' "$0" >&2
    exit 2
fi
TASK=$1; ROBOT_KEY=$2; MODE=$3; shift 3

GPU_ID=0
SERVER_GPU=""
EPISODES=3
START_EPISODE=1
CHANNELS="none cov_only inv_only inv_cov"
ANCHOR_DIR=""
OUTPUT_ROOT=""
EPISODE_STEPS=""
CKPT=""
STATS=""
SEED=100000000
EXPORT_VIDEO=true
RECORD_STRIDE=1
EXEC_HORIZON=""
BLEND_STEPS=""
MAX_STEP_DELTA=""
# Extra Kit args for the Isaac client (empty by default).  By default Kit's multi-GPU renderer
# is turned off so the client uses only --gpu: with it on, Kit also opens a context on GPU 0
# (its Vulkan device enumeration ignores CUDA_VISIBLE_DEVICES).  Turning it off needs
# --/renderer/activeGpu in Kit's own numbering (= nvidia-smi on hosts with identical GPUs);
# Isaac Lab's AppLauncher sets the CUDA index 0 there, and Kit then fails with "No device could
# be created" (tested 2026-11-02).
KIT_ARGS=""
KIT_MULTI_GPU=false
TACTILE_LOG=false
ZERO_TACTILE=false
INIT_STATE_FRAMES=""
SUCCESS_STAGE=""
POLICY=TRex
while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu) GPU_ID=$2; shift 2 ;;
        --server-gpu) SERVER_GPU=$2; shift 2 ;;
        --episodes) EPISODES=$2; shift 2 ;;
        --start-episode) START_EPISODE=$2; shift 2 ;;
        --channels) CHANNELS=$2; shift 2 ;;
        --anchor-dir) ANCHOR_DIR=$2; shift 2 ;;
        --output-root) OUTPUT_ROOT=$2; shift 2 ;;
        --episode-steps) EPISODE_STEPS=$2; shift 2 ;;
        --ckpt) CKPT=$2; shift 2 ;;
        --stats) STATS=$2; shift 2 ;;
        --seed) SEED=$2; shift 2 ;;
        --no-video) EXPORT_VIDEO=false; shift ;;
        --record-stride) RECORD_STRIDE=$2; shift 2 ;;
        --exec-horizon) EXEC_HORIZON=$2; shift 2 ;;
        --blend-steps) BLEND_STEPS=$2; shift 2 ;;
        --max-step-delta) MAX_STEP_DELTA=$2; shift 2 ;;
        --kit-args) KIT_ARGS=$2; shift 2 ;;
        --kit-multi-gpu) KIT_MULTI_GPU=true; shift ;;
        --tactile-log) TACTILE_LOG=true; shift ;;
        --zero-tactile) ZERO_TACTILE=true; shift ;;
        --init-state-frames) INIT_STATE_FRAMES=$2; shift 2 ;;
        --success-stage) SUCCESS_STAGE=$2; shift 2 ;;
        --policy) POLICY=$2; shift 2 ;;
        --server-overrides) SERVER_EXTRA=$2; shift 2 ;;
        *) echo "[trex-eval] ERROR: unknown option $1" >&2; exit 2 ;;
    esac
done
case "${MODE}" in none|deform|f6|deform_f6) ;; *) echo "[trex-eval] ERROR: TACTILE_MODE must be none|deform|f6|deform_f6" >&2; exit 2 ;; esac
# Other modes keep the sensors off unless TREX_FINGERTIP_F6=1 is set (logs the raw wrench with --tactile-log).
case "${MODE}" in *f6) export TREX_FINGERTIP_F6=1 ;; *) export TREX_FINGERTIP_F6=${TREX_FINGERTIP_F6:-0} ;; esac
# HACO also reads the hand-joint torque (policy/HACo/deploy_policy.py).
if [[ "${POLICY}" == HACo ]]; then export HACO_JOINT_EFFORT=${HACO_JOINT_EFFORT:-1}; fi
SERVER_GPU=${SERVER_GPU:-${GPU_ID}}
if [[ "${KIT_MULTI_GPU}" != true ]]; then
    KIT_ARGS="--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/renderer/activeGpu=${GPU_ID}${KIT_ARGS:+ ${KIT_ARGS}}"
fi
# GPU ids follow nvidia-smi numbering. CUDA's default FASTEST_FIRST order differs on hosts
# with mixed GPU models (e.g. RTX 6000 Ada + RTX A6000), so pin the PCI bus order.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
# Optional: keep Isaac/Kit and Python temp files elsewhere if /tmp is cleaned by the host.
if [[ -n "${TMPDIR_OVERRIDE:-}" ]]; then
    export TMPDIR="${TMPDIR_OVERRIDE}"
    mkdir -p "${TMPDIR}"
fi
# The inference recorder keeps one camera frame every DEX2BENCH_RECORD_STRIDE policy steps
# (default 3); policy steps run at 20 Hz, so real-time playback is 20/stride fps.
export DEX2BENCH_RECORD_STRIDE="${RECORD_STRIDE}"
VIDEO_FPS=$(( 20 / RECORD_STRIDE > 0 ? 20 / RECORD_STRIDE : 1 ))

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"
CONFIG="${REPO_ROOT}/policy/${POLICY}/deploy_policy.yml"
[[ -f "${CONFIG}" ]] || { echo "[trex-eval] ERROR: no ${CONFIG}" >&2; exit 2; }

case "${POLICY}" in
    ViTacFormer) DEFAULT_SERVER_PYTHON=$HOME/miniconda3/envs/vitacformer/bin/python ;;
    DeCAL) DEFAULT_SERVER_PYTHON=$HOME/miniconda3/envs/decal/bin/python ;;
    DexTacWAM) DEFAULT_SERVER_PYTHON=$HOME/miniconda3/envs/dextacwam/bin/python ;;
    HACo) DEFAULT_SERVER_PYTHON=${HACO_PYTHON:-python} ;;
    *) DEFAULT_SERVER_PYTHON=${TREX_PYTHON:-$HOME/miniconda3/envs/trex/bin/python} ;;
esac
SERVER_PYTHON=${SERVER_PYTHON:-${DEFAULT_SERVER_PYTHON}}
ISAAC_PYTHON=${ISAAC_PYTHON:-$HOME/miniconda3/envs/env_isaaclab/bin/python}
for py in "${SERVER_PYTHON}" "${ISAAC_PYTHON}"; do
    [[ -x "${py}" ]] || { echo "[trex-eval] ERROR: python not found: ${py}" >&2; exit 1; }
done
# Isaac's helper tools (Kit, zenity lookups) resolve from PATH.
export PATH="$(dirname "${ISAAC_PYTHON}"):${PATH}"

# Isaac Sim pops a blocking zenity "IOMMU Enabled" dialog on this machine; on a
# virtual display nobody can click it and the client hangs. Shadow zenity with a no-op.
NOZENITY_DIR="${REPO_ROOT}/.cache/nozenity"
mkdir -p "${NOZENITY_DIR}"
printf '#!/bin/sh\nexit 0\n' > "${NOZENITY_DIR}/zenity"
chmod +x "${NOZENITY_DIR}/zenity"
export PATH="${NOZENITY_DIR}:${PATH}"

# The tactile runner uses IsaacLab's GUI rendering experience (camera parity) even when
# headless, which needs an X display: start a private Xvfb when DISPLAY is unset.
# Xvfb comes from the system or, if absent, a conda env
# (conda create -n xvfb -c conda-forge xorg-xvfb-server).
if [[ -z "${DISPLAY:-}" ]]; then
    XVFB_BIN=${XVFB_BIN:-$(command -v Xvfb || echo "$HOME/miniconda3/envs/xvfb/bin/Xvfb")}
    if [[ ! -x "${XVFB_BIN}" ]]; then
        echo "[trex-eval] ERROR: no Xvfb found (install: conda create -n xvfb -c conda-forge xorg-xvfb-server)" >&2
        exit 1
    fi
    XDISPLAY=":$((100 + $(id -u) % 100))"   # per-user display, avoids clashing with others' Xvfb
    if ! pgrep -u "$(id -u)" -f "Xvfb ${XDISPLAY}" >/dev/null 2>&1; then
        rm -f "/tmp/.X${XDISPLAY#:}-lock" 2>/dev/null || true
        "${XVFB_BIN}" "${XDISPLAY}" -screen 0 1024x768x24 -nolisten tcp &
        sleep 3
    fi
    export DISPLAY="${XDISPLAY}"
    echo "[trex-eval] DISPLAY=${DISPLAY} (${XVFB_BIN})"
fi

if [[ -z "${EPISODE_STEPS}" ]]; then
    EVAL_BUDGET_PYTHON="${ISAAC_PYTHON}"
    source script/eval_budget.sh
    eval_budget_compute "${TASK}" "" ""
    EPISODE_STEPS="${EVAL_EPISODE_STEPS}"
fi
if [[ -z "${OUTPUT_ROOT}" ]]; then
    OUTPUT_ROOT="$(cd .. && pwd)/output/trex_eval/${TASK}/${MODE}_$(date +%Y%m%d_%H%M%S)"
fi
mkdir -p "${OUTPUT_ROOT}"
echo "[trex-eval] policy=${POLICY} task=${TASK} robot=${ROBOT_KEY} mode=${MODE} gpu=${GPU_ID} server_gpu=${SERVER_GPU}"
echo "[trex-eval] channels=(${CHANNELS}) episodes=${EPISODES} episode_steps=${EPISODE_STEPS} seed=${SEED}"
echo "[trex-eval] output_root=${OUTPUT_ROOT}"

SERVER_PID=""
stop_server() {
    if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
        kill "${SERVER_PID}" 2>/dev/null || true
        for _ in 1 2 3 4 5; do kill -0 "${SERVER_PID}" 2>/dev/null || break; sleep 1; done
        kill -9 "${SERVER_PID}" 2>/dev/null || true
        wait "${SERVER_PID}" 2>/dev/null || true
    fi
    SERVER_PID=""
}
trap stop_server EXIT INT TERM

free_port() {
    "${ISAAC_PYTHON}" -c 'import socket; s=socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()'
}

run_channel() {
    local channel=$1
    local out="${OUTPUT_ROOT}/${channel}"
    mkdir -p "${out}"
    local port
    port=$(free_port)

    local server_overrides=(
        --policy_name "${POLICY}" --task_name "${TASK}" --robot_key "${ROBOT_KEY}"
        --use_active_dof true --tactile_mode "${MODE}" --seed "${SEED}"
    )
    [[ -n "${CKPT}" ]] && server_overrides+=(--checkpoint_path "${CKPT}")
    [[ -n "${STATS}" ]] && server_overrides+=(--stats_path "${STATS}")
    [[ -n "${EXEC_HORIZON}" ]] && server_overrides+=(--exec_horizon "${EXEC_HORIZON}")
    [[ -n "${BLEND_STEPS}" ]] && server_overrides+=(--chunk_blend_steps "${BLEND_STEPS}")
    [[ -n "${MAX_STEP_DELTA}" ]] && server_overrides+=(--max_step_delta "${MAX_STEP_DELTA}")
    [[ "${TACTILE_LOG}" == true ]] && server_overrides+=(--tactile_log_dir "${out}/tactile_logs")
    [[ "${ZERO_TACTILE}" == true ]] && server_overrides+=(--zero_tactile true)
    # --server-overrides "key value ...": extra deploy_policy.yml overrides for the policy server.
    # shellcheck disable=SC2206
    [[ -n "${SERVER_EXTRA:-}" ]] && server_overrides+=(${SERVER_EXTRA})

    echo "[trex-eval] ===== channel=${channel} port=${port} ====="
    CUDA_VISIBLE_DEVICES="${SERVER_GPU}" PYTHONWARNINGS=ignore \
        "${SERVER_PYTHON}" script/policy_model_server.py \
        --host 127.0.0.1 --port "${port}" --config "${CONFIG}" \
        --overrides "${server_overrides[@]}" &
    SERVER_PID=$!

    local ready=0
    for _ in $(seq 1 600); do
        if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
            echo "[trex-eval] ERROR: server exited before opening port ${port}" >&2
            SERVER_PID=""
            return 1
        fi
        if "${ISAAC_PYTHON}" -c "import socket,sys; s=socket.socket(); s.settimeout(1); sys.exit(s.connect_ex(('127.0.0.1', ${port})))" 2>/dev/null; then
            ready=1; break
        fi
        sleep 1
    done
    [[ "${ready}" == 1 ]] || { echo "[trex-eval] ERROR: server not ready" >&2; stop_server; return 1; }
    echo "[trex-eval] server ready"

    local client_overrides=(
        --policy_name "${POLICY}" --policy_display_name "${POLICY}-${MODE}"
        --task_name "${TASK}" --robot_key "${ROBOT_KEY}" --use_active_dof true
        --ckpt_dir "${CKPT:-trex_midtrain}" --ckpt_name "${POLICY}-${MODE}"
        --num_episodes "${EPISODES}" --start_episode "${START_EPISODE}" --seed "${SEED}"
        --episode_steps "${EPISODE_STEPS}" --warmup_steps 60
        --enable_generalization true --generalization_profile "${channel}" --generalization_split unseen
        --output_dir "${out}" --record_dir "${out}/records" --record_all true
        --headless true   # the tactile runner does not force headless like run_policy.py does
    )
    local run_policy_args=()
    [[ -n "${KIT_ARGS}" ]] && run_policy_args+=("'--kit_args', '${KIT_ARGS}'")
    [[ -n "${INIT_STATE_FRAMES}" ]] && run_policy_args+=("'--init-state-frames', '${INIT_STATE_FRAMES}'")
    [[ -n "${SUCCESS_STAGE}" ]] && run_policy_args+=("'--success-stage', '${SUCCESS_STAGE}'")
    if (( ${#run_policy_args[@]} )); then
        client_overrides+=(--run_policy_args "[$(IFS=,; echo "${run_policy_args[*]}")]")
    fi
    [[ -n "${ANCHOR_DIR}" ]] && client_overrides+=(--anchor_dir "${ANCHOR_DIR}")

    local rc=0
    # The runner lives in a subdirectory; put the repo root on the path for utils/, collector/, ...
    CUDA_VISIBLE_DEVICES="${GPU_ID}" PYTHONWARNINGS=ignore::UserWarning \
        PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
        "${ISAAC_PYTHON}" policy/GR00T_n15_Tactile/tactile_eval_client.py \
        --host 127.0.0.1 --port "${port}" --config "${CONFIG}" \
        --overrides "${client_overrides[@]}" || rc=$?
    stop_server

    if [[ "${EXPORT_VIDEO}" == true ]]; then
        while IFS= read -r h; do
            "${ISAAC_PYTHON}" tools/export/export_video.py "${h}" --output "${h%.hdf5}_grid.mp4" --fps "${VIDEO_FPS}" >/dev/null \
                && echo "[trex-eval] video: ${h%.hdf5}_grid.mp4"
        done < <(find "${out}/records" -name '*.hdf5' 2>/dev/null | sort)
    fi
    return "${rc}"
}

FAILED=()
for ch in ${CHANNELS}; do
    run_channel "${ch}" || FAILED+=("${ch}")
done

"${ISAAC_PYTHON}" - "${OUTPUT_ROOT}" "${MODE}" ${CHANNELS} <<'PY'
import json, os, sys
root, mode, channels = sys.argv[1], sys.argv[2], sys.argv[3:]
rows = ["mode\tchannel\tepisodes\tsuccess_rate\tlatched_stage_completion\tsafety_violation_step_rate"]
for ch in channels:
    path = os.path.join(root, ch, "summary.json")
    if not os.path.exists(path):
        rows.append(f"{mode}\t{ch}\tMISSING\t\t\t")
        continue
    d = json.load(open(path))
    core = d["core_metrics"]
    rows.append("\t".join([
        mode, ch, str(d["metadata"].get("n_episodes")),
        f'{core["completion"]["success_rate"]:.3f}',
        f'{core["progress"]["latched_stage_completion_rate"]:.3f}',
        f'{core["safety"]["safety_violation_step_rate"]:.3f}',
    ]))
open(os.path.join(root, "results.tsv"), "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
PY
echo "[trex-eval] results: ${OUTPUT_ROOT}/results.tsv"
if (( ${#FAILED[@]} )); then
    echo "[trex-eval] channels with errors: ${FAILED[*]}" >&2
    exit 1
fi
