#!/bin/bash
#
# Multi-GPU pretraining launcher for SIGMAE
#
# Usage:
#   bash run_pretrain.sh                              # defaults: 2 GPUs, CUDA_VISIBLE_DEVICES=0,1
#   bash run_pretrain.sh 4                            # 4 GPUs, auto-select 0,1,2,3
#   bash run_pretrain.sh 2 "0,1"                      # 2 GPUs, explicitly GPU 0 and 3
#   bash run_pretrain.sh 2 "1,2" --batch_size 128     # extra args forwarded to the training script
#
# Stop:
#   bash run_pretrain.sh stop <log_file>              # kills the process group recorded in the .pid file

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAIN_SCRIPT="${SCRIPT_DIR}/run_pretraining_sigmae_info_dynamic.py"

# ---- configurable defaults --------------------------------------------------
DEFAULT_GPUS=2                     # default GPU count
DEFAULT_GPU_IDS=""                 # default GPU IDs (empty = auto 0..N-1)
DEFAULT_OUTPUT_DIR="${SCRIPT_DIR}/output/pretrain/pretrain_$(date +%Y%m%d_%H%M%S)"
DEFAULT_CONFIG=""                  # YAML config passed to the python script
DEFAULT_EXTRA_ARGS=""              # extra args forwarded to the python script
# -----------------------------------------------------------------------------

# ---- help -------------------------------------------------------------------
if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    echo "Usage: bash run_pretrain.sh [NUM_GPUS] [GPU_IDS] [-- EXTRA_ARGS...]"
    echo "       bash run_pretrain.sh stop <basename>"
    echo ""
    echo "Examples:"
    echo "  bash run_pretrain.sh                           # ${DEFAULT_GPUS} GPUs, auto 0,1"
    echo "  bash run_pretrain.sh 4                         # 4 GPUs, auto 0,1,2,3"
    echo "  bash run_pretrain.sh 2 \"0,3\"                  # GPU 0 and 3"
    echo "  bash run_pretrain.sh 4 \"\" --batch_size 128    # extra args"
    echo "  bash run_pretrain.sh stop pretrain_gpu0_1_20260517_143020"
    exit 0
fi

# ---- stop subcommand --------------------------------------------------------
if [[ "${1:-}" == "stop" ]]; then
    BASENAME="${2:-}"
    LOG_DIR="${SCRIPT_DIR}/logs"
    PID_FILE="${LOG_DIR}/${BASENAME}.pid"
    LOG_FILE="${LOG_DIR}/${BASENAME}.log"

    if [[ -z "${BASENAME}" ]]; then
        echo "ERROR: provide the basename (without .pid/.log extension)"
        echo "Usage: bash run_pretrain.sh stop <basename>"
        echo "Example: bash run_pretrain.sh stop pretrain_gpu0_1_20260517_143020"
        exit 1
    fi

    if [[ ! -f "$PID_FILE" ]]; then
        echo "ERROR: PID file not found: ${PID_FILE}"
        exit 1
    fi

    PID=$(cat "$PID_FILE")
    if [[ -z "$PID" || ! "$PID" =~ ^[0-9]+$ ]]; then
        echo "ERROR: invalid PID in ${PID_FILE}: $PID"
        exit 1
    fi

    echo "Killing process group of PID ${PID} (from ${PID_FILE})..."
    # Kill the entire process group so all GPU workers die
    kill -15 -- -"$PID" 2>/dev/null && echo "Sent SIGTERM to PGID ${PID}." || {
        echo "Process group ${PID} gone, trying individual PID..."
        kill -15 "$PID" 2>/dev/null && echo "Sent SIGTERM to PID ${PID}." || echo "PID ${PID} not running."
    }

    # Clean up pid file
    rm -f "$PID_FILE"
    echo "Done. Log preserved at: ${LOG_FILE}"
    exit 0
fi

# ---- parse arguments --------------------------------------------------------
NUM_GPUS="${1:-$DEFAULT_GPUS}"
GPU_IDS="${2:-$DEFAULT_GPU_IDS}"

# Validate NUM_GPUS is a positive integer
if ! [[ "$NUM_GPUS" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: NUM_GPUS must be a positive integer, got: $NUM_GPUS"
    exit 1
fi

# Auto-generate GPU_IDS if not provided
if [[ -z "$GPU_IDS" ]]; then
    GPU_IDS=$(seq -s ',' 0 $((NUM_GPUS - 1)))
fi

# Sanity: supplied GPU_IDS count should match NUM_GPUS
IFS=',' read -ra GPU_ARRAY <<< "$GPU_IDS"
ACTUAL_GPU_COUNT=${#GPU_ARRAY[@]}
if [[ "$ACTUAL_GPU_COUNT" -ne "$NUM_GPUS" ]]; then
    echo "WARNING: NUM_GPUS=$NUM_GPUS but GPU_IDS=\"$GPU_IDS\" has $ACTUAL_GPU_COUNT GPUs."
    echo "         Using $ACTUAL_GPU_COUNT GPUs ($GPU_IDS)."
    NUM_GPUS=$ACTUAL_GPU_COUNT
fi

# Collect extra args after the first two positional params
shift 2 2>/dev/null || true
EXTRA_ARGS="${DEFAULT_EXTRA_ARGS} $*"

# ---- paths & directories ----------------------------------------------------
OUTPUT_DIR="${DEFAULT_OUTPUT_DIR}"
mkdir -p "$OUTPUT_DIR"

LOG_DIR="${SCRIPT_DIR}/logs"
mkdir -p "$LOG_DIR"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RUN_NAME="pretrain_gpu${GPU_IDS//,/_}_${TIMESTAMP}"
LOG_FILE="${LOG_DIR}/${RUN_NAME}.log"
PID_FILE="${LOG_DIR}/${RUN_NAME}.pid"

# ---- environment ------------------------------------------------------------
export CUDA_VISIBLE_DEVICES="$GPU_IDS"
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

# ---- launch -----------------------------------------------------------------
echo "============================================"
echo "Launching pretraining"
echo "  GPUs:        ${GPU_IDS}  (${NUM_GPUS} devices)"
echo "  Log:         ${LOG_FILE}"
echo "  PID file:    ${PID_FILE}"
echo "  Output dir:  ${OUTPUT_DIR}"
echo "============================================"

# Master port, avoid conflicts with other runs
MASTER_PORT=$((29500 + RANDOM % 1000))

# Launch torchrun in a subshell with its own process group (set -m enables job
# control so we get a distinct PGID). This way "stop" can kill the entire group.
set -m
(
    PYTHONUNBUFFERED=1 exec torchrun \
        --nnodes=1 \
        --nproc_per_node="${NUM_GPUS}" \
        --master_port="${MASTER_PORT}" \
        "${TRAIN_SCRIPT}" \
        --world_size "${NUM_GPUS}" \
        --output_dir "${OUTPUT_DIR}" \
        ${EXTRA_ARGS} \
        > "${LOG_FILE}" 2>&1
) &
PID=$!
set +m

# Record PID — torchrun becomes the process group leader via exec, so the
# subshell PID IS torchrun's PID, and we kill by PGID = PID.
echo "${PID}" > "${PID_FILE}"

echo ""
echo "Task launched."
echo "  PID:    ${PID}"
echo "  Log:    ${LOG_FILE}"
echo ""
echo "Stop with:  bash run_pretrain.sh stop ${RUN_NAME}"
echo "        or:  kill -- -${PID}"
