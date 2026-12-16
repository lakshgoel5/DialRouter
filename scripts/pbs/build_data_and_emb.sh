#!/bin/bash
#PBS -N dialrouter-build-data
#PBS -lselect=1:ncpus=4:ngpus=1
#PBS -lwalltime=04:00:00
#PBS -j oe
#PBS -o dialrouter_build_data.out
#
# Construct supervised training data and BGE-M3 retrieval embeddings from
# completed MCTS runs (Phase 2 of baselines/dial_router/README.md).
#
# Submit from the dial_router directory with your cluster flags and model path:
#   qsub -q <queue> -P <project> -m bea -M <email> \
#     -v MODELS_DIR=/path/to/models \
#     scripts/pbs/build_data_and_emb.sh
#
# Optional qsub -v overrides:
#   BGE_M3_MODEL=/path/to/bge-m3   Explicit path or HF repo ID (default: auto-detect
#                                  ${MODELS_DIR}/bge-m3 or fall back to BAAI/bge-m3)
#   HF_HOME=/path/to/hf_cache      HuggingFace cache directory
#   RUN_ID_SUFFIX=qwen4            Suffix for results/{pool}-{task}-{suffix}

set -euo pipefail

# ======================== PATHS (PERSONAL / ENV) ========================
SCRIPT_REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DIAL_ROUTER_DIR="${DIAL_ROUTER_DIR:-${PBS_O_WORKDIR:-${SCRIPT_REPO_DIR}}}"
if [ ! -f "${DIAL_ROUTER_DIR}/src/build_search_data.py" ] || [ ! -f "${DIAL_ROUTER_DIR}/src/build_emb.py" ]; then
  echo "ERROR: src/build_search_data.py or src/build_emb.py not found under DIAL_ROUTER_DIR=${DIAL_ROUTER_DIR}"
  echo "Submit from the dial_router directory or pass DIAL_ROUTER_DIR via qsub -v."
  exit 1
fi

PYTHON_BIN="${DIAL_ROUTER_DIR}/.venv/bin/python"
if [ ! -x "${PYTHON_BIN}" ]; then
  echo "ERROR: Python virtualenv not found at ${PYTHON_BIN}"
  exit 1
fi

export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

# Resolve BGE-M3 model path (local directory preferred for offline compute nodes)
if [ -n "${BGE_M3_MODEL:-}" ]; then
  :
elif [ -n "${MODELS_DIR:-}" ] && [ -d "${MODELS_DIR}/bge-m3" ]; then
  BGE_M3_MODEL="${MODELS_DIR}/bge-m3"
elif [ -n "${MODELS_DIR:-}" ] && [ -d "${MODELS_DIR}/BAAI/bge-m3" ]; then
  BGE_M3_MODEL="${MODELS_DIR}/BAAI/bge-m3"
else
  BGE_M3_MODEL="BAAI/bge-m3"
fi
export BGE_M3_MODEL

# ======================== EXPERIMENT CONFIG ========================
POOLS=("qwen3" "llama3")
TASKS=("jddc" "sharegpt" "meddg")
RUN_ID_SUFFIX="${RUN_ID_SUFFIX:-qwen4}"

# ======================== ENVIRONMENT INFO ========================
cd "${DIAL_ROUTER_DIR}"
echo "[$(date)] Job running on $(hostname) | PBS CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
echo "[$(date)] DIAL_ROUTER_DIR=${DIAL_ROUTER_DIR}"
echo "[$(date)] BGE_M3_MODEL=${BGE_M3_MODEL} | HF_HOME=${HF_HOME}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

if [[ "${BGE_M3_MODEL}" == /* ]] && [ ! -d "${BGE_M3_MODEL}" ]; then
  echo "ERROR: Local BGE_M3_MODEL directory not found: ${BGE_M3_MODEL}"
  exit 1
fi

# ======================== BUILD DATA & EMBEDDINGS ========================
for POOL in "${POOLS[@]}"; do
  for TASK in "${TASKS[@]}"; do
    RUN_ID="${POOL}-${TASK}-${RUN_ID_SUFFIX}"
    if [ ! -d "results/${RUN_ID}/mcts" ] || [ ! -d "results/${RUN_ID}/train" ]; then
      echo "ERROR: Expected MCTS outputs not found under results/${RUN_ID}/"
      exit 1
    fi

    echo "[$(date)] === [${POOL}/${TASK}] Step 1/2: build_search_data.py (run_id=${RUN_ID}) ==="
    "${PYTHON_BIN}" src/build_search_data.py \
      --task "${TASK}" \
      --system_set "${POOL}" \
      --run_id "${RUN_ID}"

    echo "[$(date)] === [${POOL}/${TASK}] Step 2/2: build_emb.py ==="
    "${PYTHON_BIN}" src/build_emb.py \
      --task "${TASK}" \
      --system_set "${POOL}" \
      --emb_model "${BGE_M3_MODEL}"
  done
done

# ======================== VERIFY OUTPUTS ========================
echo "[$(date)] === Verifying generated training data and embeddings ==="
for POOL in "${POOLS[@]}"; do
  for TASK in "${TASKS[@]}"; do
    ls -lh "data/${POOL}/${TASK}_train.json" "data/${POOL}/emb/${TASK}_train_emb.pkl"
  done
done

echo "[$(date)] All 6 training datasets and retrieval embeddings built successfully!"
