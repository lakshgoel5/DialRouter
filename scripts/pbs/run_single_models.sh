#!/bin/bash
#PBS -N dialrouter-single-models
#PBS -lselect=1:ncpus=12:ngpus=3
#PBS -lwalltime=12:00:00
#PBS -j oe
#PBS -o dialrouter_single_models.out
#
# Evaluate each individual candidate model (fixed-model baselines) across all 3 test sets
# using the exact same Env, user simulator, and Qwen4-35B-A3B judge as DialRouter training.
#
# GPU layout (3 x 80 GB GPUs, same as run_mcts.sh):
#   GPUs 0,1 : Qwen4-35B-A3B (shared Judge + User simulator, TP=2)
#   GPU 2    : Candidate LLM pool (Qwen3 4B+8B+14B, then Llama3 1B+3B+8B)
#
# Submit from the dial_router directory:
#   qsub -q <queue> -P <project> -m bea -M <email> \
#     -v MODELS_DIR=/path/to/models,APPTAINER_DIR=/path/to/apptainer-images \
#     scripts/pbs/run_single_models.sh
#
# Optional qsub -v overrides:
#   NUM_WORKERS=60                        Concurrent eval worker threads
#   RUN_ID_SUFFIX=qwen4                   Suffix for results/single-{model_tag}-{task}-{suffix}
#   ONLY_POOL=qwen3|llama3                Optional: run only one pool
#   ONLY_TASK=jddc|sharegpt|meddg         Optional: run only one task
#   ONLY_MODEL_ID=0|1|2                   Optional: run only one model index in the pool
#   MAX_TEST_CASES=5                      Optional: cap test cases (for smoke testing)

set -euo pipefail

module load Apptainer/1.4.5

# ======================== PATHS (PERSONAL / ENV) ========================
SCRIPT_REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DIAL_ROUTER_DIR="${DIAL_ROUTER_DIR:-${PBS_O_WORKDIR:-${SCRIPT_REPO_DIR}}}"
if [ ! -f "${DIAL_ROUTER_DIR}/src/eval_single_model.py" ]; then
  echo "ERROR: src/eval_single_model.py not found under DIAL_ROUTER_DIR=${DIAL_ROUTER_DIR}"
  echo "Submit from the dial_router directory or pass DIAL_ROUTER_DIR via qsub -v."
  exit 1
fi

PYTHON_BIN="${DIAL_ROUTER_DIR}/.venv/bin/python"
if [ ! -x "${PYTHON_BIN}" ]; then
  echo "ERROR: Python virtualenv not found at ${PYTHON_BIN}"
  exit 1
fi

: "${MODELS_DIR:?Set MODELS_DIR to your local models directory (e.g. via qsub -v MODELS_DIR=...)}"
if [ -n "${APPTAINER_DIR:-}" ]; then
  VLLM_QWEN4_SIF="${VLLM_QWEN4_SIF:-${APPTAINER_DIR}/vllm_qwen4.sif}"
  VLLM_CAND_SIF="${VLLM_CAND_SIF:-${APPTAINER_DIR}/vllm_v0.34.0.sif}"
fi
: "${VLLM_QWEN4_SIF:?Set APPTAINER_DIR or VLLM_QWEN4_SIF (e.g. via qsub -v ...)}"
: "${VLLM_CAND_SIF:?Set APPTAINER_DIR or VLLM_CAND_SIF (e.g. via qsub -v ...)}"

HF_CACHE="${HF_HOME:-$HOME/.cache/huggingface}"

# ======================== EXPERIMENT CONFIG ========================
NUM_WORKERS="${NUM_WORKERS:-60}"
RUN_ID_SUFFIX="${RUN_ID_SUFFIX:-qwen4}"
ONLY_POOL="${ONLY_POOL:-}"
ONLY_TASK="${ONLY_TASK:-}"
ONLY_MODEL_ID="${ONLY_MODEL_ID:-}"
MAX_TEST_CASES="${MAX_TEST_CASES:-}"

if [ -n "${ONLY_TASK}" ]; then
  TASKS=("${ONLY_TASK}")
else
  TASKS=("jddc" "sharegpt" "meddg")
fi

if [ -n "${ONLY_MODEL_ID}" ]; then
  MODEL_IDS=("${ONLY_MODEL_ID}")
else
  MODEL_IDS=(0 1 2)
fi

EXTRA_EVAL_ARGS=()
if [ -n "${MAX_TEST_CASES}" ]; then
  EXTRA_EVAL_ARGS+=(--max_test_cases "${MAX_TEST_CASES}")
fi

QWEN3_TAGS=("qwen3_4b" "qwen3_8b" "qwen3_14b")
LLAMA3_TAGS=("llama3_1b" "llama3_3b" "llama3_8b")

CACHE_ROOT="${TMPDIR:-/tmp}/vllm_single_cache_${PBS_JOBID:-$$}"
VLLM_LOG_DIR="${DIAL_ROUTER_DIR}/logs/vllm_single_${PBS_JOBID:-$$}"
mkdir -p "${CACHE_ROOT}/vllm" "${CACHE_ROOT}/triton" "${VLLM_LOG_DIR}"

# ======================== MODEL PATHS & URLS ========================
export PYTHONUNBUFFERED=1

export EVAL_MODEL="${MODELS_DIR}/Qwen4-35B-A3B"
export EVAL_BASE_URL="http://127.0.0.1:8000/v1"
export USER_BASE_URL="http://127.0.0.1:8000/v1"

export QWEN3_4B_MODEL="${MODELS_DIR}/Qwen3-4B"
export QWEN3_8B_MODEL="${MODELS_DIR}/Qwen3-8B"
export QWEN3_14B_MODEL="${MODELS_DIR}/Qwen3-14B"
export QWEN3_4B_BASE_URL="http://127.0.0.1:8002/v1"
export QWEN3_8B_BASE_URL="http://127.0.0.1:8003/v1"
export QWEN3_14B_BASE_URL="http://127.0.0.1:8004/v1"

export LLAMA3_1B_MODEL="${MODELS_DIR}/Llama-3.2-1B-Instruct"
export LLAMA3_3B_MODEL="${MODELS_DIR}/Llama-3.2-3B-Instruct"
export LLAMA3_8B_MODEL="${MODELS_DIR}/Llama-3.1-8B-Instruct"
export LLAMA3_1B_BASE_URL="http://127.0.0.1:8005/v1"
export LLAMA3_3B_BASE_URL="http://127.0.0.1:8006/v1"
export LLAMA3_8B_BASE_URL="http://127.0.0.1:8007/v1"

# ======================== PROCESS MANAGEMENT ========================
JUDGE_PID=""
CAND_PIDS=()

stop_candidates() {
  if [ ${#CAND_PIDS[@]} -gt 0 ]; then
    echo "[$(date)] Stopping candidate vLLM servers: ${CAND_PIDS[*]}"
    for pid in "${CAND_PIDS[@]}"; do
      kill "$pid" 2>/dev/null || true
    done
    local waited=0
    while [ "$waited" -lt 20 ]; do
      local alive=0
      for pid in "${CAND_PIDS[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
          alive=1
        fi
      done
      [ "$alive" -eq 0 ] && break
      sleep 2
      waited=$((waited + 2))
    done
    for pid in "${CAND_PIDS[@]}"; do
      kill -9 "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
    done
    CAND_PIDS=()
    sleep 5
  fi
}

model_tag_for() {
  local pool="$1"
  local mid="$2"
  if [ "${pool}" = "qwen3" ]; then
    echo "${QWEN3_TAGS[$mid]}"
  else
    echo "${LLAMA3_TAGS[$mid]}"
  fi
}

pool_has_pending() {
  local pool="$1"
  if [ -n "${ONLY_POOL}" ] && [ "${ONLY_POOL}" != "${pool}" ]; then
    return 1
  fi
  for mid in "${MODEL_IDS[@]}"; do
    local tag
    tag=$(model_tag_for "${pool}" "${mid}")
    for task in "${TASKS[@]}"; do
      local run_id="single-${tag}-${task}-${RUN_ID_SUFFIX}"
      if [ ! -f "results/${run_id}/summary.done" ]; then
        return 0
      fi
    done
  done
  return 1
}

cleanup() {
  echo "[$(date)] Cleaning up all vLLM servers..."
  stop_candidates
  if [ -n "${JUDGE_PID}" ]; then
    kill "${JUDGE_PID}" 2>/dev/null || true
    wait "${JUDGE_PID}" 2>/dev/null || true
  fi
  rm -rf "${CACHE_ROOT}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

wait_for_server() {
  local name="$1"
  local port="$2"
  local pid="$3"
  local log_file="$4"
  local max_wait="${5:-1800}"
  local elapsed=0

  echo "[$(date)] Waiting for ${name} on port ${port} (pid=${pid})..."
  while ! curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "ERROR: ${name} exited unexpectedly! Last 40 lines of ${log_file}:"
      tail -n 40 "${log_file}" || true
      exit 1
    fi
    if [ "$elapsed" -ge "$max_wait" ]; then
      echo "ERROR: Timed out waiting for ${name} after ${max_wait}s. Tail of ${log_file}:"
      tail -n 40 "${log_file}" || true
      exit 1
    fi
    sleep 5
    elapsed=$((elapsed + 5))
  done
  echo "[$(date)] ${name} is READY on port ${port} (${elapsed}s)."
}

start_vllm() {
  local sif="$1"
  local gpus="$2"
  local log_file="$3"
  local rust_fe="$4"
  shift 4
  local extra_env=()
  if [ "${rust_fe}" = "1" ]; then
    extra_env+=(--env VLLM_USE_RUST_FRONTEND=1)
  fi
  CUDA_VISIBLE_DEVICES="${gpus}" apptainer exec --nv \
    --bind "${MODELS_DIR}:${MODELS_DIR}:ro" \
    --bind "${HF_CACHE}:/root/.cache/huggingface" \
    --bind "${CACHE_ROOT}:${CACHE_ROOT}" \
    --env HF_HOME=/root/.cache/huggingface \
    --env VLLM_CACHE_ROOT="${CACHE_ROOT}/vllm" \
    --env TRITON_CACHE_DIR="${CACHE_ROOT}/triton" \
    --env VLLM_ENGINE_READY_TIMEOUT_S=1800 \
    ${extra_env[@]+"${extra_env[@]}"} \
    "${sif}" \
    vllm serve "$@" >"${log_file}" 2>&1 &
}

# ======================== 0. RESOLVE ALLOCATED GPUS ========================
cd "${DIAL_ROUTER_DIR}"
echo "[$(date)] Job running on $(hostname) | PBS CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=',' read -ra GPU_ARR <<< "${CUDA_VISIBLE_DEVICES}"
else
  GPU_ARR=(0 1 2)
fi
if [ "${#GPU_ARR[@]}" -lt 3 ]; then
  echo "ERROR: Expected 3 allocated GPUs, got: ${GPU_ARR[*]}"
  exit 1
fi
JUDGE_GPUS="${GPU_ARR[0]},${GPU_ARR[1]}"
CAND_GPU="${GPU_ARR[2]}"
echo "[$(date)] GPU mapping -> Judge/User: ${JUDGE_GPUS} | Candidates: ${CAND_GPU}"

if ! pool_has_pending "qwen3" && ! pool_has_pending "llama3"; then
  echo "[$(date)] All selected single-model evaluations are already complete; nothing to do."
  exit 0
fi

# ======================== 1. START SHARED JUDGE + USER ========================
JUDGE_LOG="${VLLM_LOG_DIR}/qwen4_judge.log"
start_vllm "${VLLM_QWEN4_SIF}" "${JUDGE_GPUS}" "${JUDGE_LOG}" 1 \
  "${EVAL_MODEL}" \
  --host 127.0.0.1 \
  --port 8000 \
  --dtype bfloat16 \
  --trust-remote-code \
  --tensor-parallel-size 2 \
  --gpu-memory-utilization 0.90 \
  --max-model-len 16384 \
  --enable-prefix-caching \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'

JUDGE_PID=$!
wait_for_server "Qwen4-35B-A3B (judge+user)" 8000 "${JUDGE_PID}" "${JUDGE_LOG}" 1800

# ======================== 2. PHASE 1: QWEN3 POOL ========================
CUDAGRAPH_CFG='{"cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32]}'

if pool_has_pending "qwen3"; then
  echo "[$(date)] === Starting Qwen3 candidate pool on GPU ${CAND_GPU} ==="

  Q4_LOG="${VLLM_LOG_DIR}/qwen3_4b.log"
  start_vllm "${VLLM_CAND_SIF}" "${CAND_GPU}" "${Q4_LOG}" 0 "${QWEN3_4B_MODEL}" \
    --host 127.0.0.1 --port 8002 --dtype bfloat16 --trust-remote-code \
    --gpu-memory-utilization 0.18 --kv-cache-memory-bytes 3G --max-model-len 12288 \
    --compilation-config "${CUDAGRAPH_CFG}" \
    --enable-prefix-caching --default-chat-template-kwargs '{"enable_thinking": false}'
  CAND_PIDS+=($!)
  wait_for_server "Qwen3-4B" 8002 "${CAND_PIDS[-1]}" "${Q4_LOG}"

  Q8_LOG="${VLLM_LOG_DIR}/qwen3_8b.log"
  start_vllm "${VLLM_CAND_SIF}" "${CAND_GPU}" "${Q8_LOG}" 0 "${QWEN3_8B_MODEL}" \
    --host 127.0.0.1 --port 8003 --dtype bfloat16 --trust-remote-code \
    --gpu-memory-utilization 0.28 --kv-cache-memory-bytes 4G --max-model-len 12288 \
    --compilation-config "${CUDAGRAPH_CFG}" \
    --enable-prefix-caching --default-chat-template-kwargs '{"enable_thinking": false}'
  CAND_PIDS+=($!)
  wait_for_server "Qwen3-8B" 8003 "${CAND_PIDS[-1]}" "${Q8_LOG}"

  Q14_LOG="${VLLM_LOG_DIR}/qwen3_14b.log"
  start_vllm "${VLLM_CAND_SIF}" "${CAND_GPU}" "${Q14_LOG}" 0 "${QWEN3_14B_MODEL}" \
    --host 127.0.0.1 --port 8004 --dtype bfloat16 --trust-remote-code \
    --gpu-memory-utilization 0.40 --kv-cache-memory-bytes 5G --max-model-len 12288 \
    --compilation-config "${CUDAGRAPH_CFG}" \
    --enable-prefix-caching --default-chat-template-kwargs '{"enable_thinking": false}'
  CAND_PIDS+=($!)
  wait_for_server "Qwen3-14B" 8004 "${CAND_PIDS[-1]}" "${Q14_LOG}"

  for MID in "${MODEL_IDS[@]}"; do
    TAG="${QWEN3_TAGS[$MID]}"
    for TASK in "${TASKS[@]}"; do
      RUN_ID="single-${TAG}-${TASK}-${RUN_ID_SUFFIX}"
      if [ -f "results/${RUN_ID}/summary.done" ]; then
        echo "[$(date)] >>> Skipping completed run: ${RUN_ID}"
        continue
      fi
      echo "[$(date)] >>> Evaluating single model: pool=qwen3, model_id=${MID} (${TAG}), task=${TASK}, run_id=${RUN_ID}"
      "${PYTHON_BIN}" src/eval_single_model.py \
        --system_set qwen3 \
        --model_id "${MID}" \
        --task "${TASK}" \
        --eval_model "${EVAL_MODEL}" \
        --eval_reasoning_effort low \
        --eval_max_tokens 4096 \
        --user_reasoning_effort low \
        --user_max_tokens 4096 \
        --run_id "${RUN_ID}" \
        --num_workers "${NUM_WORKERS}" \
        ${EXTRA_EVAL_ARGS[@]+"${EXTRA_EVAL_ARGS[@]}"}
    done
  done

  stop_candidates
else
  echo "[$(date)] === All selected qwen3 single-model runs already complete; skipping Qwen3 pool ==="
fi

# ======================== 3. PHASE 2: LLAMA3 POOL ========================
if pool_has_pending "llama3"; then
  echo "[$(date)] === Starting Llama3 candidate pool on GPU ${CAND_GPU} ==="

  L1_LOG="${VLLM_LOG_DIR}/llama3_1b.log"
  start_vllm "${VLLM_CAND_SIF}" "${CAND_GPU}" "${L1_LOG}" 0 "${LLAMA3_1B_MODEL}" \
    --host 127.0.0.1 --port 8005 --dtype bfloat16 \
    --gpu-memory-utilization 0.15 --kv-cache-memory-bytes 6G --max-model-len 12288 \
    --compilation-config "${CUDAGRAPH_CFG}" \
    --enable-prefix-caching
  CAND_PIDS+=($!)
  wait_for_server "Llama-3.2-1B" 8005 "${CAND_PIDS[-1]}" "${L1_LOG}"

  L3_LOG="${VLLM_LOG_DIR}/llama3_3b.log"
  start_vllm "${VLLM_CAND_SIF}" "${CAND_GPU}" "${L3_LOG}" 0 "${LLAMA3_3B_MODEL}" \
    --host 127.0.0.1 --port 8006 --dtype bfloat16 \
    --gpu-memory-utilization 0.25 --kv-cache-memory-bytes 8G --max-model-len 12288 \
    --compilation-config "${CUDAGRAPH_CFG}" \
    --enable-prefix-caching
  CAND_PIDS+=($!)
  wait_for_server "Llama-3.2-3B" 8006 "${CAND_PIDS[-1]}" "${L3_LOG}"

  L8_LOG="${VLLM_LOG_DIR}/llama3_8b.log"
  start_vllm "${VLLM_CAND_SIF}" "${CAND_GPU}" "${L8_LOG}" 0 "${LLAMA3_8B_MODEL}" \
    --host 127.0.0.1 --port 8007 --dtype bfloat16 \
    --gpu-memory-utilization 0.40 --kv-cache-memory-bytes 12G --max-model-len 12288 \
    --compilation-config "${CUDAGRAPH_CFG}" \
    --enable-prefix-caching
  CAND_PIDS+=($!)
  wait_for_server "Llama-3.1-8B" 8007 "${CAND_PIDS[-1]}" "${L8_LOG}"

  for MID in "${MODEL_IDS[@]}"; do
    TAG="${LLAMA3_TAGS[$MID]}"
    for TASK in "${TASKS[@]}"; do
      RUN_ID="single-${TAG}-${TASK}-${RUN_ID_SUFFIX}"
      if [ -f "results/${RUN_ID}/summary.done" ]; then
        echo "[$(date)] >>> Skipping completed run: ${RUN_ID}"
        continue
      fi
      echo "[$(date)] >>> Evaluating single model: pool=llama3, model_id=${MID} (${TAG}), task=${TASK}, run_id=${RUN_ID}"
      "${PYTHON_BIN}" src/eval_single_model.py \
        --system_set llama3 \
        --model_id "${MID}" \
        --task "${TASK}" \
        --eval_model "${EVAL_MODEL}" \
        --eval_reasoning_effort low \
        --eval_max_tokens 4096 \
        --user_reasoning_effort low \
        --user_max_tokens 4096 \
        --run_id "${RUN_ID}" \
        --num_workers "${NUM_WORKERS}" \
        ${EXTRA_EVAL_ARGS[@]+"${EXTRA_EVAL_ARGS[@]}"}
    done
  done

  stop_candidates
else
  echo "[$(date)] === All selected llama3 single-model runs already complete; skipping Llama3 pool ==="
fi

# ======================== 4. PRINT SUMMARY ========================
echo "[$(date)] === Single-Model Evaluation Summary ==="
for pool in qwen3 llama3; do
  if [ -n "${ONLY_POOL}" ] && [ "${ONLY_POOL}" != "${pool}" ]; then
    continue
  fi
  for MID in "${MODEL_IDS[@]}"; do
    TAG=$(model_tag_for "${pool}" "${MID}")
    for TASK in "${TASKS[@]}"; do
      RUN_ID="single-${TAG}-${TASK}-${RUN_ID_SUFFIX}"
      if [ -f "results/${RUN_ID}/summary.done" ]; then
        cat "results/${RUN_ID}/summary.done"
      fi
    done
  done
done

echo "[$(date)] All selected single-model evaluations completed successfully!"
