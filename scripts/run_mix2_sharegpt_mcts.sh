#!/usr/bin/env bash
# 3-GPU single-node runner for 2-model (Llama-3.2-1B + Qwen3-4B) cost-aware ShareGPT MCTS
# using Qwen3-32B (dense standard attention, thinking OFF, VLLM_BATCH_INVARIANT=1 on ALL 3 servers).
#
# GPU layout (3 x A100-80GB):
#   GPUs 0,1 : Qwen3-32B (Judge + User Simulator, TP=2, port 8000, VLLM_BATCH_INVARIANT=1)
#   GPU 2    : Llama-3.2-1B-Instruct (port 8005) + Qwen3-4B (port 8002), both VLLM_BATCH_INVARIANT=1
#
# Usage (from baselines/dial_router/):
#   export MODELS_DIR=/flash/cse/phd/csz268029/models
#   export APPTAINER_DIR=/path/to/apptainer-images
#   nohup bash scripts/run_mix2_sharegpt_mcts.sh > logs/mix2_sharegpt_mcts.log 2>&1 &
#
# Optional env overrides:
#   LAMBDAS="-0.001 -0.005 -0.015"     Space-separated lambda1 values to sweep
#   PILOT_CASES=50                     Fast pilot size across all lambdas first (0 to skip pilot)
#   FULL_CASES=750                     Full ShareGPT train size (auto-resumes from pilot!)
#   SKIP_FULL=0                        Set to 1 to stop after pilot sweep
#   NUM_WORKERS=40                     Concurrent MCTS worker threads
#   ATTENTION_BACKEND=""               Optional: e.g. TRITON_ATTN if FLASH_ATTN errors with batch invariance
#   JUDGE_BATCH_INVARIANT=1            1 for Qwen3-32B (standard attention); set 0 for GDN_ATTN models (Qwen4/Qwen3-Next)
#   CAND_BATCH_INVARIANT=1             1 for Llama3-1B + Qwen3-4B (standard attention, fully supported)
#   RUN_TAG="qwen3_32b_det"            Tag included in run_id: mix2-sharegpt-{RUN_TAG}-l{tag}
#   BUILD_AND_AUDIT=1                  Run build_search_data.py + build_emb.py + audit_trainability.py after each full run

set -euo pipefail

# Load Apptainer module if available on cluster
if command -v module >/dev/null 2>&1; then
  module load Apptainer/1.4.5 2>/dev/null || true
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DIAL_ROUTER_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${DIAL_ROUTER_DIR}"

PYTHON_BIN="${DIAL_ROUTER_DIR}/.venv/bin/python"
if [ ! -x "${PYTHON_BIN}" ]; then
  echo "ERROR: Python virtualenv not found at ${PYTHON_BIN}"
  exit 1
fi

: "${MODELS_DIR:?Set MODELS_DIR to your local models directory}"
if [ -n "${APPTAINER_DIR:-}" ]; then
  VLLM_CAND_SIF="${VLLM_CAND_SIF:-${APPTAINER_DIR}/vllm_v0.34.0.sif}"
  VLLM_JUDGE_SIF="${VLLM_JUDGE_SIF:-${VLLM_CAND_SIF}}"
fi
: "${VLLM_CAND_SIF:?Set APPTAINER_DIR or VLLM_CAND_SIF}"
VLLM_JUDGE_SIF="${VLLM_JUDGE_SIF:-${VLLM_CAND_SIF}}"

HF_CACHE="${HF_HOME:-$HOME/.cache/huggingface}"
export TIKTOKEN_CACHE_DIR="${TIKTOKEN_CACHE_DIR:-${DIAL_ROUTER_DIR}/models/tiktoken_cache}"
export PYTHONUNBUFFERED=1

# ======================== EXPERIMENT CONFIG ========================
LAMBDAS="${LAMBDAS:--0.001 -0.005 -0.015}"
PILOT_CASES="${PILOT_CASES:-50}"
FULL_CASES="${FULL_CASES:-750}"
SKIP_FULL="${SKIP_FULL:-0}"
NUM_WORKERS="${NUM_WORKERS:-40}"
ATTENTION_BACKEND="${ATTENTION_BACKEND:-}"
JUDGE_BATCH_INVARIANT="${JUDGE_BATCH_INVARIANT:-1}"
CAND_BATCH_INVARIANT="${CAND_BATCH_INVARIANT:-1}"
JUDGE_RUST_FE="${JUDGE_RUST_FE:-0}"
RUN_TAG="${RUN_TAG:-qwen3_32b_det}"
BUILD_AND_AUDIT="${BUILD_AND_AUDIT:-1}"

JOB_TAG="${PBS_JOBID:-$$}"
CACHE_ROOT="${TMPDIR:-/tmp}/vllm_mix2_cache_${JOB_TAG}"
VLLM_LOG_DIR="${DIAL_ROUTER_DIR}/logs/vllm_mix2_${JOB_TAG}"
mkdir -p "${CACHE_ROOT}/vllm" "${CACHE_ROOT}/triton" "${VLLM_LOG_DIR}" logs results

# ======================== MODEL PATHS & URLS ========================
export EVAL_MODEL="${EVAL_MODEL:-${MODELS_DIR}/Qwen3-32B}"
export EVAL_BASE_URL="http://127.0.0.1:8000/v1"
export USER_BASE_URL="http://127.0.0.1:8000/v1"

export LLAMA3_1B_MODEL="${MODELS_DIR}/Llama-3.2-1B-Instruct"
export QWEN3_4B_MODEL="${MODELS_DIR}/Qwen3-4B"
export LLAMA3_1B_BASE_URL="http://127.0.0.1:8005/v1"
export QWEN3_4B_BASE_URL="http://127.0.0.1:8002/v1"

# ======================== GPU RESOLUTION ========================
echo "[$(date)] Running on $(hostname) | CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=',' read -ra GPU_ARR <<< "${CUDA_VISIBLE_DEVICES}"
else
  GPU_ARR=(0 1 2)
fi
if [ "${#GPU_ARR[@]}" -lt 3 ]; then
  echo "ERROR: Expected 3 GPUs, got: ${GPU_ARR[*]}"
  exit 1
fi
JUDGE_GPUS="${GPU_ARR[0]},${GPU_ARR[1]}"
CAND_GPU="${GPU_ARR[2]}"
echo "[$(date)] GPU mapping -> Judge/User (${EVAL_MODEL}): ${JUDGE_GPUS} | Candidates (Llama3-1B + Qwen3-4B): ${CAND_GPU}"

# ======================== SERVER LIFECYCLE ========================
SERVER_PIDS=()

cleanup() {
  echo "[$(date)] Shutting down vLLM servers: ${SERVER_PIDS[*]:-none}"
  for pid in "${SERVER_PIDS[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
  sleep 3
  for pid in "${SERVER_PIDS[@]:-}"; do
    kill -9 "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  done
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
      echo "ERROR: ${name} exited unexpectedly! Last 50 lines of ${log_file}:"
      tail -n 50 "${log_file}" || true
      exit 1
    fi
    if [ "$elapsed" -ge "$max_wait" ]; then
      echo "ERROR: Timed out waiting for ${name} after ${max_wait}s. Tail of ${log_file}:"
      tail -n 50 "${log_file}" || true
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
  local batch_inv="$5"
  shift 5
  local extra_env=()
  if [ "${batch_inv}" = "1" ]; then
    extra_env+=(--env VLLM_BATCH_INVARIANT=1)
  fi
  if [ "${rust_fe}" = "1" ]; then
    extra_env+=(--env VLLM_USE_RUST_FRONTEND=1)
  fi
  local extra_args=()
  if [ -n "${ATTENTION_BACKEND}" ] && [ "${batch_inv}" = "1" ]; then
    extra_args+=(--attention-config.backend "${ATTENTION_BACKEND}")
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
    vllm serve "$@" ${extra_args[@]+"${extra_args[@]}"} >"${log_file}" 2>&1 &
}

# ======================== 1. START VLLM SERVERS ========================
# Qwen3-32B uses pure standard Transformer attention -> 100% supports VLLM_BATCH_INVARIANT=1!
JUDGE_LOG="${VLLM_LOG_DIR}/judge.log"
start_vllm "${VLLM_JUDGE_SIF}" "${JUDGE_GPUS}" "${JUDGE_LOG}" "${JUDGE_RUST_FE}" "${JUDGE_BATCH_INVARIANT}" \
  "${EVAL_MODEL}" \
  --host 127.0.0.1 \
  --port 8000 \
  --dtype bfloat16 \
  --trust-remote-code \
  --tensor-parallel-size 2 \
  --gpu-memory-utilization 0.90 \
  --max-model-len 16384 \
  --enable-prefix-caching \
  --default-chat-template-kwargs '{"enable_thinking": false}'
SERVER_PIDS+=($!)
wait_for_server "Judge+User ($(basename "${EVAL_MODEL}"), batch_inv=${JUDGE_BATCH_INVARIANT}, non-thinking)" 8000 "${SERVER_PIDS[-1]}" "${JUDGE_LOG}" 1800

CUDAGRAPH_CFG='{"cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32]}'

L1_LOG="${VLLM_LOG_DIR}/llama3_1b.log"
start_vllm "${VLLM_CAND_SIF}" "${CAND_GPU}" "${L1_LOG}" 0 "${CAND_BATCH_INVARIANT}" \
  "${LLAMA3_1B_MODEL}" \
  --host 127.0.0.1 --port 8005 --dtype bfloat16 \
  --gpu-memory-utilization 0.25 --kv-cache-memory-bytes 12G --max-model-len 12288 \
  --compilation-config "${CUDAGRAPH_CFG}" \
  --enable-prefix-caching
SERVER_PIDS+=($!)
wait_for_server "Llama-3.2-1B-Instruct (batch_inv=${CAND_BATCH_INVARIANT})" 8005 "${SERVER_PIDS[-1]}" "${L1_LOG}"

Q4_LOG="${VLLM_LOG_DIR}/qwen3_4b.log"
start_vllm "${VLLM_CAND_SIF}" "${CAND_GPU}" "${Q4_LOG}" 0 "${CAND_BATCH_INVARIANT}" \
  "${QWEN3_4B_MODEL}" \
  --host 127.0.0.1 --port 8002 --dtype bfloat16 --trust-remote-code \
  --gpu-memory-utilization 0.45 --kv-cache-memory-bytes 20G --max-model-len 12288 \
  --compilation-config "${CUDAGRAPH_CFG}" \
  --enable-prefix-caching \
  --default-chat-template-kwargs '{"enable_thinking": false}'
SERVER_PIDS+=($!)
wait_for_server "Qwen3-4B (batch_inv=${CAND_BATCH_INVARIANT})" 8002 "${SERVER_PIDS[-1]}" "${Q4_LOG}"

# ======================== 2. VERIFY BATCH INVARIANCE ========================
echo "[$(date)] === Verifying VLLM_BATCH_INVARIANT=1 (solo vs 16-way concurrent batch) ==="
"${PYTHON_BIN}" - <<'PYEOF'
import os
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI

checks = [
    ("Judge+User",    os.environ["EVAL_BASE_URL"], os.environ["EVAL_MODEL"], {"chat_template_kwargs": {"enable_thinking": False}}),
    ("Qwen3-4B",      os.environ["QWEN3_4B_BASE_URL"], os.environ["QWEN3_4B_MODEL"], {"chat_template_kwargs": {"enable_thinking": False}}),
    ("Llama-3.2-1B",  os.environ["LLAMA3_1B_BASE_URL"], os.environ["LLAMA3_1B_MODEL"], None),
]
target_prompt = "List 5 concise steps to debug a memory leak in a Python web server."

for name, url, model, extra in checks:
    client = OpenAI(base_url=url, api_key="EMPTY")
    def call(prompt):
        kw = dict(model=model, messages=[{"role": "user", "content": prompt}], max_tokens=160, temperature=0.0)
        if extra:
            kw["extra_body"] = extra
        return client.chat.completions.create(**kw).choices[0].message.content.strip()

    solo = call(target_prompt)
    prompts = [target_prompt if i % 4 == 0 else f"Briefly explain topic #{i}: sorting algorithm complexity." for i in range(16)]
    with ThreadPoolExecutor(max_workers=16) as ex:
        outs = list(ex.map(call, prompts))
    matches = [outs[i] == solo for i in range(0, 16, 4)]
    print(f"  [{name:<14}] solo vs 4 concurrent copies in 16-batch: {sum(matches)}/4 EXACT matches (len={len(solo)} chars)")
    if not all(matches):
        print(f"    WARNING: batch drift detected on {name}! Consider ATTENTION_BACKEND=TRITON_ATTN.")
PYEOF

# ======================== HELPER TO RUN & SUMMARIZE ONE LAMBDA ========================
lambda_slug() {
  # e.g. -0.005 -> m0p005
  printf '%s' "$1" | sed 's/-/m/g; s/\./p/g'
}

summarize_mcts_run() {
  local run_id="$1"
  local lam="$2"
  PYTHONPATH="${DIAL_ROUTER_DIR}/src" "${PYTHON_BIN}" - "${run_id}" "${lam}" <<'PYEOF'
import glob, json, os, pickle, sys, numpy as np
run_id, lam = sys.argv[1], sys.argv[2]
mcts_files = sorted(glob.glob(f"results/{run_id}/mcts/*.pkl"))
dataset = [json.loads(l) for l in open("data/sharegpt_train.jsonl") if l.strip()]
srs, ats, acts_all, margins, q_all = [], [], [], [], []
for mp in mcts_files:
    cid = int(os.path.basename(mp).split(".")[0])
    tp = f"results/{run_id}/train/{cid}.json"
    if not os.path.exists(tp):
        continue
    conv = json.load(open(tp))
    mcts = pickle.load(open(mp, "rb"))
    acts = [t["model_id"] for t in conv[:-1]]
    acts_all.extend(acts)
    ats.append(len(acts))
    srs.append(conv[-2]["reward"] / len(dataset[cid]["checklist"]))
    for t in range(len(acts)):
        k = "" if t == 0 else "__".join(str(x) for x in acts[:t])
        q = [mcts["Q"][k][0], mcts["Q"][k][1]]
        q_all.append(q)
        margins.append(abs(q[1] - q[0]))
if not srs:
    print(f"  [{run_id}] No completed cases yet.")
    sys.exit(0)
q_all = np.array(q_all); margins = np.array(margins); acts_all = np.array(acts_all)
print(
    f"  [SUMMARY lam={lam:<7} | {run_id}] n_cases={len(srs):3d} | "
    f"SR={np.mean(srs)*100:5.2f}% | AT={np.mean(ats):.2f} | "
    f"Actions [1B/4B]=[{(acts_all==0).mean()*100:4.1f}%/{(acts_all==1).mean()*100:4.1f}%] | "
    f"MeanQ=[{q_all[:,0].mean():.3f},{q_all[:,1].mean():.3f}] | "
    f"exact_tie={(margins<1e-6).mean()*100:4.1f}%, m<0.05={(margins<0.05).mean()*100:4.1f}%, m>=0.25={(margins>=0.25).mean()*100:4.1f}%"
)
PYEOF
}

run_mcts_for_lambda() {
  local lam="$1"
  local max_cases="$2"
  local slug
  slug="$(lambda_slug "${lam}")"
  local run_id="mix2-sharegpt-${RUN_TAG}-l${slug}"
  echo "[$(date)] >>> Running MCTS: run_id=${run_id} | lambda1=${lam} | max_cases=${max_cases} | workers=${NUM_WORKERS}"
  "${PYTHON_BIN}" src/run_mcts.py \
    --system_set mix2 \
    --task sharegpt \
    --split train \
    --eval_model "${EVAL_MODEL}" \
    --eval_reasoning_effort off \
    --user_reasoning_effort off \
    --eval_max_tokens 2048 \
    --user_max_tokens 2048 \
    --lambda1 "${lam}" \
    --max_cases "${max_cases}" \
    --num_workers "${NUM_WORKERS}" \
    --run_id "${run_id}"
  summarize_mcts_run "${run_id}" "${lam}"
}

# ======================== 3. STEP A: FAST PILOT SWEEP ACROSS ALL LAMBDAS ========================
if [ "${PILOT_CASES}" -gt 0 ]; then
  echo ""
  echo "[$(date)] === PHASE 1: Pilot Sweep (${PILOT_CASES} ShareGPT train cases per lambda) ==="
  for LAM in ${LAMBDAS}; do
    run_mcts_for_lambda "${LAM}" "${PILOT_CASES}"
  done
  echo "[$(date)] === PHASE 1 PILOT COMPARISON ==="
  for LAM in ${LAMBDAS}; do
    summarize_mcts_run "mix2-sharegpt-${RUN_TAG}-l$(lambda_slug "${LAM}")" "${LAM}"
  done
fi

# ======================== 4. STEP B: FULL TRAIN MCTS (AUTO-RESUMES FROM PILOT) ========================
if [ "${SKIP_FULL}" != "1" ]; then
  echo ""
  echo "[$(date)] === PHASE 2: Full ShareGPT Train MCTS (${FULL_CASES} cases per lambda, auto-resuming) ==="
  for LAM in ${LAMBDAS}; do
    run_mcts_for_lambda "${LAM}" "${FULL_CASES}"
    if [ "${BUILD_AND_AUDIT}" = "1" ]; then
      SLUG="$(lambda_slug "${LAM}")"
      RUN_ID="mix2-sharegpt-${RUN_TAG}-l${SLUG}"
      SYS_SET="mix2_${RUN_TAG}_l${SLUG}"
      echo "[$(date)] >>> Building search data & running trainability audit for ${RUN_ID} -> data/${SYS_SET}/"
      "${PYTHON_BIN}" src/build_search_data.py --run_id "${RUN_ID}" --system_set "${SYS_SET}" --task sharegpt
      if [ -d "${DIAL_ROUTER_DIR}/models/BAII--bge-m3" ]; then
        CUDA_VISIBLE_DEVICES="${CAND_GPU}" "${PYTHON_BIN}" src/build_emb.py \
          --system_set "${SYS_SET}" --task sharegpt --emb_model "${DIAL_ROUTER_DIR}/models/BAII--bge-m3" || true
      fi
      CUDA_VISIBLE_DEVICES="" "${PYTHON_BIN}" scripts/audit_trainability.py \
        --pool mix2 --task sharegpt \
        --train-json "data/${SYS_SET}/sharegpt_train.json" \
        --emb-pkl "data/${SYS_SET}/emb/sharegpt_train_emb.pkl" \
        --mcts-train-dir "results/${RUN_ID}" \
        --levels 1,3,4,5,6 --n-qual 6
    fi
  done
fi

echo "[$(date)] === ALL DONE ==="
