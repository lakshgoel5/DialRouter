#!/bin/bash
#PBS -N dialrouter-mix2-mcts
#PBS -lselect=1:ncpus=12:ngpus=3
#PBS -lwalltime=36:00:00
#PBS -j oe
#PBS -o dialrouter_mix2_mcts.out
#
# Full 750-case ShareGPT MCTS for the 2-model cost-aware mix2 pool
# (Llama-3.2-1B-Instruct + Qwen3-4B) using Qwen3-32B (dense standard attention,
# thinking OFF) with VLLM_BATCH_INVARIANT=1 on ALL 3 servers.
#
# GPU layout (3 x A100-80GB):
#   GPUs 0,1 : Qwen3-32B (Judge + User Simulator, TP=2, port 8000, VLLM_BATCH_INVARIANT=1)
#   GPU 2    : Llama-3.2-1B-Instruct (port 8005) + Qwen3-4B (port 8002), both VLLM_BATCH_INVARIANT=1
#
# Submit from the dial_router directory:
#   qsub -q <queue> -P <project> -m bea -M <email> \
#     -v MODELS_DIR=/flash/cse/phd/csz268029/models,APPTAINER_DIR=/path/to/apptainer-images \
#     scripts/pbs/run_mix2_sharegpt_mcts.sh
#
# Optional qsub -v overrides:
#   LAMBDA1=-0.015                   Cost penalty lambda1 (default: -0.015)
#   NUM_MCTS_SIMS=6                  MCTS simulations per turn K (default: 6; ~18-20h for 750 cases)
#   NUM_WORKERS=40                   Concurrent MCTS worker threads (default: 40)
#   SPLIT=train|test                 Dataset split (default: train)
#   MAX_CASES=750                    Optional: cap number of cases (default: unset = all cases in split)
#   RUN_TAG=qwen3_32b_det            Tag in default run_id: mix2-sharegpt-{RUN_TAG}-l{slug}-k{K}
#   RUN_ID=...                       Explicit override for run_id (enables resume on resubmit)
#   RUN_MCTS_TEST=0|1                If 1 (and SPLIT=train), also run MCTS on all 90 ShareGPT test cases
#   BUILD_AND_AUDIT=1|0              After train MCTS finishes, build dataset + BGE-M3 emb + audit (default: 1)
#   STRICT_DET_CHECK=1|0             Abort if solo-vs-16-batch determinism check fails (default: 1)
#   ATTENTION_BACKEND=""             Optional: e.g. TRITON_ATTN if needed for batch invariance

set -euo pipefail

module load Apptainer/1.4.5

# ======================== PATHS (PERSONAL / ENV) ========================
SCRIPT_REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DIAL_ROUTER_DIR="${DIAL_ROUTER_DIR:-${PBS_O_WORKDIR:-${SCRIPT_REPO_DIR}}}"
if [ ! -f "${DIAL_ROUTER_DIR}/src/run_mcts.py" ]; then
  echo "ERROR: src/run_mcts.py not found under DIAL_ROUTER_DIR=${DIAL_ROUTER_DIR}"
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
  VLLM_CAND_SIF="${VLLM_CAND_SIF:-${APPTAINER_DIR}/vllm_v0.34.0.sif}"
  VLLM_JUDGE_SIF="${VLLM_JUDGE_SIF:-${VLLM_CAND_SIF}}"
fi
: "${VLLM_CAND_SIF:?Set APPTAINER_DIR or VLLM_CAND_SIF (e.g. via qsub -v ...)}"
VLLM_JUDGE_SIF="${VLLM_JUDGE_SIF:-${VLLM_CAND_SIF}}"

HF_CACHE="${HF_HOME:-$HOME/.cache/huggingface}"
export TIKTOKEN_CACHE_DIR="${TIKTOKEN_CACHE_DIR:-${DIAL_ROUTER_DIR}/models/tiktoken_cache}"
export PYTHONUNBUFFERED=1

# ======================== EXPERIMENT CONFIG ========================
LAMBDA1="${LAMBDA1:--0.015}"
NUM_MCTS_SIMS="${NUM_MCTS_SIMS:-6}"
NUM_WORKERS="${NUM_WORKERS:-40}"
SPLIT="${SPLIT:-train}"
MAX_CASES="${MAX_CASES:-}"
RUN_TAG="${RUN_TAG:-qwen3_32b_det}"
RUN_MCTS_TEST="${RUN_MCTS_TEST:-0}"
BUILD_AND_AUDIT="${BUILD_AND_AUDIT:-1}"
STRICT_DET_CHECK="${STRICT_DET_CHECK:-1}"
ATTENTION_BACKEND="${ATTENTION_BACKEND:-}"
JUDGE_BATCH_INVARIANT="${JUDGE_BATCH_INVARIANT:-1}"
CAND_BATCH_INVARIANT="${CAND_BATCH_INVARIANT:-1}"

lambda_slug() {
  # e.g. -0.015 -> m0p015
  printf '%s' "$1" | sed 's/-/m/g; s/\./p/g'
}

LAM_SLUG="$(lambda_slug "${LAMBDA1}")"
if [ -z "${RUN_ID:-}" ]; then
  if [ "${SPLIT}" = "test" ]; then
    RUN_ID="mix2-sharegpt-${RUN_TAG}-l${LAM_SLUG}-k${NUM_MCTS_SIMS}-test"
  else
    RUN_ID="mix2-sharegpt-${RUN_TAG}-l${LAM_SLUG}-k${NUM_MCTS_SIMS}"
  fi
fi
SYS_SET="mix2_${RUN_TAG}_l${LAM_SLUG}_k${NUM_MCTS_SIMS}"

JOB_TAG="${PBS_JOBID:-$$}"
CACHE_ROOT="${TMPDIR:-/tmp}/vllm_mix2_cache_${JOB_TAG}"
VLLM_LOG_DIR="${DIAL_ROUTER_DIR}/logs/vllm_mix2_${JOB_TAG}"
mkdir -p "${CACHE_ROOT}/vllm" "${CACHE_ROOT}/triton" "${VLLM_LOG_DIR}" "${DIAL_ROUTER_DIR}/logs" "${DIAL_ROUTER_DIR}/results"

# ======================== MODEL PATHS & URLS ========================
export EVAL_MODEL="${EVAL_MODEL:-${MODELS_DIR}/Qwen3-32B}"
export EVAL_BASE_URL="http://127.0.0.1:8000/v1"
export USER_BASE_URL="http://127.0.0.1:8000/v1"

export LLAMA3_1B_MODEL="${MODELS_DIR}/Llama-3.2-1B-Instruct"
export QWEN3_4B_MODEL="${MODELS_DIR}/Qwen3-4B"
export LLAMA3_1B_BASE_URL="http://127.0.0.1:8005/v1"
export QWEN3_4B_BASE_URL="http://127.0.0.1:8002/v1"

# ======================== SERVER LIFECYCLE ========================
SERVER_PIDS=()

stop_servers() {
  if [ ${#SERVER_PIDS[@]} -gt 0 ]; then
    echo "[$(date)] Shutting down vLLM servers: ${SERVER_PIDS[*]}"
    for pid in "${SERVER_PIDS[@]}"; do
      kill "$pid" 2>/dev/null || true
    done
    local waited=0
    while [ "$waited" -lt 20 ]; do
      local alive=0
      for pid in "${SERVER_PIDS[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
          alive=1
        fi
      done
      [ "$alive" -eq 0 ] && break
      sleep 2
      waited=$((waited + 2))
    done
    for pid in "${SERVER_PIDS[@]}"; do
      kill -9 "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
    done
    SERVER_PIDS=()
    sleep 3
  fi
}

cleanup() {
  stop_servers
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
  local batch_inv="$4"
  shift 4
  local extra_env=()
  if [ "${batch_inv}" = "1" ]; then
    extra_env+=(--env VLLM_BATCH_INVARIANT=1)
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

summarize_mcts_run() {
  local run_id="$1"
  local split="$2"
  local lam="$3"
  PYTHONPATH="${DIAL_ROUTER_DIR}/src" "${PYTHON_BIN}" - "${run_id}" "${split}" "${lam}" <<'PYEOF'
import glob, json, os, pickle, sys, numpy as np
run_id, split, lam = sys.argv[1], sys.argv[2], sys.argv[3]
mcts_files = sorted(glob.glob(f"results/{run_id}/mcts/*.pkl"))
dataset = [json.loads(l) for l in open(f"data/sharegpt_{split}.jsonl") if l.strip()]
srs, ats, acts_all, margins, q_all = [], [], [], [], []
for mp in mcts_files:
    cid = int(os.path.basename(mp).split(".")[0])
    tp = f"results/{run_id}/{split}/{cid}.json"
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
    f"  [SUMMARY {split} lam={lam:<7} | {run_id}] n_cases={len(srs):3d}/{len(dataset)} | "
    f"SR={np.mean(srs)*100:5.2f}% | AT={np.mean(ats):.2f} | "
    f"Actions [1B/4B]=[{(acts_all==0).mean()*100:4.1f}%/{(acts_all==1).mean()*100:4.1f}%] | "
    f"MeanQ=[{q_all[:,0].mean():.3f},{q_all[:,1].mean():.3f}] | "
    f"exact_tie={(margins<1e-6).mean()*100:4.1f}%, m<0.05={(margins<0.05).mean()*100:4.1f}%, m>=0.25={(margins>=0.25).mean()*100:4.1f}%"
)
PYEOF
}

# ======================== 0. RESOLVE ALLOCATED GPUS ========================
cd "${DIAL_ROUTER_DIR}"
echo "[$(date)] Job ${JOB_TAG} on $(hostname) | PBS CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
echo "[$(date)] Config: run_id=${RUN_ID} | split=${SPLIT} | lambda1=${LAMBDA1} | K=${NUM_MCTS_SIMS} | workers=${NUM_WORKERS} | max_cases=${MAX_CASES:-all} | run_test=${RUN_MCTS_TEST}"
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
echo "[$(date)] GPU mapping -> Judge/User (${EVAL_MODEL}): ${JUDGE_GPUS} | Candidates (Llama3-1B + Qwen3-4B): ${CAND_GPU}"

# ======================== 1. START VLLM SERVERS ========================
JUDGE_LOG="${VLLM_LOG_DIR}/qwen3_32b_judge.log"
start_vllm "${VLLM_JUDGE_SIF}" "${JUDGE_GPUS}" "${JUDGE_LOG}" "${JUDGE_BATCH_INVARIANT}" \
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
wait_for_server "Qwen3-32B (judge+user, batch_inv=${JUDGE_BATCH_INVARIANT}, non-thinking)" 8000 "${SERVER_PIDS[-1]}" "${JUDGE_LOG}" 1800

CUDAGRAPH_CFG='{"cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32]}'

L1_LOG="${VLLM_LOG_DIR}/llama3_1b.log"
start_vllm "${VLLM_CAND_SIF}" "${CAND_GPU}" "${L1_LOG}" "${CAND_BATCH_INVARIANT}" \
  "${LLAMA3_1B_MODEL}" \
  --host 127.0.0.1 --port 8005 --dtype bfloat16 \
  --gpu-memory-utilization 0.25 --kv-cache-memory-bytes 12G --max-model-len 12288 \
  --compilation-config "${CUDAGRAPH_CFG}" \
  --enable-prefix-caching
SERVER_PIDS+=($!)
wait_for_server "Llama-3.2-1B-Instruct (batch_inv=${CAND_BATCH_INVARIANT})" 8005 "${SERVER_PIDS[-1]}" "${L1_LOG}"

Q4_LOG="${VLLM_LOG_DIR}/qwen3_4b.log"
start_vllm "${VLLM_CAND_SIF}" "${CAND_GPU}" "${Q4_LOG}" "${CAND_BATCH_INVARIANT}" \
  "${QWEN3_4B_MODEL}" \
  --host 127.0.0.1 --port 8002 --dtype bfloat16 --trust-remote-code \
  --gpu-memory-utilization 0.45 --kv-cache-memory-bytes 20G --max-model-len 12288 \
  --compilation-config "${CUDAGRAPH_CFG}" \
  --enable-prefix-caching \
  --default-chat-template-kwargs '{"enable_thinking": false}'
SERVER_PIDS+=($!)
wait_for_server "Qwen3-4B (batch_inv=${CAND_BATCH_INVARIANT}, non-thinking)" 8002 "${SERVER_PIDS[-1]}" "${Q4_LOG}"

# ======================== 2. VERIFY BATCH INVARIANCE ========================
echo "[$(date)] === Verifying VLLM_BATCH_INVARIANT=1 (solo vs 16-way concurrent batch) ==="
STRICT_DET_CHECK="${STRICT_DET_CHECK}" "${PYTHON_BIN}" - <<'PYEOF'
import os, sys
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI

strict = os.environ.get("STRICT_DET_CHECK", "1") == "1"
checks = [
    ("Qwen3-32B",    os.environ["EVAL_BASE_URL"], os.environ["EVAL_MODEL"], {"chat_template_kwargs": {"enable_thinking": False}}),
    ("Qwen3-4B",     os.environ["QWEN3_4B_BASE_URL"], os.environ["QWEN3_4B_MODEL"], {"chat_template_kwargs": {"enable_thinking": False}}),
    ("Llama-3.2-1B", os.environ["LLAMA3_1B_BASE_URL"], os.environ["LLAMA3_1B_MODEL"], None),
]
target_prompt = "List 5 concise steps to debug a memory leak in a Python web server."
failed = False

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
        failed = True
        print(f"    WARNING: batch drift detected on {name}! Consider ATTENTION_BACKEND=TRITON_ATTN.")

if failed and strict:
    print("ERROR: Batch invariance check failed (STRICT_DET_CHECK=1). Aborting.")
    sys.exit(1)
PYEOF

# ======================== 3. RUN MCTS ========================
EXTRA_MCTS_ARGS=()
if [ -n "${MAX_CASES}" ]; then
  EXTRA_MCTS_ARGS+=(--max_cases "${MAX_CASES}")
fi

echo "[$(date)] >>> Running MCTS: system_set=mix2 | task=sharegpt | split=${SPLIT} | lambda1=${LAMBDA1} | K=${NUM_MCTS_SIMS} | run_id=${RUN_ID}"
"${PYTHON_BIN}" src/run_mcts.py \
  --system_set mix2 \
  --task sharegpt \
  --split "${SPLIT}" \
  --eval_model "${EVAL_MODEL}" \
  --eval_reasoning_effort off \
  --user_reasoning_effort off \
  --eval_max_tokens 2048 \
  --user_max_tokens 2048 \
  --num_MCTS_sims "${NUM_MCTS_SIMS}" \
  --lambda1 "${LAMBDA1}" \
  --num_workers "${NUM_WORKERS}" \
  --run_id "${RUN_ID}" \
  ${EXTRA_MCTS_ARGS[@]+"${EXTRA_MCTS_ARGS[@]}"}

summarize_mcts_run "${RUN_ID}" "${SPLIT}" "${LAMBDA1}"

# Optional: also run MCTS on ShareGPT test split (90 cases) for exact oracle ceiling
if [ "${RUN_MCTS_TEST}" = "1" ] && [ "${SPLIT}" = "train" ]; then
  TEST_RUN_ID="${RUN_ID}-test"
  echo "[$(date)] >>> Running Test MCTS (90 cases): run_id=${TEST_RUN_ID}"
  "${PYTHON_BIN}" src/run_mcts.py \
    --system_set mix2 \
    --task sharegpt \
    --split test \
    --eval_model "${EVAL_MODEL}" \
    --eval_reasoning_effort off \
    --user_reasoning_effort off \
    --eval_max_tokens 2048 \
    --user_max_tokens 2048 \
    --num_MCTS_sims "${NUM_MCTS_SIMS}" \
    --lambda1 "${LAMBDA1}" \
    --num_workers "${NUM_WORKERS}" \
    --run_id "${TEST_RUN_ID}"
  summarize_mcts_run "${TEST_RUN_ID}" "test" "${LAMBDA1}"
fi

# ======================== 4. BUILD DATASET + EMBEDDINGS + AUDIT ========================
if [ "${BUILD_AND_AUDIT}" = "1" ] && [ "${SPLIT}" = "train" ]; then
  # Free GPU memory before running BGE-M3 embeddings
  stop_servers

  echo "[$(date)] >>> Building search dataset: results/${RUN_ID} -> data/${SYS_SET}/sharegpt_train.json"
  "${PYTHON_BIN}" src/build_search_data.py \
    --run_id "${RUN_ID}" \
    --system_set "${SYS_SET}" \
    --task sharegpt

  BGE_PATH=""
  for cand in \
    "${BGE_M3_MODEL:-}" \
    "${DIAL_ROUTER_DIR}/models/BAII--bge-m3" \
    "${MODELS_DIR}/BAII--bge-m3" \
    "${MODELS_DIR}/bge-m3"; do
    if [ -n "${cand}" ] && [ -d "${cand}" ]; then
      BGE_PATH="${cand}"
      break
    fi
  done

  if [ -n "${BGE_PATH}" ]; then
    echo "[$(date)] >>> Building BGE-M3 embeddings from ${BGE_PATH} on GPU ${CAND_GPU}"
    CUDA_VISIBLE_DEVICES="${CAND_GPU}" "${PYTHON_BIN}" src/build_emb.py \
      --system_set "${SYS_SET}" \
      --task sharegpt \
      --emb_model "${BGE_PATH}"
  else
    echo "[$(date)] >>> Local BGE-M3 model not found; skipping build_emb.py (audit will fall back to TF-IDF SVD)."
  fi

  echo "[$(date)] >>> Running trainability audit for ${SYS_SET}"
  CUDA_VISIBLE_DEVICES="" "${PYTHON_BIN}" scripts/audit_trainability.py \
    --pool mix2 \
    --task sharegpt \
    --train-json "data/${SYS_SET}/sharegpt_train.json" \
    --emb-pkl "data/${SYS_SET}/emb/sharegpt_train_emb.pkl" \
    --mcts-train-dir "results/${RUN_ID}" \
    --levels 1,3,4,5,6 \
    --n-qual 6
fi

echo "[$(date)] === mix2 ShareGPT MCTS PBS job complete! ==="
