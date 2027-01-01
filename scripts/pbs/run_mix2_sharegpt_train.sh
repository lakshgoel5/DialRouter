#!/bin/bash
#PBS -N dialrouter-mix2-train
#PBS -lselect=1:ncpus=16:ngpus=4
#PBS -lwalltime=12:00:00
#PBS -j oe
#PBS -o dialrouter_mix2_train.out
#
# Train & evaluate DialRouter (ConvoRouter: Qwen2.5-0.5B bf16, exact upstream train.py/model.py)
# on the 2-model cost-aware mix2 ShareGPT MCTS dataset (Llama-3.2-1B-Instruct + Qwen3-4B)
# using deterministic Qwen3-32B Judge + User Simulator (VLLM_BATCH_INVARIANT=1 on ALL 3 servers).
#
# GPU layout (4 x A100-80GB):
#   GPUs 0,1 : Qwen3-32B (Judge + User Simulator, TP=2, port 8000, VLLM_BATCH_INVARIANT=1)
#   GPU 2    : Llama-3.2-1B-Instruct (port 8005) + Qwen3-4B (port 8002), both VLLM_BATCH_INVARIANT=1
#   GPU 3    : ConvoRouter (Qwen2.5-0.5B bf16, bs=32 ~50 GB) + BGE-M3 (~2.2 GB)
#
# Submit from the dial_router directory:
#   qsub -q <queue> -P <project> -m bea -M <email> \
#     -v MODELS_DIR=/flash/cse/phd/csz268029/models,APPTAINER_DIR=/path/to/apptainer-images \
#     scripts/pbs/run_mix2_sharegpt_train.sh
#
# Optional qsub -v overrides:
#   DATA_SRC=mix2_qwen3_32b_det_lm0p015_k6   Subdir under data/ linked to data/mix2
#   RUN_ID=...                               Output dir results/{RUN_ID} (enables resume)
#   ENCODER_MODEL=/path/to/Qwen2.5-0.5B      Router backbone (auto-detected under MODELS_DIR)
#   BGE_M3_MODEL=/path/to/bge-m3             BGE-M3 retriever (auto-detected under models/ or MODELS_DIR)
#   NUM_EPOCHS=15                            Training/eval epochs (paper default: 15)
#   BATCH_SIZE=32                            Batch size (paper default: 32)
#   LEARNING_RATE=1e-5                       Learning rate (paper default: 1e-5)
#   NUM_WORKERS=40                           Concurrent eval worker threads (default: 40)
#   MAX_TEST_CASES=...                       Optional: cap test cases per epoch (smoke test)
#   STRICT_DET_CHECK=1|0                     Abort if solo-vs-16-batch determinism check fails (default: 1)

set -euo pipefail

module load Apptainer/1.4.5

# ======================== PATHS (PERSONAL / ENV) ========================
SCRIPT_REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DIAL_ROUTER_DIR="${DIAL_ROUTER_DIR:-${PBS_O_WORKDIR:-${SCRIPT_REPO_DIR}}}"
if [ ! -f "${DIAL_ROUTER_DIR}/src/train.py" ]; then
  echo "ERROR: src/train.py not found under DIAL_ROUTER_DIR=${DIAL_ROUTER_DIR}"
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
export HF_HOME="${HF_CACHE}"
export TIKTOKEN_CACHE_DIR="${TIKTOKEN_CACHE_DIR:-${DIAL_ROUTER_DIR}/models/tiktoken_cache}"
export PYTHONUNBUFFERED=1

# Resolve local Qwen2.5-0.5B router encoder
if [ -n "${ENCODER_MODEL:-}" ]; then
  :
elif [ -d "${MODELS_DIR}/Qwen2.5-0.5B" ]; then
  ENCODER_MODEL="${MODELS_DIR}/Qwen2.5-0.5B"
elif [ -d "${MODELS_DIR}/Qwen--Qwen2.5-0.5B" ]; then
  ENCODER_MODEL="${MODELS_DIR}/Qwen--Qwen2.5-0.5B"
elif [ -d "${DIAL_ROUTER_DIR}/models/Qwen2.5-0.5B" ]; then
  ENCODER_MODEL="${DIAL_ROUTER_DIR}/models/Qwen2.5-0.5B"
elif [ -d "${DIAL_ROUTER_DIR}/models/Qwen--Qwen2.5-0.5B" ]; then
  ENCODER_MODEL="${DIAL_ROUTER_DIR}/models/Qwen--Qwen2.5-0.5B"
else
  echo "ERROR: Qwen2.5-0.5B not found under MODELS_DIR=${MODELS_DIR} or ${DIAL_ROUTER_DIR}/models/."
  exit 1
fi

# Resolve local BGE-M3 retriever
if [ -n "${BGE_M3_MODEL:-}" ]; then
  :
elif [ -d "${DIAL_ROUTER_DIR}/models/BAII--bge-m3" ]; then
  BGE_M3_MODEL="${DIAL_ROUTER_DIR}/models/BAII--bge-m3"
elif [ -d "${DIAL_ROUTER_DIR}/models/BAAI--bge-m3" ]; then
  BGE_M3_MODEL="${DIAL_ROUTER_DIR}/models/BAAI--bge-m3"
elif [ -d "${MODELS_DIR}/bge-m3" ]; then
  BGE_M3_MODEL="${MODELS_DIR}/bge-m3"
elif [ -d "${MODELS_DIR}/BAII--bge-m3" ]; then
  BGE_M3_MODEL="${MODELS_DIR}/BAII--bge-m3"
elif [ -d "${MODELS_DIR}/BAAI--bge-m3" ]; then
  BGE_M3_MODEL="${MODELS_DIR}/BAAI--bge-m3"
else
  echo "ERROR: Local BGE-M3 model not found under ${DIAL_ROUTER_DIR}/models/ or ${MODELS_DIR}/."
  exit 1
fi

# ======================== EXPERIMENT CONFIG ========================
DATA_SRC="${DATA_SRC:-mix2_qwen3_32b_det_lm0p015_k6}"
RUN_ID="${RUN_ID:-mix2-sharegpt-qwen3_32b_det-lm0p015-k6-train}"
NUM_EPOCHS="${NUM_EPOCHS:-15}"
BATCH_SIZE="${BATCH_SIZE:-32}"
LEARNING_RATE="${LEARNING_RATE:-1e-5}"
NUM_WORKERS="${NUM_WORKERS:-40}"
MAX_TEST_CASES="${MAX_TEST_CASES:-}"
STRICT_DET_CHECK="${STRICT_DET_CHECK:-1}"
ATTENTION_BACKEND="${ATTENTION_BACKEND:-}"
JUDGE_BATCH_INVARIANT="${JUDGE_BATCH_INVARIANT:-1}"
CAND_BATCH_INVARIANT="${CAND_BATCH_INVARIANT:-1}"

JOB_TAG="${PBS_JOBID:-$$}"
CACHE_ROOT="${TMPDIR:-/tmp}/vllm_mix2_train_cache_${JOB_TAG}"
VLLM_LOG_DIR="${DIAL_ROUTER_DIR}/logs/vllm_mix2_train_${JOB_TAG}"
mkdir -p "${CACHE_ROOT}/vllm" "${CACHE_ROOT}/triton" "${VLLM_LOG_DIR}" "${DIAL_ROUTER_DIR}/logs" "${DIAL_ROUTER_DIR}/results"

# ======================== MODEL PATHS & URLS ========================
export ENCODER_MODEL
export BGE_M3_MODEL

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

# ======================== 0. RESOLVE GPUS & LINK DATASET ========================
cd "${DIAL_ROUTER_DIR}"
echo "[$(date)] Job ${JOB_TAG} on $(hostname) | PBS CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
echo "[$(date)] Config: run_id=${RUN_ID} | data_src=${DATA_SRC} | epochs=${NUM_EPOCHS} | bs=${BATCH_SIZE} | lr=${LEARNING_RATE} | workers=${NUM_WORKERS}"
echo "[$(date)] ENCODER_MODEL=${ENCODER_MODEL} | BGE_M3_MODEL=${BGE_M3_MODEL}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

if [ ! -f "data/${DATA_SRC}/sharegpt_train.json" ] || [ ! -f "data/${DATA_SRC}/emb/sharegpt_train_emb.pkl" ]; then
  echo "ERROR: Expected data/${DATA_SRC}/sharegpt_train.json and data/${DATA_SRC}/emb/sharegpt_train_emb.pkl"
  exit 1
fi
if [ -d "data/mix2" ] && [ ! -L "data/mix2" ]; then
  echo "ERROR: data/mix2 exists as a real directory (not a symlink). Move or rename it before running."
  exit 1
fi
ln -sfn "${DATA_SRC}" data/mix2
echo "[$(date)] Linked data/mix2 -> ${DATA_SRC}"

if [ -f "results/${RUN_ID}/checkpoints/${NUM_EPOCHS}.done" ]; then
  echo "[$(date)] Training+eval run ${RUN_ID} is already complete (${NUM_EPOCHS}.done exists); nothing to do."
  exit 0
fi

if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=',' read -ra GPU_ARR <<< "${CUDA_VISIBLE_DEVICES}"
else
  GPU_ARR=(0 1 2 3)
fi
if [ "${#GPU_ARR[@]}" -lt 4 ]; then
  echo "ERROR: Expected 4 allocated GPUs, got: ${GPU_ARR[*]}"
  exit 1
fi
JUDGE_GPUS="${GPU_ARR[0]},${GPU_ARR[1]}"
CAND_GPU="${GPU_ARR[2]}"
TRAIN_GPU="${GPU_ARR[3]}"
echo "[$(date)] GPU mapping -> Judge/User: ${JUDGE_GPUS} | Candidates: ${CAND_GPU} | Router+Retriever: ${TRAIN_GPU}"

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

# ======================== 3. TRAIN & EVALUATE DIALROUTER ========================
EXTRA_TRAIN_ARGS=()
if [ -n "${MAX_TEST_CASES}" ]; then
  EXTRA_TRAIN_ARGS+=(--max_test_cases "${MAX_TEST_CASES}")
fi

echo "[$(date)] >>> Training & Evaluating: system_set=mix2, task=sharegpt, run_id=${RUN_ID} (GPU ${TRAIN_GPU})"
CUDA_VISIBLE_DEVICES="${TRAIN_GPU}" "${PYTHON_BIN}" src/train.py \
  --system_set mix2 \
  --task sharegpt \
  --eval_model "${EVAL_MODEL}" \
  --eval_reasoning_effort off \
  --eval_max_tokens 2048 \
  --user_reasoning_effort off \
  --user_max_tokens 2048 \
  --encoder_path "${ENCODER_MODEL}" \
  --emb_model "${BGE_M3_MODEL}" \
  --learning_rate "${LEARNING_RATE}" \
  --batch_size "${BATCH_SIZE}" \
  --num_epochs "${NUM_EPOCHS}" \
  --run_id "${RUN_ID}" \
  --num_workers "${NUM_WORKERS}" \
  ${EXTRA_TRAIN_ARGS[@]+"${EXTRA_TRAIN_ARGS[@]}"}

# ======================== 4. EPOCH-BY-EPOCH SUMMARY ========================
echo "[$(date)] === DialRouter mix2 ShareGPT Summary (${RUN_ID}) ==="
PYTHONPATH="${DIAL_ROUTER_DIR}/src" CUDA_VISIBLE_DEVICES="" "${PYTHON_BIN}" - "${RUN_ID}" "${NUM_EPOCHS}" <<'PYEOF'
import glob, json, os, sys, numpy as np, tiktoken
from config import MODEL_LIST

run_id, num_epochs = sys.argv[1], int(sys.argv[2])
test_ds = [json.loads(l) for l in open("data/sharegpt_test.jsonl") if l.strip()]
enc = tiktoken.get_encoding("cl100k_base")
pool = MODEL_LIST["mix2"]
in_c, cache_c, out_c = pool["input_cost"], pool["input_cache"], pool["output_cost"]

def eval_files(files):
    srs, ats, costs, acts_all = [], [], [], []
    for p in files:
        base = os.path.basename(p).replace(".json", "")
        cid = int(base.split("-")[-1])
        conv = json.load(open(p))
        turns = conv[:-1]
        srs.append(conv[-2]["reward"] / len(test_ds[cid]["checklist"]))
        ats.append(len(turns))
        prev, c = 0, 0.0
        for t in turns:
            a = int(t["model_id"])
            acts_all.append(a)
            ut = len(enc.encode(t["user"]))
            st = len(enc.encode(t["system"]))
            c += (in_c[a] * ut + cache_c[a] * prev + out_c[a] * st) / 1000.0
            prev += ut + st
        costs.append(c)
    if not srs:
        return None
    acts_all = np.array(acts_all)
    return dict(n=len(srs), sr=np.mean(srs)*100, at=np.mean(ats), cost=np.mean(costs),
                p1b=(acts_all==0).mean()*100, p4b=(acts_all==1).mean()*100)

print(f"{'Epoch':<8} {'n':>4} {'SR':>7} {'AT':>6} {'Cost':>8} {'[1B / 4B]':>16}")
best = None
for ep in range(1, num_epochs + 1):
    files = sorted(glob.glob(f"results/{run_id}/test/{ep}-*.json"))
    m = eval_files(files)
    if not m:
        continue
    print(f"E{ep:<7d} {m['n']:4d} {m['sr']:6.2f}% {m['at']:6.2f} {m['cost']:8.4f} [{m['p1b']:5.1f}% / {m['p4b']:5.1f}%]")
    if best is None or m["sr"] > best[1]["sr"]:
        best = (ep, m)
if best:
    ep, m = best
    print(f"\nBest Epoch: E{ep} -> SR={m['sr']:.2f}%, AT={m['at']:.2f}, Cost={m['cost']:.4f}, [1B/4B]=[{m['p1b']:.1f}%/{m['p4b']:.1f}%]")
PYEOF

echo "[$(date)] === mix2 ShareGPT DialRouter training & evaluation complete! ==="
