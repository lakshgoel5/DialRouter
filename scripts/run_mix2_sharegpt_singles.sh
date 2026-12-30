#!/usr/bin/env bash
# Lightweight parallel single-model evaluator against the ALREADY-RUNNING local vLLM servers
# from run_mix2_sharegpt_mcts.sh (ports 8000, 8005, 8002 on 127.0.0.1).
# Does NOT start or stop any vLLM server.
#
# Usage (from baselines/dial_router/ in a second terminal on the same node):
#   nohup bash scripts/run_mix2_sharegpt_singles.sh > logs/mix2_sharegpt_singles.log 2>&1 &
#   tail -f logs/mix2_sharegpt_singles.log

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DIAL_ROUTER_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${DIAL_ROUTER_DIR}"
mkdir -p logs results

PYTHON_BIN="${DIAL_ROUTER_DIR}/.venv/bin/python"
export PYTHONUNBUFFERED=1

export EVAL_BASE_URL="http://127.0.0.1:8000/v1"
export USER_BASE_URL="http://127.0.0.1:8000/v1"
export LLAMA3_1B_BASE_URL="http://127.0.0.1:8005/v1"
export QWEN3_4B_BASE_URL="http://127.0.0.1:8002/v1"

RUN_TAG="${RUN_TAG:-qwen3_32b_det}"
NUM_WORKERS="${NUM_WORKERS:-8}"

detect_model() {
  local name="$1"
  local url="$2"
  local resp
  if ! resp=$(curl -sf --max-time 15 "${url}/models"); then
    echo "ERROR: Cannot reach ${name} at ${url}/models" >&2
    return 1
  fi
  printf '%s' "${resp}" | "${PYTHON_BIN}" -c "import sys, json; print(json.load(sys.stdin)['data'][0]['id'])"
}

export EVAL_MODEL="$(detect_model "judge(8000)" "${EVAL_BASE_URL}")"
export LLAMA3_1B_MODEL="$(detect_model "llama3_1b(8005)" "${LLAMA3_1B_BASE_URL}")"
export QWEN3_4B_MODEL="$(detect_model "qwen3_4b(8002)" "${QWEN3_4B_BASE_URL}")"

echo "[$(date)] Connected to running vLLM servers:"
echo "  Judge+User : ${EVAL_BASE_URL} | ${EVAL_MODEL}"
echo "  Llama3-1B  : ${LLAMA3_1B_BASE_URL} | ${LLAMA3_1B_MODEL}"
echo "  Qwen3-4B   : ${QWEN3_4B_BASE_URL} | ${QWEN3_4B_MODEL}"

# 1. Single Llama-3.2-1B (90 ShareGPT test cases)
RUN_0="single-llama3_1b-sharegpt-${RUN_TAG}"
if [ ! -f "results/${RUN_0}/summary.done" ]; then
  echo "[$(date)] >>> Running ${RUN_0} (workers=${NUM_WORKERS})"
  "${PYTHON_BIN}" src/eval_single_model.py \
    --system_set mix2 --model_id 0 --task sharegpt \
    --eval_model "${EVAL_MODEL}" \
    --eval_reasoning_effort off --user_reasoning_effort off \
    --eval_max_tokens 2048 --user_max_tokens 2048 \
    --num_workers "${NUM_WORKERS}" \
    --run_id "${RUN_0}"
fi

# 2. Single Qwen3-4B (90 ShareGPT test cases)
RUN_1="single-qwen3_4b-sharegpt-${RUN_TAG}"
if [ ! -f "results/${RUN_1}/summary.done" ]; then
  echo "[$(date)] >>> Running ${RUN_1} (workers=${NUM_WORKERS})"
  "${PYTHON_BIN}" src/eval_single_model.py \
    --system_set mix2 --model_id 1 --task sharegpt \
    --eval_model "${EVAL_MODEL}" \
    --eval_reasoning_effort off --user_reasoning_effort off \
    --eval_max_tokens 2048 --user_max_tokens 2048 \
    --num_workers "${NUM_WORKERS}" \
    --run_id "${RUN_1}"
fi

# 3. 30-case repeat of Qwen3-4B (Gate 1 multi-turn bitwise determinism check: target |ΔSR| = 0.00%)
RUN_REP="single-qwen3_4b-sharegpt-${RUN_TAG}-rep2"
if [ ! -f "results/${RUN_REP}/summary.done" ]; then
  echo "[$(date)] >>> Running ${RUN_REP} (30-case repeat check, workers=${NUM_WORKERS})"
  "${PYTHON_BIN}" src/eval_single_model.py \
    --system_set mix2 --model_id 1 --task sharegpt \
    --eval_model "${EVAL_MODEL}" \
    --eval_reasoning_effort off --user_reasoning_effort off \
    --eval_max_tokens 2048 --user_max_tokens 2048 \
    --max_test_cases 30 \
    --num_workers "${NUM_WORKERS}" \
    --run_id "${RUN_REP}"
fi

echo ""
echo "[$(date)] === SINGLE-MODEL SUMMARY ==="
for r in "${RUN_0}" "${RUN_1}" "${RUN_REP}"; do
  if [ -f "results/${r}/summary.done" ]; then
    echo "  ${r}: $(cat "results/${r}/summary.done")"
  fi
done

# Print exact repeat-run |ΔSR| between RUN_1 and RUN_REP on cases 0..29
"${PYTHON_BIN}" - "${RUN_1}" "${RUN_REP}" <<'PYEOF'
import json, sys, numpy as np
r1, r2 = sys.argv[1], sys.argv[2]
testset = [json.loads(l) for l in open("data/sharegpt_test.jsonl") if l.strip()]
diffs, exact_conv, exact_sr = [], 0, 0
for cid in range(30):
    cl = len(testset[cid]["checklist"])
    c1 = json.load(open(f"results/{r1}/test/{cid}.json"))
    c2 = json.load(open(f"results/{r2}/test/{cid}.json"))
    s1, s2 = c1[-2]["reward"] / cl, c2[-2]["reward"] / cl
    diffs.append(abs(s1 - s2))
    if abs(s1 - s2) < 1e-6:
        exact_sr += 1
    if c1 == c2:
        exact_conv += 1
print(f"  [Gate 1 Multi-Turn Repeat Check (N=30)] mean |ΔSR| = {np.mean(diffs)*100:.2f}% | exact SR match = {exact_sr}/30 ({exact_sr/30*100:.1f}%) | bit-for-bit identical full dialogues = {exact_conv}/30")
PYEOF
