#!/usr/bin/env bash
# Overnight ShareGPT test runner using 3 remote A100 vLLM candidate nodes
# + Hugging Face Inference Providers (non-thinking DeepSeek-V3-0324, cross-family for both Qwen3 & Llama3) for Judge & User Sim.
#
# Usage:
#   export HF_TOKEN="hf_..."
#   nohup bash scripts/run_sharegpt_hf_overnight.sh > logs/overnight_sharegpt_hf.log 2>&1 &
#   tail -f logs/overnight_sharegpt_hf.log
#
# Optional env overrides:
#   EVAL_MODEL="deepseek-ai/DeepSeek-V3-0324:cheapest"
#   NUM_WORKERS=12
#   RUN_SUFFIX=deepseek_v3
#   SKIP_MCTS=1           # Set to 1 to run only single-model baselines + 30-case repeat

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DIAL_ROUTER_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${DIAL_ROUTER_DIR}"
mkdir -p logs results

PYTHON_BIN="${DIAL_ROUTER_DIR}/.venv/bin/python"
if [ ! -x "${PYTHON_BIN}" ]; then
  echo "ERROR: Python venv not found at ${PYTHON_BIN}"
  exit 1
fi

: "${HF_TOKEN:?ERROR: Please export HF_TOKEN=hf_... before running this script.}"

# ======================== ENDPOINTS ========================
export PYTHONUNBUFFERED=1

export QWEN3_4B_BASE_URL="http://amilan030.pragya.iitd.ac.in:8002/v1"
export QWEN3_8B_BASE_URL="http://amilan037.pragya.iitd.ac.in:8003/v1"
export QWEN3_14B_BASE_URL="http://amilan010.pragya.iitd.ac.in:8003/v1"

export EVAL_BASE_URL="https://router.huggingface.co/v1"
export USER_BASE_URL="https://router.huggingface.co/v1"
export EVAL_API_KEY="${HF_TOKEN}"
export USER_API_KEY="${HF_TOKEN}"

export EVAL_MODEL="${EVAL_MODEL:-deepseek-ai/DeepSeek-V3-0324}"
NUM_WORKERS="${NUM_WORKERS:-4}"
RUN_SUFFIX="${RUN_SUFFIX:-deepseek_v3}"
SKIP_MCTS="${SKIP_MCTS:-0}"

# ======================== PREFLIGHT & AUTO-DETECT MODEL IDS ========================
detect_vllm_model() {
  local name="$1"
  local base_url="$2"
  local resp
  if ! resp=$(curl -sf --max-time 15 "${base_url}/models"); then
    echo "ERROR: Cannot reach ${name} at ${base_url}/models" >&2
    return 1
  fi
  local mid
  mid=$(printf '%s' "${resp}" | "${PYTHON_BIN}" -c "import sys, json; d = json.load(sys.stdin); print(d['data'][0]['id'])")
  if [ -z "${mid}" ]; then
    echo "ERROR: Empty model list from ${name} (${base_url}/models)" >&2
    return 1
  fi
  echo "${mid}"
}

echo "[$(date)] === Preflight: checking 3 candidate vLLM nodes ==="
export QWEN3_4B_MODEL="$(detect_vllm_model "qwen3-4b" "${QWEN3_4B_BASE_URL}")"
echo "  qwen3-4b  OK -> ${QWEN3_4B_BASE_URL} | model=${QWEN3_4B_MODEL}"
export QWEN3_8B_MODEL="$(detect_vllm_model "qwen3-8b" "${QWEN3_8B_BASE_URL}")"
echo "  qwen3-8b  OK -> ${QWEN3_8B_BASE_URL} | model=${QWEN3_8B_MODEL}"
export QWEN3_14B_MODEL="$(detect_vllm_model "qwen3-14b" "${QWEN3_14B_BASE_URL}")"
echo "  qwen3-14b OK -> ${QWEN3_14B_BASE_URL} | model=${QWEN3_14B_MODEL}"

echo "[$(date)] === Preflight: checking HF Inference Provider (${EVAL_MODEL}) ==="
JSON_MODE_FLAG="--eval_json_mode"
HF_HTTP_CODE=$(curl -s -o /tmp/hf_preflight_$$.json -w "%{http_code}" --max-time 45 \
  "${EVAL_BASE_URL}/chat/completions" \
  -H "Authorization: Bearer ${HF_TOKEN}" \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"${EVAL_MODEL}\",\"temperature\":0,\"max_tokens\":32,\"response_format\":{\"type\":\"json_object\"},\"messages\":[{\"role\":\"user\",\"content\":\"Return JSON {\\\"ok\\\": 1}\"}]}")

if [ "${HF_HTTP_CODE}" = "200" ]; then
  echo "  HF API OK (json_object mode supported)."
else
  echo "  HF API json_object returned HTTP ${HF_HTTP_CODE}; retrying without response_format..."
  HF_HTTP_CODE2=$(curl -s -o /tmp/hf_preflight_$$.json -w "%{http_code}" --max-time 45 \
    "${EVAL_BASE_URL}/chat/completions" \
    -H "Authorization: Bearer ${HF_TOKEN}" \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"${EVAL_MODEL}\",\"temperature\":0,\"max_tokens\":32,\"messages\":[{\"role\":\"user\",\"content\":\"Return JSON {\\\"ok\\\": 1}\"}]}")
  if [ "${HF_HTTP_CODE2}" = "200" ]; then
    echo "  HF API OK (using --no-eval_json_mode)."
    JSON_MODE_FLAG="--no-eval_json_mode"
  else
    echo "ERROR: HF API preflight failed (HTTP ${HF_HTTP_CODE2}). Response:"
    cat /tmp/hf_preflight_$$.json || true
    rm -f /tmp/hf_preflight_$$.json
    exit 1
  fi
fi
rm -f /tmp/hf_preflight_$$.json

# ======================== 1. SINGLE-MODEL BASELINES (90 CASES) ========================
echo "[$(date)] === Step 1/3: Running all 3 single-model ShareGPT test baselines ==="
TAGS=("qwen3_4b" "qwen3_8b" "qwen3_14b")
for MID in 0 1 2; do
  TAG="${TAGS[$MID]}"
  RUN_ID="single-${TAG}-sharegpt-${RUN_SUFFIX}"
  if [ -f "results/${RUN_ID}/summary.done" ]; then
    echo "[$(date)] Skipping completed run: ${RUN_ID}"
    continue
  fi
  echo "[$(date)] >>> Running ${RUN_ID} (model_id=${MID}, workers=${NUM_WORKERS})"
  "${PYTHON_BIN}" src/eval_single_model.py \
    --system_set qwen3 \
    --model_id "${MID}" \
    --task sharegpt \
    --eval_model "${EVAL_MODEL}" \
    --eval_reasoning_effort default \
    --user_reasoning_effort default \
    "${JSON_MODE_FLAG}" \
    --num_workers "${NUM_WORKERS}" \
    --run_id "${RUN_ID}"
done

# ======================== 2. 30-CASE REPEAT VARIANCE CHECK ========================
REP_ID="single-qwen3_14b-sharegpt-${RUN_SUFFIX}-rep2"
if [ ! -f "results/${REP_ID}/summary.done" ]; then
  echo "[$(date)] === Step 2/3: Running 30-case repeat of 14B (${REP_ID}) for variance check ==="
  "${PYTHON_BIN}" src/eval_single_model.py \
    --system_set qwen3 \
    --model_id 2 \
    --task sharegpt \
    --eval_model "${EVAL_MODEL}" \
    --eval_reasoning_effort default \
    --user_reasoning_effort default \
    "${JSON_MODE_FLAG}" \
    --max_test_cases 30 \
    --num_workers "${NUM_WORKERS}" \
    --run_id "${REP_ID}"
else
  echo "[$(date)] Skipping completed repeat run: ${REP_ID}"
fi

# ======================== 3. MCTS-TEST (90 CASES) ========================
if [ "${SKIP_MCTS}" != "1" ]; then
  MCTS_ID="qwen3-sharegpt-${RUN_SUFFIX}-mcts-test"
  if [ ! -f "results/${MCTS_ID}/summary.done" ]; then
    echo "[$(date)] === Step 3/3: Running ShareGPT MCTS-test (${MCTS_ID}, 90 cases) ==="
    "${PYTHON_BIN}" src/run_mcts.py \
      --system_set qwen3 \
      --task sharegpt \
      --split test \
      --eval_model "${EVAL_MODEL}" \
      --eval_reasoning_effort default \
      --user_reasoning_effort default \
      "${JSON_MODE_FLAG}" \
      --num_workers "${NUM_WORKERS}" \
      --run_id "${MCTS_ID}"
  else
    echo "[$(date)] Skipping completed MCTS run: ${MCTS_ID}"
  fi
else
  echo "[$(date)] SKIP_MCTS=1 — skipping MCTS-test."
fi

# ======================== SUMMARY ========================
echo ""
echo "[$(date)] === ALL DONE — SUMMARY ==="
for f in \
  "results/single-qwen3_4b-sharegpt-${RUN_SUFFIX}/summary.done" \
  "results/single-qwen3_8b-sharegpt-${RUN_SUFFIX}/summary.done" \
  "results/single-qwen3_14b-sharegpt-${RUN_SUFFIX}/summary.done" \
  "results/single-qwen3_14b-sharegpt-${RUN_SUFFIX}-rep2/summary.done" \
  "results/qwen3-sharegpt-${RUN_SUFFIX}-mcts-test/summary.done"; do
  if [ -f "${f}" ]; then
    echo "  ${f}: $(cat "${f}")"
  fi
done
