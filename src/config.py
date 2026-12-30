"""Shared API endpoints, candidate LLM pools, and judge/user request configs."""

import os

NON_THINKING_EXTRA_BODY = {"chat_template_kwargs": {"enable_thinking": False}}


# Update base_url/api_key here or override via environment variables at runtime.
API = {
    "judge": {
        "base_url": os.getenv("EVAL_BASE_URL", "http://localhost:8000/v1"),
        "api_key": os.getenv("EVAL_API_KEY", "EMPTY"),
    },
    # Defaults to the same vLLM server as judge (per DialRouter paper)
    "user": {
        "base_url": os.getenv("USER_BASE_URL", os.getenv("EVAL_BASE_URL", "http://localhost:8000/v1")),
        "api_key": os.getenv("USER_API_KEY", os.getenv("EVAL_API_KEY", "EMPTY")),
    },
    # Qwen3 candidate pool endpoints
    "qwen3_4b": {
        "base_url": os.getenv("QWEN3_4B_BASE_URL", "http://localhost:8002/v1"),
        "api_key": os.getenv("QWEN3_4B_API_KEY", "EMPTY"),
    },
    "qwen3_8b": {
        "base_url": os.getenv("QWEN3_8B_BASE_URL", "http://localhost:8003/v1"),
        "api_key": os.getenv("QWEN3_8B_API_KEY", "EMPTY"),
    },
    "qwen3_14b": {
        "base_url": os.getenv("QWEN3_14B_BASE_URL", "http://localhost:8004/v1"),
        "api_key": os.getenv("QWEN3_14B_API_KEY", "EMPTY"),
    },
    # Llama3 candidate pool endpoints
    "llama3_1b": {
        "base_url": os.getenv("LLAMA3_1B_BASE_URL", "http://localhost:8005/v1"),
        "api_key": os.getenv("LLAMA3_1B_API_KEY", "EMPTY"),
    },
    "llama3_3b": {
        "base_url": os.getenv("LLAMA3_3B_BASE_URL", "http://localhost:8006/v1"),
        "api_key": os.getenv("LLAMA3_3B_API_KEY", "EMPTY"),
    },
    "llama3_8b": {
        "base_url": os.getenv("LLAMA3_8B_BASE_URL", "http://localhost:8007/v1"),
        "api_key": os.getenv("LLAMA3_8B_API_KEY", "EMPTY"),
    },
}


# Candidate pools ordered smallest -> largest so argmax tie-breaking naturally favors
# the smallest/cheapest model. Token costs are only active when lambda1 != 0.
MODEL_LIST = {
    "qwen3": {
        "type": ["qwen3_4b", "qwen3_8b", "qwen3_14b"],
        "model": [
            os.getenv("QWEN3_4B_MODEL", "Qwen/Qwen3-4B"),
            os.getenv("QWEN3_8B_MODEL", "Qwen/Qwen3-8B"),
            os.getenv("QWEN3_14B_MODEL", "Qwen/Qwen3-14B"),
        ],
        "extra_body": [
            NON_THINKING_EXTRA_BODY,
            NON_THINKING_EXTRA_BODY,
            NON_THINKING_EXTRA_BODY,
        ],
        # Relative per-1M-token costs (update if using cost-aware routing with lambda1 < 0)
        "input_cost": [0.04, 0.08, 0.14],
        "input_cache": [0.004, 0.008, 0.014],
        "output_cost": [0.12, 0.24, 0.42],
    },
    "llama3": {
        "type": ["llama3_1b", "llama3_3b", "llama3_8b"],
        "model": [
            os.getenv("LLAMA3_1B_MODEL", "meta-llama/Llama-3.2-1B-Instruct"),
            os.getenv("LLAMA3_3B_MODEL", "meta-llama/Llama-3.2-3B-Instruct"),
            os.getenv("LLAMA3_8B_MODEL", "meta-llama/Llama-3.1-8B-Instruct"),
        ],
        "extra_body": [None, None, None],
        # Relative per-1M-token costs (update if using cost-aware routing with lambda1 < 0)
        "input_cost": [0.01, 0.03, 0.08],
        "input_cache": [0.001, 0.003, 0.008],
        "output_cost": [0.03, 0.09, 0.24],
    },
    "mix2": {
        "type": ["llama3_1b", "qwen3_4b"],
        "model": [
            os.getenv("LLAMA3_1B_MODEL", "meta-llama/Llama-3.2-1B-Instruct"),
            os.getenv("QWEN3_4B_MODEL", "Qwen/Qwen3-4B"),
        ],
        "extra_body": [None, NON_THINKING_EXTRA_BODY],
        # Relative per-1M-token costs (4x ratio; active when lambda1 < 0)
        "input_cost": [0.01, 0.04],
        "input_cache": [0.001, 0.004],
        "output_cost": [0.03, 0.12],
    },
}


def build_reasoning_extra_body(effort: str):
    """Map reasoning effort string to vLLM extra_body (None for provider default)."""
    effort = (effort or "").lower()
    if effort in ("", "default"):
        return None
    if effort in ("off", "none"):
        return NON_THINKING_EXTRA_BODY
    return {"reasoning_effort": effort}


def build_eval_config(eval_reasoning_effort: str, eval_json_mode: bool):
    """Build (response_format, extra_body) for the judge model."""
    eval_response_format = {"type": "json_object"} if eval_json_mode else None
    eval_extra_body = build_reasoning_extra_body(eval_reasoning_effort)
    return eval_response_format, eval_extra_body


def build_user_extra_body(user_reasoning_effort: str):
    return build_reasoning_extra_body(user_reasoning_effort)
