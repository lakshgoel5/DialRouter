#!/usr/bin/env python3
"""Re-judge the 20 manually audited MCTS trajectories with another OpenAI-compatible judge model
and compare accuracy & stability side-by-side against the original Qwen3.8 27B judge.

Examples:
    # Print baseline metrics of the original judge without making API calls
    uv run rejudge --baseline-only

    # Re-judge final turns (20 calls) with a local vLLM / Ollama / SGLang server
    uv run rejudge --model Qwen/Qwen3-32B --base-url http://localhost:8000/v1 --show-diffs

    # Re-judge all 89 turns to measure both final accuracy and intermediate stability (collapses/drops)
    uv run rejudge --model gpt-4o --scope all-turns --output results/rejudge_gpt4o.json

    # Pass provider/vLLM extra kwargs (e.g. disable thinking)
    uv run rejudge --model Qwen/Qwen3-32B --base-url http://localhost:8000/v1 \\
        --extra-body '{"chat_template_kwargs": {"enable_thinking": false}}'
"""

import argparse
import ast
import json
import os
import pickle
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DIAL_ROUTER_ROOT = os.path.dirname(SCRIPT_DIR)
SRC_DIR = os.path.join(DIAL_ROUTER_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from openai import OpenAI  # noqa: E402
from task import ShareGPT  # noqa: E402


VALID_SCORES = {0, 0.5, 1, 0.0, 1.0}


def build_dialogue_str(sess) -> str:
    """Reproduce env.py's exact dialogue string formatting."""
    dial = ""
    for turn in sess.history:
        dial += "%s: %s " % (turn[0], turn[-1])
    return dial


def parse_judge_response(
    raw_text: str, expected_len: int, strip_fences: bool = False
) -> dict:
    """Parse judge output.

    By default (strip_fences=False), mirrors src/env.py's exact raw eval(output)
    (no <think> or markdown fence stripping). With strip_fences=True, extracts JSON
    from ```json ... ``` fences while still recording raw_eval_ok=False so you see
    whether src/env.py would fail unmodified.
    """
    text = raw_text.strip()
    raw_eval_ok = True
    try:
        obj = ast.literal_eval(text)
    except Exception:
        raw_eval_ok = False
        if not strip_fences:
            raise
        fence_match = re.search(
            r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL
        )
        candidate = fence_match.group(1) if fence_match else text
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            obj = ast.literal_eval(candidate)

    if not isinstance(obj, dict):
        raise ValueError(f"Parsed response is not a dict: {type(obj)}")

    cl = obj["checklist"]
    done = obj["done"]
    # Mirror env.py's sum(eval(output)['checklist']) check
    _ = sum(cl)

    len_ok = isinstance(cl, list) and len(cl) == expected_len
    scores_ok = isinstance(cl, list) and all(
        (not isinstance(v, bool)) and (v in VALID_SCORES) for v in cl
    )
    done_ok = (not isinstance(done, bool)) and (done in (0, 1))

    return {
        "checklist": list(cl),
        "done": done,
        "raw_eval_ok": raw_eval_ok,
        "len_ok": len_ok,
        "scores_ok": scores_ok,
        "done_ok": done_ok,
    }


def query_judge(
    client: OpenAI,
    model: str,
    prompt: str,
    expected_len: int,
    temperature: float,
    max_tokens: int,
    response_format: dict | None,
    extra_body: dict | None,
    strip_fences: bool,
    retries: int,
) -> dict:
    last_err = None
    last_raw = None
    last_reasoning = None
    attempts = 0
    t0 = time.perf_counter()

    for attempt in range(1, retries + 1):
        attempts = attempt
        try:
            # Exact same parameters as src/env.py query()
            kwargs = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "stop": None,
                "temperature": temperature,
                "top_p": 1.0,
                "frequency_penalty": 0.0,
                "presence_penalty": 0.0,
            }
            if response_format:
                kwargs["response_format"] = response_format
            if extra_body:
                kwargs["extra_body"] = extra_body

            resp = client.chat.completions.create(**kwargs)
            msg = resp.choices[0].message
            content = (msg.content or "").strip()
            last_raw = content
            last_reasoning = getattr(msg, "reasoning_content", None)
            parsed = parse_judge_response(
                content, expected_len, strip_fences=strip_fences
            )
            return {
                "ok": True,
                "checklist": parsed["checklist"],
                "done": parsed["done"],
                "raw_eval_ok": parsed["raw_eval_ok"],
                "len_ok": parsed["len_ok"],
                "scores_ok": parsed["scores_ok"],
                "done_ok": parsed["done_ok"],
                "raw": content,
                "reasoning_content": last_reasoning,
                "attempts": attempts,
                "latency_s": time.perf_counter() - t0,
                "error": None,
            }
        except Exception as e:
            last_err = str(e)
            if attempt < retries:
                time.sleep(min(2.0 * attempt, 6.0))

    return {
        "ok": False,
        "checklist": None,
        "done": None,
        "raw_eval_ok": False,
        "len_ok": False,
        "scores_ok": False,
        "done_ok": False,
        "raw": last_raw,
        "reasoning_content": last_reasoning,
        "attempts": attempts,
        "latency_s": time.perf_counter() - t0,
        "error": last_err,
    }


def compute_final_metrics(pred_by_case: dict, gt_records: list[dict]) -> dict:
    pairs = []
    done_correct = 0
    done_total = 0
    per_case_errors = []
    exact_trajectories = 0
    failed_cases = 0
    len_mismatches = 0
    invalid_score_cases = 0

    for rec in gt_records:
        cid = rec["case_id"]
        pred = pred_by_case.get(cid)
        if not pred or pred["checklist"] is None:
            failed_cases += 1
            continue

        p_cl = pred["checklist"]
        g_cl = rec["gt_checklist"]
        if len(p_cl) != len(g_cl):
            len_mismatches += 1
            continue
        if not all((not isinstance(v, bool)) and (v in VALID_SCORES) for v in p_cl):
            invalid_score_cases += 1

        pairs.extend(zip(p_cl, g_cl))

        if pred["done"] == rec["gt_done"]:
            done_correct += 1
        done_total += 1

        if p_cl == g_cl:
            exact_trajectories += 1
        per_case_errors.append(sum(p_cl) - sum(g_cl))

    n = len(pairs)
    if n == 0:
        return {
            "n_cases": 0,
            "failed_cases": failed_cases,
            "len_mismatches": len_mismatches,
            "invalid_score_cases": invalid_score_cases,
            "n_items": 0,
        }

    c = Counter(pairs)
    exact = sum(1 for p, g in pairs if p == g)
    within_half = sum(1 for p, g in pairs if abs(p - g) <= 0.5)
    full_flips = sum(1 for p, g in pairs if abs(p - g) == 1.0)

    p1 = [g for p, g in pairs if p == 1]
    p0 = [g for p, g in pairs if p == 0]
    g1 = [p for p, g in pairs if g == 1]
    g05 = [p for p, g in pairs if g == 0.5]

    return {
        "n_cases": len(gt_records) - failed_cases - len_mismatches,
        "failed_cases": failed_cases,
        "len_mismatches": len_mismatches,
        "invalid_score_cases": invalid_score_cases,
        "n_items": n,
        "exact_match": exact / n,
        "exact_count": exact,
        "within_05": within_half / n,
        "within_05_count": within_half,
        "full_flip_rate": full_flips / n,
        "full_flip_count": full_flips,
        "prec_1_exact": (sum(1 for g in p1 if g == 1) / len(p1)) if p1 else 0.0,
        "prec_1_n": len(p1),
        "lenient_1_as_05": sum(1 for g in p1 if g == 0.5),
        "hard_fp_1_as_0": sum(1 for g in p1 if g == 0),
        "prec_0_exact": (sum(1 for g in p0 if g == 0) / len(p0)) if p0 else 0.0,
        "prec_0_n": len(p0),
        "strict_0_as_05": sum(1 for g in p0 if g == 0.5),
        "hard_fn_0_as_1": sum(1 for g in p0 if g == 1),
        "recall_1": (sum(1 for p in g1 if p == 1) / len(g1)) if g1 else 0.0,
        "recall_1_n": len(g1),
        "recall_05": (sum(1 for p in g05 if p == 0.5) / len(g05)) if g05 else 0.0,
        "recall_05_n": len(g05),
        "done_acc": done_correct / done_total if done_total else 0.0,
        "done_correct": done_correct,
        "done_total": done_total,
        "exact_trajectories": exact_trajectories,
        "mean_signed_err": sum(per_case_errors) / len(per_case_errors),
        "mean_abs_err": sum(abs(e) for e in per_case_errors) / len(per_case_errors),
        "confusion": {
            f"pred={pv}": {f"gt={gv}": c[(pv, gv)] for gv in (1, 0.5, 0)}
            for pv in (1, 0.5, 0)
        },
    }


def compute_stability_metrics(turn_preds_by_case: dict, gt_records: list[dict]) -> dict:
    """Compute intermediate turn-by-turn stability metrics across all turns."""
    total_edges = 0
    neg_delta_edges = 0
    all_zero_collapses = 0
    item_drops = 0
    item_transitions = 0
    turn1_all_zero = 0
    total_turns = 0
    done_correct = 0

    for rec in gt_records:
        cid = rec["case_id"]
        turns = turn_preds_by_case.get(cid, [])
        prev = None
        for idx, t in enumerate(turns):
            cl = t["checklist"]
            if cl is None:
                prev = None
                continue
            total_turns += 1
            if t["done"] == t["true_done"]:
                done_correct += 1
            if idx == 0 and sum(cl) == 0:
                turn1_all_zero += 1
            if prev is not None:
                total_edges += 1
                if sum(cl) < sum(prev):
                    neg_delta_edges += 1
                if sum(prev) >= 2 and sum(cl) == 0:
                    all_zero_collapses += 1
                for p, c in zip(prev, cl):
                    item_transitions += 1
                    if c < p:
                        item_drops += 1
            prev = cl

    return {
        "total_turns": total_turns,
        "all_turns_done_acc": done_correct / total_turns if total_turns else 0.0,
        "all_turns_done_correct": done_correct,
        "total_edges": total_edges,
        "neg_delta_edges": neg_delta_edges,
        "neg_delta_rate": neg_delta_edges / total_edges if total_edges else 0.0,
        "all_zero_collapses": all_zero_collapses,
        "turn1_all_zero": turn1_all_zero,
        "item_drops": item_drops,
        "item_transitions": item_transitions,
        "item_drop_rate": item_drops / item_transitions if item_transitions else 0.0,
    }


def print_comparison_table(orig_m: dict, new_m: dict | None, new_label: str):
    def fmt_pct(v):
        return f"{100 * v:5.1f}%"

    if new_m is not None and new_m["n_items"] == 0:
        print(
            f"\n{new_label}: 0/{len(new_m) and (new_m['failed_cases'] + new_m['len_mismatches'])} "
            f"cases passed env.py parsing (parse_failures={new_m['failed_cases']}, "
            f"len_mismatches={new_m['len_mismatches']})."
        )
        return

    sep = "=" * 86
    print(f"\n{sep}")
    if new_m is None:
        print(f"FINAL-TURN METRICS vs MANUAL GROUND TRUTH ({orig_m['n_cases']} cases, {orig_m['n_items']} items)")
        print(sep)
        print(f"{'Metric':<42} | {'Orig Qwen3.8 27B':>18}")
        print("-" * 86)
    else:
        print(f"FINAL-TURN COMPARISON vs MANUAL GROUND TRUTH ({orig_m['n_cases']} cases, {orig_m['n_items']} items)")
        print(sep)
        print(f"{'Metric':<42} | {'Orig Qwen3.8 27B':>18} | {new_label[:20]:>20}")
        print("-" * 86)

    rows = [
        ("Exact match (1 / 0.5 / 0)", fmt_pct(orig_m["exact_match"]), fmt_pct(new_m["exact_match"]) if new_m else None),
        ("Within 0.5 of ground truth", fmt_pct(orig_m["within_05"]), fmt_pct(new_m["within_05"]) if new_m else None),
        ("Full 1.0 flips (1 <-> 0)", f"{orig_m['full_flip_count']}/{orig_m['n_items']} ({fmt_pct(orig_m['full_flip_rate'])})",
         f"{new_m['full_flip_count']}/{new_m['n_items']} ({fmt_pct(new_m['full_flip_rate'])})" if new_m else None),
        ("Precision of score=1 (truly 1)", f"{fmt_pct(orig_m['prec_1_exact'])} (n={orig_m['prec_1_n']})",
         f"{fmt_pct(new_m['prec_1_exact'])} (n={new_m['prec_1_n']})" if new_m else None),
        ("  ├─ Over-lenient (1 when true 0.5)", str(orig_m["lenient_1_as_05"]), str(new_m["lenient_1_as_05"]) if new_m else None),
        ("  └─ Hard FP (1 when true 0)", str(orig_m["hard_fp_1_as_0"]), str(new_m["hard_fp_1_as_0"]) if new_m else None),
        ("Recall of true=1", f"{fmt_pct(orig_m['recall_1'])} (n={orig_m['recall_1_n']})",
         f"{fmt_pct(new_m['recall_1'])} (n={new_m['recall_1_n']})" if new_m else None),
        ("Recall of true=0.5 (partial credit)", f"{fmt_pct(orig_m['recall_05'])} (n={orig_m['recall_05_n']})",
         f"{fmt_pct(new_m['recall_05'])} (n={new_m['recall_05_n']})" if new_m else None),
        ("Hard FN (0 when true 1)", str(orig_m["hard_fn_0_as_1"]), str(new_m["hard_fn_0_as_1"]) if new_m else None),
        ("Strict (0 when true 0.5)", str(orig_m["strict_0_as_05"]), str(new_m["strict_0_as_05"]) if new_m else None),
        ("Done flag accuracy", f"{orig_m['done_correct']}/{orig_m['done_total']} ({fmt_pct(orig_m['done_acc'])})",
         f"{new_m['done_correct']}/{new_m['done_total']} ({fmt_pct(new_m['done_acc'])})" if new_m else None),
        ("Exact trajectories (all items exact)", f"{orig_m['exact_trajectories']}/{orig_m['n_cases']}",
         f"{new_m['exact_trajectories']}/{new_m['n_cases']}" if new_m else None),
        ("Mean signed score error (pred - gt)", f"{orig_m['mean_signed_err']:+.2f}", f"{new_m['mean_signed_err']:+.2f}" if new_m else None),
        ("Mean absolute score error (MAE)", f"{orig_m['mean_abs_err']:.2f}", f"{new_m['mean_abs_err']:.2f}" if new_m else None),
        ("env.py parse failures / len mismatches", f"{orig_m['failed_cases']} / {orig_m['len_mismatches']}",
         f"{new_m['failed_cases']} / {new_m['len_mismatches']}" if new_m else None),
    ]

    for label, v_orig, v_new in rows:
        if new_m is None:
            print(f"{label:<42} | {v_orig:>18}")
        else:
            print(f"{label:<42} | {v_orig:>18} | {v_new:>20}")
    print(sep)


def print_stability_table(orig_s: dict, new_s: dict | None, new_label: str):
    def fmt_pct(v):
        return f"{100 * v:5.1f}%"

    sep = "=" * 86
    print(f"\n{sep}")
    print(f"INTERMEDIATE TURN-BY-TURN STABILITY ({orig_s['total_turns']} turns, {orig_s['total_edges']} parent->child edges)")
    print(sep)
    if new_s is None:
        print(f"{'Metric':<42} | {'Orig Qwen3.8 27B':>18}")
    else:
        print(f"{'Metric':<42} | {'Orig Qwen3.8 27B':>18} | {new_label[:20]:>20}")
    print("-" * 86)

    rows = [
        ("All-turns done accuracy", f"{orig_s['all_turns_done_correct']}/{orig_s['total_turns']} ({fmt_pct(orig_s['all_turns_done_acc'])})",
         f"{new_s['all_turns_done_correct']}/{new_s['total_turns']} ({fmt_pct(new_s['all_turns_done_acc'])})" if new_s else None),
        ("Negative reward edges (C_t < prev_C)", f"{orig_s['neg_delta_edges']}/{orig_s['total_edges']} ({fmt_pct(orig_s['neg_delta_rate'])})",
         f"{new_s['neg_delta_edges']}/{new_s['total_edges']} ({fmt_pct(new_s['neg_delta_rate'])})" if new_s else None),
        ("All-zero collapses (parent>=2 -> 0)", str(orig_s["all_zero_collapses"]), str(new_s["all_zero_collapses"]) if new_s else None),
        ("Turn-1 all-zero outputs", str(orig_s["turn1_all_zero"]), str(new_s["turn1_all_zero"]) if new_s else None),
        ("Item score drops (child < parent)", f"{orig_s['item_drops']}/{orig_s['item_transitions']} ({fmt_pct(orig_s['item_drop_rate'])})",
         f"{new_s['item_drops']}/{new_s['item_transitions']} ({fmt_pct(new_s['item_drop_rate'])})" if new_s else None),
    ]
    for label, v_orig, v_new in rows:
        if new_s is None:
            print(f"{label:<42} | {v_orig:>18}")
        else:
            print(f"{label:<42} | {v_orig:>18} | {v_new:>20}")
    print(sep)


def print_diffs(gt_records: list[dict], new_final_by_case: dict, checklists_by_case: dict):
    print("\n=== PER-ITEM DIFFS vs MANUAL GROUND TRUTH ===")
    fixed = regressed = both_wrong = 0
    for rec in gt_records:
        cid = rec["case_id"]
        pred = new_final_by_case.get(cid)
        if not pred or pred["checklist"] is None:
            print(f"  CASE {cid}: FAILED ({pred.get('error') if pred else 'missing'})")
            continue
        if len(pred["checklist"]) != len(rec["gt_checklist"]):
            print(
                f"  CASE {cid}: LEN_MISMATCH (got {len(pred['checklist'])}, "
                f"expected {len(rec['gt_checklist'])}, checklist={pred['checklist']})"
            )
            continue
        cl = checklists_by_case[cid]
        for idx, (gt, orig, new) in enumerate(zip(rec["gt_checklist"], rec["orig_judge_checklist"], pred["checklist"])):
            if orig == gt and new == gt:
                continue
            if orig != gt and new == gt:
                tag = "FIXED    "
                fixed += 1
            elif orig == gt and new != gt:
                tag = "REGRESSED"
                regressed += 1
            else:
                tag = "BOTH_DIFF"
                both_wrong += 1
            short = cl[idx][:85] + ("..." if len(cl[idx]) > 85 else "")
            print(f"  [{tag}] Case {cid:3d} item[{idx}]: GT={gt:3g} | Orig={orig:3g} | New={new:3g} | {short}")
    print(f"\nSummary vs Orig: FIXED={fixed}, REGRESSED={regressed}, BOTH_DIFF={both_wrong} (Net exact gain: {fixed - regressed:+d})")


def main():
    default_gt = os.path.join(SCRIPT_DIR, "manual_eval_gt.json")
    default_results = os.path.join(DIAL_ROUTER_ROOT, "results", "qwen-sharegpt-full")

    parser = argparse.ArgumentParser(
        description="Re-judge the 20 manually audited MCTS trajectories with another model and compare vs Qwen3.8 27B."
    )
    parser.add_argument("--model", type=str, default=None, help="Judge model name for OpenAI-compatible API")
    parser.add_argument("--base-url", type=str, default=os.environ.get("OPENAI_BASE_URL"), help="OpenAI-compatible base URL (or env OPENAI_BASE_URL)")
    parser.add_argument("--api-key", type=str, default=os.environ.get("OPENAI_API_KEY"), help="API key (or env OPENAI_API_KEY; defaults to 'EMPTY' if --base-url is set)")
    parser.add_argument("--gt-file", type=str, default=default_gt, help=f"Manual ground-truth JSON file (default: {default_gt})")
    parser.add_argument("--results-dir", type=str, default=default_results, help=f"Results dir with mcts/ and judge/ (default: {default_results})")
    parser.add_argument("--scope", choices=["final", "all-turns"], default="final", help="Re-judge only final turn (20 calls) or every turn (89 calls)")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0)")
    parser.add_argument("--max-tokens", type=int, default=512, help="Max completion tokens (default: 512, matching run_mcts.py)")
    parser.add_argument("--response-format", choices=["none", "json"], default="none", help="Set 'json' to pass response_format={'type': 'json_object'} (vLLM guided JSON)")
    parser.add_argument("--strip-fences", action="store_true", help="Fallback to stripping ```json ... ``` fences when raw env.py parse fails (still reports raw parse failures)")
    parser.add_argument("--extra-body", type=str, default=None, help="Optional JSON string passed as extra_body to chat.completions.create")
    parser.add_argument("--concurrency", type=int, default=4, help="Parallel API requests (default: 4)")
    parser.add_argument("--retries", type=int, default=3, help="Retries per call on API/parse failure (default: 3)")
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP timeout in seconds (default: 120)")
    parser.add_argument("--case-ids", type=int, nargs="*", default=None, help="Optional subset of case IDs to run")
    parser.add_argument("--show-diffs", action="store_true", help="Print per-item FIXED / REGRESSED / BOTH_DIFF comparison vs manual GT")
    parser.add_argument("--output", type=str, default=None, help="Save full predictions and metrics to JSON")
    parser.add_argument("--baseline-only", action="store_true", help="Only print original judge baseline metrics (no API calls)")
    args = parser.parse_args()

    if not args.baseline_only and not args.model:
        parser.error("--model is required unless --baseline-only is passed")

    with open(args.gt_file, "r", encoding="utf-8") as f:
        gt_records = json.load(f)

    if args.case_ids:
        wanted = set(args.case_ids)
        gt_records = [r for r in gt_records if r["case_id"] in wanted]
        if not gt_records:
            print(f"No matching case IDs found in {args.gt_file}", file=sys.stderr)
            sys.exit(1)

    extra_body = json.loads(args.extra_body) if args.extra_body else None
    response_format = {"type": "json_object"} if args.response_format == "json" else None
    max_tokens = args.max_tokens

    task = ShareGPT(dataset=[])

    # Load dialogues, checklists, and original judge outputs for all target cases
    orig_final_by_case = {}
    orig_turns_by_case = {}
    checklists_by_case = {}
    jobs = []

    for rec in gt_records:
        cid = rec["case_id"]
        path_key = rec["path"]
        with open(os.path.join(args.results_dir, "mcts", f"{cid}.pkl"), "rb") as f:
            mcts = pickle.load(f)
        with open(os.path.join(args.results_dir, "judge", f"{cid}.json"), "r", encoding="utf-8") as f:
            raw_judge = json.load(f)

        reals = mcts["realizations"]
        parts = path_key.split("__")
        checklists_by_case[cid] = reals[path_key][0].case["checklist"]

        orig_final_obj = json.loads(raw_judge[path_key])
        orig_final_by_case[cid] = {
            "checklist": orig_final_obj["checklist"],
            "done": orig_final_obj["done"],
        }

        orig_turn_list = []
        turn_depths = range(1, len(parts) + 1) if args.scope == "all-turns" else [len(parts)]
        for d in range(1, len(parts) + 1):
            tk = "__".join(parts[:d])
            sess = reals[tk][0]
            true_done = 1 if "<End of Conversation>" in sess.history[-1][2] else 0
            oj = json.loads(raw_judge[tk])
            orig_turn_list.append({
                "turn": d,
                "node": tk,
                "checklist": oj["checklist"],
                "done": oj["done"],
                "true_done": true_done,
            })
            if d in turn_depths:
                dial = build_dialogue_str(sess)
                prompt = task.get_eval_prompt(sess.case, dial)
                jobs.append({
                    "case_id": cid,
                    "turn": d,
                    "is_final": (d == len(parts)),
                    "node": tk,
                    "expected_len": len(sess.case["checklist"]),
                    "true_done": true_done,
                    "prompt": prompt,
                })
        orig_turns_by_case[cid] = orig_turn_list

    orig_final_metrics = compute_final_metrics(orig_final_by_case, gt_records)
    orig_stab_metrics = compute_stability_metrics(orig_turns_by_case, gt_records)

    if args.baseline_only:
        print_comparison_table(orig_final_metrics, None, "")
        print_stability_table(orig_stab_metrics, None, "")
        return

    api_key = args.api_key or ("EMPTY" if args.base_url else None)
    if not api_key:
        parser.error("Provide --api-key or set OPENAI_API_KEY (or pass --base-url for a local server)")

    client = OpenAI(base_url=args.base_url, api_key=api_key, timeout=args.timeout)

    print(
        f"Re-judging {len(jobs)} evaluations ({len(gt_records)} cases, scope={args.scope}) "
        f"with model={args.model}..."
    )

    results = []
    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        fut_to_job = {
            ex.submit(
                query_judge,
                client,
                args.model,
                job["prompt"],
                job["expected_len"],
                args.temperature,
                max_tokens,
                response_format,
                extra_body,
                args.strip_fences,
                args.retries,
            ): job
            for job in jobs
        }
        done_count = 0
        for fut in as_completed(fut_to_job):
            job = fut_to_job[fut]
            res = fut.result()
            done_count += 1
            if res["ok"]:
                fence_note = " [fenced]" if not res["raw_eval_ok"] else ""
                status = f"OK{fence_note}"
            else:
                preview = repr((res["raw"] or "")[:80])
                status = f"FAIL ({res['error']} | raw={preview})"
            print(
                f"  [{done_count:2d}/{len(jobs)}] Case {job['case_id']:3d} T{job['turn']} ({job['node']}) -> "
                f"{status} ({res['latency_s']:.2f}s, attempts={res['attempts']})"
            )
            results.append({**{k: v for k, v in job.items() if k != "prompt"}, **res})

    total_time = time.perf_counter() - t_start

    # Organize predictions
    new_final_by_case = {}
    new_turns_by_case = {rec["case_id"]: [] for rec in gt_records}
    for r in sorted(results, key=lambda x: (x["case_id"], x["turn"])):
        new_turns_by_case[r["case_id"]].append(r)
        if r["is_final"]:
            new_final_by_case[r["case_id"]] = r

    new_final_metrics = compute_final_metrics(new_final_by_case, gt_records)
    n_ok = sum(1 for r in results if r["ok"])
    n_raw_ok = sum(1 for r in results if r["ok"] and r["raw_eval_ok"])
    n_len_bad = sum(1 for r in results if r["ok"] and not r["len_ok"])
    n_score_bad = sum(1 for r in results if r["ok"] and not r["scores_ok"])
    n_retries = sum(r["attempts"] - 1 for r in results)
    avg_lat = sum(r["latency_s"] for r in results) / len(results)

    print(
        f"\nCompleted {n_ok}/{len(results)} calls in {total_time:.1f}s "
        f"(raw_env_eval_ok={n_raw_ok}/{len(results)}, avg latency={avg_lat:.2f}s, "
        f"total retries={n_retries}, len_mismatches={n_len_bad}, invalid_scores={n_score_bad})"
    )

    label = args.model
    print_comparison_table(orig_final_metrics, new_final_metrics, label)

    new_stab_metrics = None
    if args.scope == "all-turns":
        new_stab_metrics = compute_stability_metrics(new_turns_by_case, gt_records)
        print_stability_table(orig_stab_metrics, new_stab_metrics, label)

    if args.show_diffs:
        print_diffs(gt_records, new_final_by_case, checklists_by_case)

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        payload = {
            "config": {
                "model": args.model,
                "base_url": args.base_url,
                "scope": args.scope,
                "temperature": args.temperature,
                "max_tokens": max_tokens,
                "extra_body": extra_body,
                "results_dir": args.results_dir,
                "gt_file": args.gt_file,
            },
            "runtime": {
                "total_calls": len(results),
                "ok_calls": n_ok,
                "total_retries": n_retries,
                "total_time_s": total_time,
                "avg_latency_s": avg_lat,
            },
            "orig_final_metrics": orig_final_metrics,
            "new_final_metrics": new_final_metrics,
            "orig_stability_metrics": orig_stab_metrics,
            "new_stability_metrics": new_stab_metrics,
            "predictions": results,
        }
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\nSaved detailed results to {args.output}")


if __name__ == "__main__":
    main()
