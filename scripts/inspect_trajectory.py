"""Inspect a randomly chosen (or specified) MCTS trajectory with per-step checklist scores.

Examples:
    # Show a random MCTS trajectory from qwen-sharegpt-full (default)
    uv run inspect-trajectory

    # Show the MCTS-selected (winning) trajectory for a random or specific case
    uv run inspect-trajectory --mode selected
    uv run inspect-trajectory --case-id 0 --mode selected --show-siblings

    # Show a random trajectory that has a score drop or all-zero collapse
    uv run inspect-trajectory --mode drop
    uv run inspect-trajectory --mode collapse

    # Inspect trajectories scored by a rejudge output file (side-by-side with original judge & GT)
    uv run inspect-trajectory --rejudge-file results/rejudge_qwen4_35b_think_low_json.json
    uv run inspect-trajectory --rejudge-file results/rejudge_qwen4_35b_think_low_json.json --case-id 595
    uv run inspect-trajectory --rejudge-file results/rejudge_qwen4_35b_think_low_json.json -i

    # Inspect another results folder (e.g. qwen-jddc-full, qwen-meddg-full)
    uv run inspect-trajectory --results-dir results/qwen-meddg-full
"""

import argparse
import glob
import json
import os
import pickle
import random
import sys
import textwrap

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DIAL_ROUTER_ROOT = os.path.dirname(SCRIPT_DIR)
SRC_DIR = os.path.join(DIAL_ROUTER_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


class Style:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled

    def _wrap(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.enabled else text

    def bold(self, text: str) -> str:
        return self._wrap("1", text)

    def dim(self, text: str) -> str:
        return self._wrap("2", text)

    def green(self, text: str) -> str:
        return self._wrap("32", text)

    def yellow(self, text: str) -> str:
        return self._wrap("33", text)

    def red(self, text: str) -> str:
        return self._wrap("31", text)

    def cyan(self, text: str) -> str:
        return self._wrap("36", text)

    def magenta(self, text: str) -> str:
        return self._wrap("35", text)


def load_case(results_dir: str, case_id: int):
    mcts_path = os.path.join(results_dir, "mcts", f"{case_id}.pkl")
    judge_path = os.path.join(results_dir, "judge", f"{case_id}.json")
    train_path = os.path.join(results_dir, "train", f"{case_id}.json")

    with open(mcts_path, "rb") as f:
        mcts = pickle.load(f)
    with open(judge_path, "r", encoding="utf-8") as f:
        raw_judge = json.load(f)
    judge = {}
    for k, v in raw_judge.items():
        try:
            judge[k] = json.loads(v)
        except Exception:
            judge[k] = eval(v)

    train = None
    if os.path.exists(train_path):
        with open(train_path, "r", encoding="utf-8") as f:
            train = json.load(f)

    return mcts, judge, train


def get_available_case_ids(results_dir: str):
    mcts_dir = os.path.join(results_dir, "mcts")
    paths = glob.glob(os.path.join(mcts_dir, "*.pkl"))
    return sorted(int(os.path.basename(p).replace(".pkl", "")) for p in paths)


def get_leaf_keys(realizations: dict):
    keys = [k for k in realizations.keys() if k != ""]
    non_leaves = set()
    for k in keys:
        parts = k.split("__")
        for i in range(1, len(parts)):
            non_leaves.add("__".join(parts[:i]))
    leaves = [k for k in keys if k not in non_leaves]
    return leaves if leaves else keys


def find_matching_leaf(mcts: dict, judge: dict, mode: str) -> str | None:
    leaves = get_leaf_keys(mcts["realizations"])
    if mode == "random":
        return random.choice(leaves)

    random.shuffle(leaves)
    for leaf in leaves:
        parts = leaf.split("__")
        prev_scores = None
        for d in range(1, len(parts) + 1):
            k = "__".join(parts[:d])
            if k not in judge:
                continue
            cur_scores = judge[k]["checklist"]
            if prev_scores is not None:
                if mode == "collapse" and sum(prev_scores) >= 2 and sum(cur_scores) == 0:
                    return leaf
                if mode == "drop" and any(
                    c < p for p, c in zip(prev_scores, cur_scores)
                ):
                    return leaf
            prev_scores = cur_scores
    return None


def find_target_case_and_path(
    results_dir: str, case_ids: list[int], mode: str, case_id: int | None
):
    candidates = (
        [case_id] if case_id is not None else random.sample(case_ids, len(case_ids))
    )

    for cid in candidates:
        mcts, judge, train = load_case(results_dir, cid)
        if mode == "selected" and train:
            models = [str(t["model_id"]) for t in train if "model_id" in t]
            return cid, "__".join(models), mcts, judge, train

        leaf = find_matching_leaf(mcts, judge, mode)
        if leaf is not None:
            return cid, leaf, mcts, judge, train

    raise RuntimeError(f"No trajectory found matching mode='{mode}' in {results_dir}")


def format_score(val, style: Style) -> str:
    if val == 1 or val == 1.0:
        return style.green("1.0")
    if val == 0.5:
        return style.yellow("0.5")
    return style.red("0.0")


def format_change(prev_val, cur_val, style: Style) -> str:
    width = 18
    if prev_val is None:
        return " " * width
    if cur_val > prev_val:
        raw = f"↑({prev_val:g}→{cur_val:g})"
        return style.green(raw.ljust(width))
    if cur_val < prev_val:
        raw = f"↓({prev_val:g}→{cur_val:g}) DROP"
        return style.red(raw.ljust(width))
    return style.dim("=".ljust(width))


def indent_block(text: str, prefix: str = "    ") -> str:
    return "\n".join(prefix + line for line in text.splitlines())


def load_rejudge_data(rejudge_path: str):
    with open(rejudge_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    cfg = data.get("config", {})
    model_name = os.path.basename(str(cfg.get("model", "rejudge")).rstrip("/"))
    extra = cfg.get("extra_body") or {}
    if "reasoning_effort" in extra:
        judge_label = f"{model_name} (effort={extra['reasoning_effort']})"
    elif extra.get("chat_template_kwargs", {}).get("enable_thinking") is False:
        judge_label = f"{model_name} (nothink)"
    else:
        judge_label = model_name

    # Map case_id -> {node_key: pred_dict} and case_id -> final_node_key
    preds_by_case: dict[int, dict[str, dict]] = {}
    final_path_by_case: dict[int, str] = {}
    for p in data.get("predictions", []):
        cid = int(p["case_id"])
        node = p["node"]
        preds_by_case.setdefault(cid, {})[node] = p
        if p.get("is_final"):
            final_path_by_case[cid] = node

    # Fallback if is_final wasn't set
    for cid, nodes in preds_by_case.items():
        if cid not in final_path_by_case:
            final_path_by_case[cid] = max(nodes.keys(), key=lambda k: len(k.split("__")))

    # Load manual GT if available
    gt_by_case: dict[int, dict] = {}
    gt_file = cfg.get("gt_file") or os.path.join(SCRIPT_DIR, "manual_eval_gt.json")
    if gt_file and os.path.exists(gt_file):
        with open(gt_file, "r", encoding="utf-8") as f:
            for rec in json.load(f):
                gt_by_case[int(rec["case_id"])] = rec

    return {
        "label": judge_label,
        "results_dir": cfg.get("results_dir"),
        "preds_by_case": preds_by_case,
        "final_path_by_case": final_path_by_case,
        "gt_by_case": gt_by_case,
    }


def display_trajectory(
    case_id: int,
    path_key: str,
    mcts: dict,
    judge: dict,
    train: list | None,
    show_siblings: bool,
    style: Style,
    rejudge_info: dict | None = None,
):
    reals = mcts["realizations"]
    final_sess, orig_final_C, orig_final_done = reals[path_key]
    checklist = final_sess.case["checklist"]
    models = path_key.split("__")
    num_turns = len(models)

    selected_path = (
        "__".join(str(t["model_id"]) for t in train if "model_id" in t)
        if train
        else None
    )
    path_kind = "MCTS-selected" if path_key == selected_path else "MCTS branch"

    rejudge_nodes = (
        rejudge_info["preds_by_case"].get(case_id, {}) if rejudge_info else None
    )
    gt_rec = rejudge_info["gt_by_case"].get(case_id) if rejudge_info else None

    if rejudge_nodes and path_key in rejudge_nodes and rejudge_nodes[path_key]["ok"]:
        final_C = sum(rejudge_nodes[path_key]["checklist"])
        final_done = rejudge_nodes[path_key]["done"]
        judge_banner = f" | Judge: {rejudge_info['label']}"
        score_str = (
            f"Final Score: {final_C:g}/{len(checklist)} ({100 * final_C / max(1, len(checklist)):.1f}%) "
            f"[orig={orig_final_C:g}"
            + (f", gt={sum(gt_rec['gt_checklist']):g}" if gt_rec else "")
            + "]"
        )
    else:
        final_C = orig_final_C
        final_done = orig_final_done
        judge_banner = ""
        score_str = f"Final Score: {final_C:g}/{len(checklist)} ({100 * final_C / max(1, len(checklist)):.1f}%)"

    sep = "=" * 96
    subsep = "-" * 96

    print(style.bold(sep))
    print(
        style.bold(
            f"CASE {case_id} | Path: {path_key} ({path_kind}) | Turns: {num_turns}{judge_banner}\n"
            f"{score_str} | Final done: {final_done}"
        )
    )
    print(style.bold(sep))

    print(style.bold("\nCHECKLIST ITEMS:"))
    for idx, item in enumerate(checklist):
        wrapped = textwrap.fill(item, width=88, subsequent_indent="       ")
        print(f"  [{idx}] {wrapped}")

    prev_scores = None
    prev_sum = 0.0
    score_history = []
    orig_score_history = []

    for step in range(num_turns):
        turn_num = step + 1
        cur_key = "__".join(models[:turn_num])
        parent_key = "__".join(models[:step])
        model_id = int(models[step])

        user_utt = final_sess.history[2 * step][2]
        sys_utt = final_sess.history[2 * step + 1][2]
        next_user_utt = final_sess.history[2 * step + 2][2]

        orig_jobj = judge[cur_key]
        orig_scores = orig_jobj["checklist"]
        orig_done = orig_jobj["done"]
        orig_score_history.append(orig_scores)

        has_rejudge = bool(
            rejudge_nodes and cur_key in rejudge_nodes and rejudge_nodes[cur_key]["ok"]
        )
        if has_rejudge:
            cur_scores = rejudge_nodes[cur_key]["checklist"]
            cur_done = rejudge_nodes[cur_key]["done"]
            eval_title = f"REJUDGE ({rejudge_info['label']}) @ Turn {turn_num}"
        else:
            cur_scores = orig_scores
            cur_done = orig_done
            eval_title = f"JUDGE EVALUATION @ Turn {turn_num}"

        cur_sum = sum(cur_scores)
        delta = cur_sum - prev_sum
        score_history.append(cur_scores)

        print(f"\n{style.bold(subsep)}")
        print(
            style.bold(
                style.cyan(f"TURN {turn_num}/{num_turns}")
                + f"  |  Model: {style.magenta(str(model_id))}  |  Node: {cur_key}"
            )
        )
        print(style.bold(subsep))

        print(style.bold("  USER:"))
        print(indent_block(user_utt))

        print(style.bold(f"\n  ASSISTANT (model={model_id}):"))
        print(indent_block(sys_utt))

        print(
            style.dim("\n  NEXT USER REPLY (included in judge prompt for this turn):")
        )
        print(indent_block(next_user_utt))

        delta_str = (
            style.green(f"+{delta:g}")
            if delta > 0
            else (style.red(f"{delta:g}") if delta < 0 else "0")
        )
        collapse_warn = ""
        if prev_sum >= 2 and cur_sum == 0:
            collapse_warn = style.red("  *** ALL-ZERO COLLAPSE ***")

        orig_hdr = ""
        if has_rejudge:
            orig_hdr = f"  [orig={sum(orig_scores):g}, orig_done={orig_done}]"
            if turn_num == num_turns and gt_rec:
                orig_hdr = f"  [orig={sum(orig_scores):g}, gt={sum(gt_rec['gt_checklist']):g}, orig_done={orig_done}]"

        print(
            style.bold(
                f"\n  {eval_title}: "
                f"Total = {cur_sum:g}/{len(checklist)} (Δ = {delta_str}), "
                f"done = {cur_done}{orig_hdr}{collapse_warn}"
            )
        )

        is_final_turn = turn_num == num_turns
        for idx, (item, sc) in enumerate(zip(checklist, cur_scores)):
            p_sc = prev_scores[idx] if prev_scores is not None else None
            sc_str = format_score(sc, style)
            ch_str = format_change(p_sc, sc, style)

            cmp_tag = ""
            extra_indent = 0
            if has_rejudge:
                o_sc = orig_scores[idx]
                if is_final_turn and gt_rec:
                    g_sc = gt_rec["gt_checklist"][idx]
                    raw_cmp = f"[orig={o_sc:g} gt={g_sc:g}]"
                    if sc == g_sc and o_sc != g_sc:
                        cmp_tag = style.green(raw_cmp.ljust(17)) + " "
                    elif sc != g_sc:
                        cmp_tag = style.yellow(raw_cmp.ljust(17)) + " "
                    else:
                        cmp_tag = style.dim(raw_cmp.ljust(17)) + " "
                    extra_indent = 18
                else:
                    raw_cmp = f"[orig={o_sc:g}]"
                    cmp_tag = (
                        style.cyan(raw_cmp.ljust(11))
                        if sc != o_sc
                        else style.dim(raw_cmp.ljust(11))
                    ) + " "
                    extra_indent = 12

            prefix = f"    [{idx}] {sc_str}  {ch_str}  {cmp_tag}"
            col_indent = 31 + extra_indent
            wrapped_item = textwrap.fill(
                item,
                width=col_indent + 72,
                initial_indent=" " * col_indent,
                subsequent_indent=" " * col_indent,
            ).lstrip()
            print(f"{prefix}{wrapped_item}")

        if show_siblings:
            sib_lines = []
            for a in range(3):
                sk = f"{parent_key}__{a}" if parent_key else str(a)
                if sk in judge:
                    s_cl = judge[sk]["checklist"]
                    s_done = judge[sk]["done"]
                    q_val = mcts["Q"].get(parent_key, {}).get(a, None)
                    q_str = f", Q={q_val:.3f}" if q_val is not None else ""
                    marker = " <-- CHOSEN" if a == model_id else ""
                    sib_lines.append(
                        f"      model={a}: sum={sum(s_cl):4g}, done={s_done}{q_str}, vec={s_cl}{marker}"
                    )
            if sib_lines:
                print(style.dim("\n  SIBLING MODELS AT THIS STEP (original judge):"))
                for line in sib_lines:
                    print(line)

        prev_scores = cur_scores
        prev_sum = cur_sum

    # Summary progression table
    print(f"\n{style.bold(sep)}")
    print(style.bold(f"SCORE PROGRESSION SUMMARY (Case {case_id}, Path {path_key})"))
    print(style.bold(sep))
    for idx, item in enumerate(checklist):
        traj = " -> ".join(f"{row[idx]:g}" for row in score_history)
        final_s = format_score(score_history[-1][idx], style)
        short_item = textwrap.shorten(item, width=68, placeholder="...")
        if rejudge_nodes:
            orig_traj = " -> ".join(f"{row[idx]:g}" for row in orig_score_history)
            gt_part = f", gt={gt_rec['gt_checklist'][idx]:g}" if gt_rec else ""
            print(
                f"  [{idx}] new={final_s} (orig={orig_score_history[-1][idx]:g}{gt_part}) | "
                f"new:[{traj}] | orig:[{orig_traj}] | {short_item}"
            )
        else:
            print(f"  [{idx}] final={final_s} | [{traj}] | {short_item}")
    print(style.bold(sep))


def main():
    default_results = os.path.join(DIAL_ROUTER_ROOT, "results", "qwen-sharegpt-full")
    parser = argparse.ArgumentParser(
        description="Display a randomly chosen MCTS trajectory with per-step checklist scores."
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=default_results,
        help=f"Results directory containing mcts/, judge/, train/ (default: {default_results})",
    )
    parser.add_argument(
        "--rejudge-file",
        type=str,
        default=None,
        help="Optional JSON output file from `rejudge --output ...` to display new judge scores side-by-side with original & GT",
    )
    parser.add_argument(
        "--case-id",
        type=int,
        default=None,
        help="Specific case ID to inspect (default: random)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="random",
        choices=["random", "selected", "drop", "collapse"],
        help="Trajectory selection mode: random (any MCTS leaf branch, default), selected (winning train path), drop (has score drop), collapse (parent>=2 -> 0)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducible sampling",
    )
    parser.add_argument(
        "--show-siblings",
        action="store_true",
        help="Also show sibling candidate models' judge scores and MCTS Q-values at each step",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI color output",
    )
    parser.add_argument(
        "-i",
        "--interactive",
        action="store_true",
        help="Loop interactively: press Enter for another random trajectory, 'q' to quit",
    )
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    use_color = (not args.no_color) and sys.stdout.isatty()
    style = Style(enabled=use_color)

    rejudge_info = None
    results_dir = args.results_dir
    if args.rejudge_file:
        rejudge_info = load_rejudge_data(args.rejudge_file)
        if rejudge_info["results_dir"] and args.results_dir == default_results:
            results_dir = rejudge_info["results_dir"]
        case_ids = sorted(rejudge_info["final_path_by_case"].keys())
        if args.case_id is not None and args.case_id not in rejudge_info["final_path_by_case"]:
            print(
                f"Case {args.case_id} not found in {args.rejudge_file}. "
                f"Available cases: {case_ids}",
                file=sys.stderr,
            )
            sys.exit(1)
    else:
        case_ids = get_available_case_ids(results_dir)
        if not case_ids:
            print(
                f"No .pkl files found in {os.path.join(results_dir, 'mcts')}",
                file=sys.stderr,
            )
            sys.exit(1)

    remaining_rejudge = random.sample(case_ids, len(case_ids)) if rejudge_info else []

    while True:
        if rejudge_info:
            if args.case_id is not None:
                cid = args.case_id
            else:
                if not remaining_rejudge:
                    remaining_rejudge = random.sample(case_ids, len(case_ids))
                cid = remaining_rejudge.pop()
            path_key = rejudge_info["final_path_by_case"][cid]
            mcts, judge, train = load_case(results_dir, cid)
        else:
            cid, path_key, mcts, judge, train = find_target_case_and_path(
                results_dir, case_ids, args.mode, args.case_id
            )
        display_trajectory(
            cid,
            path_key,
            mcts,
            judge,
            train,
            args.show_siblings,
            style,
            rejudge_info=rejudge_info,
        )
        if not args.interactive or (
            args.case_id is not None and (rejudge_info is not None or args.mode == "selected")
        ):
            break
        try:
            ans = (
                input("\nPress Enter for next random trajectory (or 'q' to quit): ")
                .strip()
                .lower()
            )
        except (EOFError, KeyboardInterrupt):
            break
        if ans == "q":
            break


if __name__ == "__main__":
    main()
