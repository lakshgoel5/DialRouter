import os
import httpx
import torch
import random
import argparse
import tiktoken
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from loguru import logger
from openai import OpenAI
from itertools import count
from datetime import datetime
from env import Env
from utils import *
from task import create_task
from mcts import MCTS
from config import API, MODEL_LIST, build_eval_config, build_user_extra_body


def setup_seed(seed):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def _read_existing_mcts_metrics(conv_out, case):
    conversation = json2dict(conv_out)
    turns = len(conversation) - 1
    checkscore = conversation[-2]['reward']
    sr = checkscore / len(case['checklist'])
    return turns, sr


def run_single_case(
    case_id,
    env_factory,
    enc,
    num_MCTS_sims,
    num_models,
    Q_0,
    cuct,
    gamma,
    max_depth,
    lambda1,
    tid,
    split='train',
    input_cost=None,
    input_cache=None,
    output_cost=None,
    show_inner_pbar=True,
):
    mcts_out = f'results/{tid}/mcts/{case_id}.pkl'
    if os.path.exists(mcts_out):
        return case_id, None, None

    env = env_factory()
    prev_C = 0
    checkscore = 0
    done = 0
    logger.info('================tuple:{}===================='.format(case_id))
    state = env.reset(case_id)
    dialog_planner = MCTS(
        env=env,
        num_models=num_models,
        Q_0=Q_0,
        cuct=cuct,
        gamma=gamma,
        max_depth=max_depth,
        enc=enc,
        lambda1=lambda1,
        input_cost=input_cost,
        input_cache=input_cache,
        output_cost=output_cost,
    )
    for t in count():
        sim_iter = tqdm(range(num_MCTS_sims)) if show_inner_pbar else range(num_MCTS_sims)
        for _ in sim_iter:
            dialog_planner.search(state, prev_C, checkscore, done)
        mcts_policy = dialog_planner.get_action_prob(state, prev_C, checkscore, done)
        prev_C = checkscore
        action = np.argmax(mcts_policy)
        state, checkscore, done = env.step(action)
        if done:
            break
    conversation = env.conversation_all
    turns = t + 1
    sr = checkscore / len(env.state.case['checklist'])
    # Save mcts_out last so its presence guarantees all outputs for case_id are complete
    env.save_dia(f'results/{tid}/realization/dia-{case_id}.pkl')
    env.save_judge(f'results/{tid}/judge/{case_id}.json')
    dict2json(conversation, f'results/{tid}/{split}/{case_id}.json')
    dialog_planner.save_mcts(mcts_out)
    return case_id, turns, sr


def mcts(
    env_factory,
    dataset,
    num_cases,
    num_MCTS_sims=10,
    num_models=2,
    Q_0=0.25,
    cuct=1.0,
    gamma=0.99,
    max_depth=3,
    lambda1=0,
    tid=0,
    split='train',
    num_workers=1,
    input_cost=None,
    input_cache=None,
    output_cost=None,
):
    AT = 0.0
    SR = 0.0
    processed = 0
    failed = 0
    if lambda1 != 0 and not os.environ.get("TIKTOKEN_CACHE_DIR"):
        local_tt_cache = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "tiktoken_cache")
        if os.path.isdir(local_tt_cache):
            os.environ["TIKTOKEN_CACHE_DIR"] = local_tt_cache
    enc = tiktoken.get_encoding("cl100k_base") if lambda1 != 0 else None

    pending_ids = []
    skipped_ids = []
    for cid in range(num_cases):
        mcts_out = f'results/{tid}/mcts/{cid}.pkl'
        conv_out = f'results/{tid}/{split}/{cid}.json'
        if os.path.exists(mcts_out) and os.path.exists(conv_out):
            turns, sr = _read_existing_mcts_metrics(conv_out, dataset[cid])
            AT += turns
            SR += sr
            skipped_ids.append(cid)
        else:
            pending_ids.append(cid)

    skipped = len(skipped_ids)
    if skipped > 0:
        logger.info(f'Resuming {tid}: skipping {skipped} completed cases, {len(pending_ids)} remaining')

    if num_workers <= 1:
        for case_id in tqdm(pending_ids):
            try:
                _, turns, sr = run_single_case(
                    case_id=case_id,
                    env_factory=env_factory,
                    enc=enc,
                    num_MCTS_sims=num_MCTS_sims,
                    num_models=num_models,
                    Q_0=Q_0,
                    cuct=cuct,
                    gamma=gamma,
                    max_depth=max_depth,
                    lambda1=lambda1,
                    tid=tid,
                    split=split,
                    input_cost=input_cost,
                    input_cache=input_cache,
                    output_cost=output_cost,
                    show_inner_pbar=True,
                )
                if turns is not None:
                    AT += turns
                    SR += sr
                    processed += 1
            except Exception as e:
                failed += 1
                logger.exception(f'Case {case_id} failed: {e}')
    elif pending_ids:
        logger.info(f'Starting ThreadPoolExecutor with {num_workers} workers for {len(pending_ids)} cases')
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = {
                executor.submit(
                    run_single_case,
                    case_id=cid,
                    env_factory=env_factory,
                    enc=enc,
                    num_MCTS_sims=num_MCTS_sims,
                    num_models=num_models,
                    Q_0=Q_0,
                    cuct=cuct,
                    gamma=gamma,
                    max_depth=max_depth,
                    lambda1=lambda1,
                    tid=tid,
                    split=split,
                    input_cost=input_cost,
                    input_cache=input_cache,
                    output_cost=output_cost,
                    show_inner_pbar=False,
                ): cid
                for cid in pending_ids
            }
            pbar = tqdm(as_completed(futures), total=len(pending_ids), desc=f'MCTS ({num_workers}w)')
            for fut in pbar:
                cid = futures[fut]
                try:
                    _, turns, sr = fut.result()
                    if turns is not None:
                        AT += turns
                        SR += sr
                        processed += 1
                        done_total = skipped + processed
                        pbar.set_postfix(AT=f'{AT / done_total:.2f}', SR=f'{SR / done_total:.3f}', fail=failed)
                except Exception as e:
                    failed += 1
                    logger.exception(f'Case {cid} failed: {e}')

    total_ok = skipped + processed
    if total_ok > 0:
        logger.info(
            f'MCTS [{split}] ({processed} done, {skipped} skipped, {failed} failed). '
            f'AT: {AT / total_ok:.4f}, SR: {SR / total_ok:.4f}'
        )
        with open(f'results/{tid}/summary.done', 'w', encoding='utf-8') as f:
            f.write(
                f'split={split} ok={total_ok} failed={failed} '
                f'AT={AT / total_ok:.4f} SR={SR / total_ok:.4f}\n'
            )


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument('--seed', type=int, default=42)
    args.add_argument('--user_type', type=str, default='user')
    args.add_argument('--eval_type', type=str, default='judge')
    args.add_argument('--user_model', type=str, default=None, help='Defaults to --eval_model (reuses judge model per DialRouter paper)')
    args.add_argument('--eval_model', type=str, default='Qwen/Qwen4-35B-A3B')
    args.add_argument('--system_set', type=str, default='qwen3', choices=list(MODEL_LIST.keys()))
    args.add_argument("--temperature", type=float, default=0.0)
    args.add_argument('--max_turn', type=int, default=8)
    args.add_argument("--max_new_tokens", type=int, default=512)
    args.add_argument('--eval_max_tokens', type=int, default=2048)
    args.add_argument('--eval_reasoning_effort', type=str, default='low', choices=['default', 'off', 'none', 'low', 'high', 'xhigh'])
    args.add_argument('--eval_json_mode', action=argparse.BooleanOptionalAction, default=True)
    args.add_argument('--user_max_tokens', type=int, default=2048)
    args.add_argument('--user_reasoning_effort', type=str, default='low', choices=['default', 'off', 'none', 'low', 'high', 'xhigh'])
    args.add_argument('--task', type=str, default='sharegpt', choices=['meddg', 'jddc', 'sharegpt'])
    args.add_argument('--split', type=str, default='train', choices=['train', 'test'])
    args.add_argument('--num_MCTS_sims', type=int, default=10)
    args.add_argument('--Q_0', type=float, default=0.25)
    args.add_argument('--cuct', type=float, default=2)
    args.add_argument('--max_depth', type=int, default=8)
    args.add_argument('--gamma', type=float, default=0.999)
    args.add_argument('--lambda1', type=float, default=0.0)
    args.add_argument('--run_id', type=str, default=None, help='Optional fixed run ID (enables resume)')
    args.add_argument('--num_workers', type=int, default=1, help='Number of concurrent worker threads in the pool')
    args.add_argument('--max_cases', type=int, default=None, help='Optional cap on number of cases to run (e.g. 3 for smoke testing)')
    args = args.parse_args()
    logger.info(vars(args))


    setup_seed(args.seed)
    if args.run_id:
        tid = args.run_id
    else:
        tid = datetime.now().strftime("%Y%m%d%H%M%S")
        tid = f'{args.system_set}-{args.task}-{tid}'
    os.makedirs('results', exist_ok=True)
    os.makedirs(f'results/{tid}/{args.split}', exist_ok=True)
    os.makedirs(f'results/{tid}/realization', exist_ok=True)
    os.makedirs(f'results/{tid}/mcts', exist_ok=True)
    os.makedirs(f'results/{tid}/judge', exist_ok=True)
    logger.add(f'logs/log-{tid}.log')


    pool = MODEL_LIST[args.system_set]
    http_limits = httpx.Limits(
        max_connections=max(100, args.num_workers * 4),
        max_keepalive_connections=max(20, args.num_workers * 2),
    )

    def make_client(api_type):
        return OpenAI(
            base_url=API[api_type]['base_url'],
            api_key=API[api_type]['api_key'],
            http_client=httpx.Client(limits=http_limits, timeout=300.0),
        )

    user_client = make_client(args.user_type)
    eval_client = make_client(args.eval_type)
    system_clients = [make_client(api_type) for api_type in pool['type']]

    eval_response_format, eval_extra_body = build_eval_config(
        args.eval_reasoning_effort, args.eval_json_mode
    )
    user_model = args.user_model or args.eval_model
    user_extra_body = build_user_extra_body(args.user_reasoning_effort)

    dataset = read_json(f'data/{args.task}_{args.split}.jsonl')
    task_obj = create_task(dataset, args.task)

    def make_env():
        return Env(
            task=task_obj,
            user_client=user_client,
            user_model=user_model,
            eval_client=eval_client,
            eval_model=args.eval_model,
            system_clients=system_clients,
            system_models=pool['model'],
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
            max_turn=args.max_turn,
            eval_max_tokens=args.eval_max_tokens,
            eval_response_format=eval_response_format,
            eval_extra_body=eval_extra_body,
            system_extra_bodies=pool.get('extra_body'),
            user_max_tokens=args.user_max_tokens,
            user_extra_body=user_extra_body,
        )

    num_cases = min(len(task_obj.dataset), args.max_cases) if args.max_cases is not None else len(task_obj.dataset)

    mcts(
        env_factory=make_env,
        dataset=dataset,
        num_cases=num_cases,
        num_MCTS_sims=args.num_MCTS_sims,
        num_models=len(pool['model']),
        Q_0=args.Q_0,
        cuct=args.cuct,
        gamma=args.gamma,
        max_depth=args.max_depth,
        lambda1=args.lambda1,
        tid=tid,
        split=args.split,
        num_workers=args.num_workers,
        input_cost=pool.get('input_cost'),
        input_cache=pool.get('input_cache'),
        output_cost=pool.get('output_cost'),
    )
