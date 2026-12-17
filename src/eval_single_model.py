import os
import httpx
import random
import argparse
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
from config import API, MODEL_LIST, build_eval_config, build_user_extra_body


def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def _read_existing_eval_metrics(test_out, case):
    conversation = json2dict(test_out)
    turns = len(conversation) - 1
    checkscore = conversation[-2]['reward']
    sr = checkscore / len(case['checklist'])
    return turns, sr


def eval_single_case(test_id, env_factory, model_id, tid):
    test_out = f'results/{tid}/test/{test_id}.json'
    if os.path.exists(test_out):
        return test_id, None, None, True

    testenv = env_factory()
    logger.info('================test tuple:{}===================='.format(test_id))
    testenv.reset(test_id)
    for t in count():
        _, checkscore, done = testenv.step(model_id)
        if done:
            break

    conversation = testenv.conversation_all
    turns = t + 1
    sr = checkscore / len(testenv.state.case['checklist'])
    # Save test_out last so its presence guarantees all outputs for test_id are complete
    testenv.save_dia(f'results/{tid}/realization/dia-{test_id}.pkl')
    testenv.save_judge(f'results/{tid}/judge/{test_id}.json')
    dict2json(conversation, test_out)
    return test_id, turns, sr, False


def evaluate_fixed_model(env_factory, testset, model_id, model_name, tid, num_workers=1):
    num_cases = len(testset)
    pending_ids = []
    skipped_ids = []
    AT = 0.0
    SR = 0.0

    for test_id in range(num_cases):
        test_out = f'results/{tid}/test/{test_id}.json'
        if os.path.exists(test_out):
            turns, sr = _read_existing_eval_metrics(test_out, testset[test_id])
            AT += turns
            SR += sr
            skipped_ids.append(test_id)
        else:
            pending_ids.append(test_id)

    if skipped_ids:
        logger.info(
            f'Resuming {tid}: skipping {len(skipped_ids)} completed cases, {len(pending_ids)} remaining'
        )

    processed = 0
    failed = 0

    if num_workers <= 1:
        for test_id in tqdm(pending_ids, desc=f'Single {tid}'):
            try:
                _, turns, sr, _ = eval_single_case(test_id, env_factory, model_id, tid)
                AT += turns
                SR += sr
                processed += 1
            except Exception as e:
                failed += 1
                logger.exception(f'Test case {test_id} failed: {e}')
    elif pending_ids:
        logger.info(f'Starting ThreadPoolExecutor with {num_workers} workers for {len(pending_ids)} cases')
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = {
                executor.submit(eval_single_case, test_id, env_factory, model_id, tid): test_id
                for test_id in pending_ids
            }
            pbar = tqdm(total=len(pending_ids), desc=f'Single {tid} ({num_workers}w)')
            for future in as_completed(futures):
                cid = futures[future]
                try:
                    _, turns, sr, _ = future.result()
                    AT += turns
                    SR += sr
                    processed += 1
                except Exception as e:
                    failed += 1
                    logger.exception(f'Test case {cid} failed: {e}')
                done_total = len(skipped_ids) + processed
                if done_total > 0:
                    pbar.set_postfix(AT=f'{AT / done_total:.2f}', SR=f'{SR / done_total:.3f}', fail=failed)
                pbar.update(1)
            pbar.close()

    total_ok = len(skipped_ids) + processed
    avg_at = AT / total_ok if total_ok else 0.0
    avg_sr = SR / total_ok if total_ok else 0.0
    logger.info(
        f'SingleModel [{tid}] model_id={model_id} ({model_name}) '
        f'({processed} done, {len(skipped_ids)} skipped, {failed} failed). '
        f'AT: {avg_at:.4f}, SR: {avg_sr:.4f}'
    )

    done_marker = f'results/{tid}/summary.done'
    with open(done_marker, 'w', encoding='utf-8') as f:
        f.write(
            f'run_id={tid} model_id={model_id} model={model_name} '
            f'ok={total_ok} failed={failed} AT={avg_at:.4f} SR={avg_sr:.4f}\n'
        )


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('--seed', type=int, default=42)
    args.add_argument('--user_type', type=str, default='user')
    args.add_argument('--eval_type', type=str, default='judge')
    args.add_argument('--user_model', type=str, default=None, help='Defaults to --eval_model')
    args.add_argument('--eval_model', type=str, default='Qwen/Qwen4-35B-A3B')
    args.add_argument('--system_set', type=str, default='qwen3', choices=list(MODEL_LIST.keys()))
    args.add_argument('--model_id', type=int, required=True, help='Index into MODEL_LIST[system_set] (0, 1, or 2)')
    args.add_argument('--temperature', type=float, default=0.0)
    args.add_argument('--max_turn', type=int, default=8)
    args.add_argument('--max_new_tokens', type=int, default=512)
    args.add_argument('--eval_max_tokens', type=int, default=4096)
    args.add_argument('--eval_reasoning_effort', type=str, default='low', choices=['default', 'off', 'none', 'low', 'high', 'xhigh'])
    args.add_argument('--eval_json_mode', action=argparse.BooleanOptionalAction, default=True)
    args.add_argument('--user_max_tokens', type=int, default=4096)
    args.add_argument('--user_reasoning_effort', type=str, default='low', choices=['default', 'off', 'none', 'low', 'high', 'xhigh'])
    args.add_argument('--task', type=str, default='sharegpt', choices=['meddg', 'jddc', 'sharegpt'])
    args.add_argument('--run_id', type=str, default=None, help='Optional fixed run ID (enables resume)')
    args.add_argument('--num_workers', type=int, default=1, help='Number of concurrent worker threads')
    args.add_argument('--max_test_cases', type=int, default=None, help='Optional cap on test cases (for smoke testing)')
    args = args.parse_args()
    logger.info(vars(args))

    pool = MODEL_LIST[args.system_set]
    if not (0 <= args.model_id < len(pool['model'])):
        raise ValueError(f'--model_id {args.model_id} out of range for system_set={args.system_set} (len={len(pool["model"])})')

    setup_seed(args.seed)
    model_tag = pool['type'][args.model_id]
    if args.run_id:
        tid = args.run_id
    else:
        tid = f'single-{model_tag}-{args.task}-{datetime.now().strftime("%Y%m%d%H%M%S")}'

    os.makedirs('results', exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    os.makedirs(f'results/{tid}/test', exist_ok=True)
    os.makedirs(f'results/{tid}/realization', exist_ok=True)
    os.makedirs(f'results/{tid}/judge', exist_ok=True)
    logger.add(f'logs/log-{tid}.log')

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

    testset = read_json(f'data/{args.task}_test.jsonl')
    if args.max_test_cases is not None:
        testset = testset[:args.max_test_cases]
    testtask = create_task(testset, args.task)

    def make_env():
        return Env(
            task=testtask,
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

    evaluate_fixed_model(
        env_factory=make_env,
        testset=testset,
        model_id=args.model_id,
        model_name=pool['model'][args.model_id],
        tid=tid,
        num_workers=args.num_workers,
    )
