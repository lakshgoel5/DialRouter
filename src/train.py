import os
import httpx
import torch
import random
import argparse
import threading
import numpy as np
import torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from loguru import logger
from openai import OpenAI
from itertools import count
from datetime import datetime
from FlagEmbedding import BGEM3FlagModel
from torch.optim import AdamW, lr_scheduler
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
from env import Env
from utils import *
from task import create_task
from model import ConvoRouter
from config import API, MODEL_LIST, build_eval_config, build_user_extra_body


def setup_seed(seed):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_next_state(state, retriever: BGEM3FlagModel, train_loader, train_emb):
    dial = ''
    for turn in state[::-1]:
        dial += '%s: %s ' % (turn['role'], turn['content'])
    emb = retriever.encode([dial], batch_size=12, max_length=8192)['dense_vecs']
    similarity = emb @ train_emb.T
    ind = [i for i, _ in sorted(enumerate(similarity[0]), key=lambda x: x[1], reverse=True)][0]
    next_state = state.copy()
    next_state.extend(
        train_loader.dataset.data[ind]['final_state'][
            len(train_loader.dataset.data[ind]['state']): len(train_loader.dataset.data[ind]['state']) + 2
        ]
    )
    return next_state


def _read_existing_eval_metrics(test_out, case):
    conversation = json2dict(test_out)
    turns = len(conversation) - 1
    checkscore = conversation[-2]['reward']
    sr = checkscore / len(case['checklist'])
    return turns, sr


def eval_single_case(
    test_id,
    env_factory,
    router: ConvoRouter,
    retriever: BGEM3FlagModel,
    train_loader,
    train_emb,
    tid,
    epoch,
    infer_lock: threading.Lock,
    use_realization=False,
    system_set=None,
    task=None,
):
    test_out = f'results/{tid}/test/{epoch + 1}-{test_id}.json'
    if os.path.exists(test_out):
        return test_id, None, None, True

    testenv = env_factory()
    logger.info('================test tuple:{}===================='.format(test_id))
    realizations = None
    if use_realization and os.path.exists(f'data/{system_set}/realization/{task}/dia-{test_id}.pkl'):
        realizations = read_pkl(f'data/{system_set}/realization/{task}/dia-{test_id}.pkl')
    state = testenv.reset(test_id, realizations=realizations)
    for t in count():
        with infer_lock, torch.no_grad():
            next_state = get_next_state(
                state.system_messages[1:],
                retriever=retriever,
                train_loader=train_loader,
                train_emb=train_emb,
            )
            action = router.select_action(state.system_messages[1:], next_state=next_state)
            action_id = action.item()
        state, checkscore, done = testenv.step(action_id)
        if done:
            break

    conversation = testenv.conversation_all
    turns = t + 1
    sr = checkscore / len(testenv.state.case['checklist'])
    # Save test_out last so its presence guarantees all outputs for (epoch, test_id) are complete
    testenv.save_dia(f'results/{tid}/realization/dia-{epoch + 1}-{test_id}.pkl')
    testenv.save_judge(f'results/{tid}/judge/{epoch + 1}-{test_id}.json')
    dict2json(conversation, test_out)
    return test_id, turns, sr, False


def evaluate(
    env_factory,
    testset,
    router: ConvoRouter,
    retriever,
    train_loader,
    train_emb,
    tid,
    epoch,
    num_workers=1,
    use_realization=False,
    system_set=None,
    task=None,
):
    num_cases = len(testset)
    pending_ids = []
    skipped_ids = []
    AT = 0.0
    SR = 0.0

    for test_id in range(num_cases):
        test_out = f'results/{tid}/test/{epoch + 1}-{test_id}.json'
        if os.path.exists(test_out):
            turns, sr = _read_existing_eval_metrics(test_out, testset[test_id])
            AT += turns
            SR += sr
            skipped_ids.append(test_id)
        else:
            pending_ids.append(test_id)

    if skipped_ids:
        logger.info(
            f'Epoch {epoch + 1} eval ({tid}): resuming, skipping {len(skipped_ids)} completed cases, '
            f'{len(pending_ids)} remaining'
        )

    router.eval()
    infer_lock = threading.Lock()
    processed = 0
    failed = 0

    if num_workers <= 1:
        for test_id in tqdm(pending_ids, desc=f'Eval E{epoch + 1}'):
            try:
                _, turns, sr, _ = eval_single_case(
                    test_id=test_id,
                    env_factory=env_factory,
                    router=router,
                    retriever=retriever,
                    train_loader=train_loader,
                    train_emb=train_emb,
                    tid=tid,
                    epoch=epoch,
                    infer_lock=infer_lock,
                    use_realization=use_realization,
                    system_set=system_set,
                    task=task,
                )
                AT += turns
                SR += sr
                processed += 1
            except Exception as e:
                failed += 1
                logger.exception(f'Epoch {epoch + 1} test case {test_id} failed: {e}')
    elif pending_ids:
        logger.info(f'Epoch {epoch + 1} eval: starting ThreadPoolExecutor with {num_workers} workers for {len(pending_ids)} cases')
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = {
                executor.submit(
                    eval_single_case,
                    test_id,
                    env_factory,
                    router,
                    retriever,
                    train_loader,
                    train_emb,
                    tid,
                    epoch,
                    infer_lock,
                    use_realization,
                    system_set,
                    task,
                ): test_id
                for test_id in pending_ids
            }
            pbar = tqdm(total=len(pending_ids), desc=f'Eval E{epoch + 1} ({num_workers}w)')
            for future in as_completed(futures):
                cid = futures[future]
                try:
                    _, turns, sr, _ = future.result()
                    AT += turns
                    SR += sr
                    processed += 1
                except Exception as e:
                    failed += 1
                    logger.exception(f'Epoch {epoch + 1} test case {cid} failed: {e}')
                done_total = len(skipped_ids) + processed
                if done_total > 0:
                    pbar.set_postfix(AT=f'{AT / done_total:.2f}', SR=f'{SR / done_total:.3f}', fail=failed)
                pbar.update(1)
            pbar.close()

    total_ok = len(skipped_ids) + processed
    if total_ok > 0:
        logger.info(
            f'Test Epoch {epoch + 1} ({processed} done, {len(skipped_ids)} skipped, {failed} failed). '
            f'AT: {AT / total_ok:.4f}, SR: {SR / total_ok:.4f}'
        )
    else:
        logger.error(f'Test Epoch {epoch + 1}: 0 cases succeeded ({failed} failed)!')

    done_marker = f'results/{tid}/checkpoints/{epoch + 1}.done'
    with open(done_marker, 'w', encoding='utf-8') as f:
        f.write(f'ok={total_ok} failed={failed} AT={AT / total_ok if total_ok else 0:.4f} SR={SR / total_ok if total_ok else 0:.4f}\n')


def train(
    env_factory,
    testset,
    router: ConvoRouter,
    train_loader,
    num_epochs=15,
    lr=1e-6,
    retriever=None,
    train_emb=None,
    tid=None,
    num_workers=1,
    use_realization=False,
    system_set=None,
    task=None,
):
    optimizer = AdamW(router.parameters(), lr=lr)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)

    for epoch in range(num_epochs):
        ckpt_path = f'results/{tid}/checkpoints/{epoch + 1}.pth'
        trainer_path = f'results/{tid}/checkpoints/{epoch + 1}_trainer.pt'
        done_marker = f'results/{tid}/checkpoints/{epoch + 1}.done'

        if os.path.exists(ckpt_path) and os.path.exists(trainer_path):
            # Resume: load saved weights + trainer state for this epoch instead of retraining
            logger.info(f'Epoch {epoch + 1}/{num_epochs}: loading existing checkpoint {ckpt_path}')
            router.load_state_dict(torch.load(ckpt_path, map_location=router.device, weights_only=True))
            trainer_state = torch.load(trainer_path, map_location='cpu', weights_only=False)
            optimizer.load_state_dict(trainer_state['optimizer'])
            scheduler.load_state_dict(trainer_state['scheduler'])
            if os.path.exists(done_marker):
                logger.info(f'Epoch {epoch + 1}/{num_epochs}: evaluation already complete ({done_marker}), skipping.')
                continue
        else:
            router.train()
            total_loss = 0.0
            for state, next_state, reward in tqdm(train_loader, desc=f'Train E{epoch + 1}/{num_epochs}'):
                optimizer.zero_grad()
                logits = router(state, next_state)
                targets = reward.argmax(dim=-1)
                loss = F.cross_entropy(logits, targets)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            logger.info(f"Epoch {epoch + 1}/{num_epochs}, Train Loss: {total_loss / len(train_loader)}")
            scheduler.step()
            # Save weights & trainer state before eval so an interrupted eval can resume cleanly
            torch.save(router.state_dict(), ckpt_path)
            torch.save(
                {
                    'epoch': epoch + 1,
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                },
                trainer_path,
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        evaluate(
            env_factory=env_factory,
            testset=testset,
            router=router,
            retriever=retriever,
            train_loader=train_loader,
            train_emb=train_emb,
            tid=tid,
            epoch=epoch,
            num_workers=num_workers,
            use_realization=use_realization,
            system_set=system_set,
            task=task,
        )


def collate_fn(batch, device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    input_ids = torch.stack([item[0]["input_ids"].squeeze(0) for item in batch])
    attention_masks = torch.stack([item[0]["attention_mask"].squeeze(0) for item in batch])
    next_input_ids = torch.stack([item[1]["input_ids"].squeeze(0) for item in batch])
    next_attention_masks = torch.stack([item[1]["attention_mask"].squeeze(0) for item in batch])
    rewards = torch.stack([item[2] for item in batch])

    return {
        "input_ids": input_ids.to(device),
        "attention_mask": attention_masks.to(device),
    }, {
        "input_ids": next_input_ids.to(device),
        "attention_mask": next_attention_masks.to(device),
    }, rewards.to(device)


class SearchData(Dataset):
    def __init__(self, task, system_set, tokenizer, device, max_seq_length=1408):
        super().__init__()
        self.data = json2dict(f'data/{system_set}/{task}_train.json')
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.device = device

    def build_input(self, state):
        dial_id = []
        for turn in state[::-1]:
            s = self.tokenizer.encode("%s: %s" % (turn['role'], turn['content']))
            if len(dial_id) + len(s) > self.max_seq_length:
                break
            dial_id = s[1:] + dial_id
        inp = s[:1] + dial_id

        seq_length = len(inp)
        attention_mask = [1] * seq_length

        if seq_length < self.max_seq_length:
            pad_len = self.max_seq_length - seq_length
            inp = inp + [0] * pad_len
            attention_mask = attention_mask + [0] * pad_len
        else:
            inp = inp[:self.max_seq_length]
            attention_mask = attention_mask[:self.max_seq_length]

        return {
            "input_ids": torch.tensor([inp]).long().to(self.device),
            "attention_mask": torch.tensor([attention_mask]).to(self.device),
        }

    def __getitem__(self, index):
        state = self.build_input(self.data[index]['state'])
        next_state = self.build_input(self.data[index]['r_state'])
        reward = torch.tensor(self.data[index]['reward'], dtype=torch.float32).to(self.device)

        return state, next_state, reward

    def __len__(self):
        return len(self.data)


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
    args.add_argument('--max_new_tokens', type=int, default=512)
    args.add_argument('--eval_max_tokens', type=int, default=2048)
    args.add_argument('--eval_reasoning_effort', type=str, default='low', choices=['default', 'off', 'none', 'low', 'high', 'xhigh'])
    args.add_argument('--eval_json_mode', action=argparse.BooleanOptionalAction, default=True)
    args.add_argument('--user_max_tokens', type=int, default=2048)
    args.add_argument('--user_reasoning_effort', type=str, default='low', choices=['default', 'off', 'none', 'low', 'high', 'xhigh'])
    args.add_argument('--task', type=str, default='sharegpt', choices=['meddg', 'jddc', 'sharegpt'])
    args.add_argument('--encoder_path', type=str, default=os.getenv('ENCODER_MODEL', 'Qwen/Qwen2.5-0.5B'))
    args.add_argument('--encoder_dtype', type=str, default='float32', choices=['float32', 'bfloat16'])
    args.add_argument('--emb_model', type=str, default=os.getenv('BGE_M3_MODEL', 'BAAI/bge-m3'))
    args.add_argument('--learning_rate', type=float, default=1e-5)
    args.add_argument("--max_seq_length", type=int, default=1408)
    args.add_argument('--batch_size', type=int, default=32)
    args.add_argument('--num_epochs', type=int, default=15)
    args.add_argument('--run_id', type=str, default=None, help='Optional fixed run ID (enables resume)')
    args.add_argument('--num_workers', type=int, default=1, help='Number of concurrent worker threads for test evaluation')
    args.add_argument('--max_test_cases', type=int, default=None, help='Optional cap on number of test cases (for smoke testing)')
    args = args.parse_args()
    logger.info(vars(args))

    setup_seed(args.seed)
    if args.run_id:
        tid = args.run_id
    else:
        tid = datetime.now().strftime("%Y%m%d%H%M%S")
        tid = f'{args.system_set}-{args.task}-{tid}'
    os.makedirs('results', exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    os.makedirs(f'results/{tid}/test', exist_ok=True)
    os.makedirs(f'results/{tid}/checkpoints', exist_ok=True)
    os.makedirs(f'results/{tid}/realization', exist_ok=True)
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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder_dtype = torch.float32 if args.encoder_dtype == 'float32' else torch.bfloat16
    logger.info(f'Loading router encoder from {args.encoder_path} onto {device} (dtype={args.encoder_dtype})')
    tokenizer = AutoTokenizer.from_pretrained(args.encoder_path)
    encoder_model = AutoModelForCausalLM.from_pretrained(
        args.encoder_path,
        torch_dtype=encoder_dtype,
    )
    router = ConvoRouter(
        encoder=encoder_model,
        tokenizer=tokenizer,
        hidden_dim=encoder_model.config.hidden_size,
        num_models=len(pool['model']),
        max_seq_length=args.max_seq_length,
        device=device,
    )
    router.to(device)
    logger.info(f'Loading BGE-M3 retriever from {args.emb_model}')
    retriever = BGEM3FlagModel(args.emb_model, use_fp16=False)

    train_dataset = SearchData(
        task=args.task,
        system_set=args.system_set,
        tokenizer=tokenizer,
        device=device,
        max_seq_length=args.max_seq_length,
    )
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )
    train_emb = read_pkl(f'data/{args.system_set}/emb/{args.task}_train_emb.pkl')
    train(
        env_factory=make_env,
        testset=testset,
        router=router,
        train_loader=train_loader,
        num_epochs=args.num_epochs,
        lr=args.learning_rate,
        retriever=retriever,
        train_emb=train_emb,
        tid=tid,
        num_workers=args.num_workers,
        use_realization=False,
        system_set=args.system_set,
        task=args.task,
    )
