import ast
import json
import random
import time
import openai
import pickle
from loguru import logger
from task import Task
from dialogue import DialogSession


VALID_SCORES = {0, 0.5, 1, 0.0, 1.0}


def query(
    client: openai.Client,
    model,
    messages,
    max_tokens=128,
    temperature=0.0,
    response_format=None,
    extra_body=None,
    retry_on_length=False,
    max_retries=3,
):
    last_err = None
    trunc_attempts = 0
    rl_attempts = 0
    max_rl_retries = 8
    attempt = 0
    while attempt < max_retries:
        attempt += 1
        cur_temp = temperature
        cur_max_tokens = max_tokens
        if trunc_attempts == 1:
            cur_temp = max(temperature, 0.3)
            cur_max_tokens = min(max_tokens * 2, 8192)
        elif trunc_attempts >= 2:
            cur_temp = max(temperature, 0.6)
            cur_max_tokens = min(max_tokens * 2, 8192)

        try:
            kwargs = dict(
                model=model,
                messages=messages,
                max_tokens=cur_max_tokens,
                stop=None,
                temperature=cur_temp,
                top_p=1.0,
                frequency_penalty=0.0,
                presence_penalty=0.0,
            )
            if response_format is not None:
                kwargs["response_format"] = response_format
            if extra_body is not None:
                kwargs["extra_body"] = extra_body

            completions = client.chat.completions.create(**kwargs)
            choice = completions.choices[0]
            content = choice.message.content
            finish_reason = getattr(choice, "finish_reason", None)
            if content is None or content.strip() == "":
                trunc_attempts += 1
                raise ValueError(
                    f"[{model}] Empty content returned "
                    f"(attempt={attempt}/{max_retries}, finish_reason={finish_reason}, "
                    f"max_tokens={cur_max_tokens}, temp={cur_temp})"
                )
            if retry_on_length and finish_reason == "length":
                trunc_attempts += 1
                raise ValueError(
                    f"[{model}] Truncated output (finish_reason='length', "
                    f"attempt={attempt}/{max_retries}, max_tokens={cur_max_tokens}, temp={cur_temp})"
                )
            return content.strip()
        except Exception as e:
            last_err = e
            logger.error(e)
            is_transient = isinstance(
                e,
                (
                    openai.RateLimitError,
                    openai.APITimeoutError,
                    openai.APIConnectionError,
                    openai.InternalServerError,
                ),
            ) or "429" in str(e)
            if is_transient and rl_attempts < max_rl_retries:
                backoff = min(60.0, 4.0 * (2 ** rl_attempts)) + random.uniform(0.0, 2.0)
                rl_attempts += 1
                attempt -= 1  # don't burn normal retry budget on transient 429/5xx
                logger.warning(
                    f"[{model}] Transient/rate-limit error ({rl_attempts}/{max_rl_retries}); "
                    f"backing off {backoff:.1f}s"
                )
                time.sleep(backoff)
            elif attempt < max_retries:
                time.sleep(5)

    raise RuntimeError(
        f"[{model}] Query failed after {max_retries} attempts: {last_err}"
    ) from last_err


class Env(object):
    def __init__(
            self,
            task: Task,
            user_client,
            user_model,
            eval_client,
            eval_model,
            system_clients,
            system_models,
            temperature=0.0,
            max_new_tokens=128,
            max_turn=8,
            eval_max_tokens=2048,
            eval_response_format=None,
            eval_extra_body=None,
            system_extra_bodies=None,
            user_max_tokens=2048,
            user_extra_body=None,
        ):
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.max_turn = max_turn
        self.eval_max_tokens = eval_max_tokens
        self.eval_response_format = eval_response_format
        self.eval_extra_body = eval_extra_body
        self.system_extra_bodies = (
            system_extra_bodies
            if system_extra_bodies is not None
            else [None] * len(system_models)
        )
        self.user_max_tokens = user_max_tokens
        self.user_extra_body = user_extra_body

        self.user_client = user_client
        self.user_model = user_model
        self.eval_client = eval_client
        self.eval_model = eval_model
        self.system_clients = system_clients
        self.system_models = system_models

        self.task = task
        self.judge_outputs: dict = {}
    
    def _to_string_rep(self, state: DialogSession):
        das = []
        for (speaker, da, _) in state:
            if speaker == state.SYS:
                das.append(str(da))
        return "__".join(das)
        
    def _get_next_state(self, state: DialogSession, action):
        if self._to_string_rep(state) == '':
            prefetch_state = str(action)
        else:
            prefetch_state = self._to_string_rep(state) + "__" + str(action)
        if prefetch_state in self.realizations:
            next_state = self.realizations[prefetch_state]
            return next_state[0], next_state[1], next_state[2]
        return None, None, None
    
    def _add_new_realizations(self, state: DialogSession, C_t=None, done=None):
        hashable_state = self._to_string_rep(state)
        if hashable_state not in self.realizations:
            self.realizations[hashable_state] = (state.copy(), C_t, done)

    def reset(self, case_id, realizations=None):
        self.cur_conver_step = 1
        logger.info('---------------step:1-------------')

        init_query, system_sys, user_sys = self.task.get_init_prompt(self.task.dataset[case_id])
        self.state = DialogSession(sys_name=self.task.system_role, user_name=self.task.user_role, case=self.task.dataset[case_id], 
                                   init_query=init_query, system_sys=system_sys, user_sys=user_sys)
        self.conversation_all = [{"turn": 1, "user": init_query}]
        self.judge_outputs = {}
        logger.info({"role": self.task.user_role, "content": init_query})

        if realizations == None:
            self.realizations: dict = {}
            hashable_state = self._to_string_rep(self.state)
            self.realizations[hashable_state] = (self.state.copy(), 0, 0)
        else:
            self.realizations = realizations
        
        return self.state.copy()

    def step(self, model_id):
        next_state, next_reward, next_done = self._get_next_state(self.state, model_id)
        if next_state == None:
            # system
            system_response = self.generate_response(
                self.system_clients[model_id],
                self.system_models[model_id],
                self.state.system_messages,
                extra_body=self.system_extra_bodies[model_id],
            )
            self.state.add_single(self.task.system_role, model_id, system_response)
            self.conversation_all[self.cur_conver_step - 1]['system'] = system_response
            self.conversation_all[self.cur_conver_step - 1]['model_id'] = int(model_id)
            logger.info({"role": self.task.system_role, "content": system_response})

            self.cur_conver_step += 1
            logger.info('---------------step:{}-------------'.format(self.cur_conver_step))

            # user
            user_response = self.generate_response(
                self.user_client,
                self.user_model,
                self.state.user_messages,
                max_tokens=self.user_max_tokens,
                extra_body=self.user_extra_body,
                retry_on_length=True,
            )
            self.state.add_single(self.task.user_role, -1, user_response)
            self.conversation_all.append({"turn": self.cur_conver_step, "user": user_response})
            logger.info({"role": self.task.user_role, "content": user_response})

            # eval
            reward, done = self.compute_reward()
            self._add_new_realizations(self.state, reward, done)
        else:
            # system
            system_response = next_state.history[-2][2]
            self.state.add_single(self.task.system_role, model_id, system_response)
            self.conversation_all[self.cur_conver_step - 1]['system'] = system_response
            self.conversation_all[self.cur_conver_step - 1]['model_id'] = int(model_id)
            logger.info({"role": self.task.system_role, "content": system_response})

            self.cur_conver_step += 1
            logger.info('---------------step:{}-------------'.format(self.cur_conver_step))

            # user
            user_response = next_state.history[-1][2]
            self.state.add_single(self.task.user_role, -1, user_response)
            self.conversation_all.append({"turn": self.cur_conver_step, "user": user_response})
            logger.info({"role": self.task.user_role, "content": user_response})

            # eval
            self.conversation_all[self.cur_conver_step - 2]['reward'] = next_reward
            self.conversation_all[self.cur_conver_step - 2]['done'] = next_done
            reward = next_reward
            done = next_done

        return self.state.copy(), reward, done
    
    def step_sim(self, state: DialogSession, model_id):
        system_response = self.generate_response(
            self.system_clients[model_id],
            self.system_models[model_id],
            state.system_messages,
            extra_body=self.system_extra_bodies[model_id],
        )
        state.add_single(self.task.system_role, model_id, system_response)
        user_response = self.generate_response(
            self.user_client,
            self.user_model,
            state.user_messages,
            max_tokens=self.user_max_tokens,
            extra_body=self.user_extra_body,
            retry_on_length=True,
        )
        state.add_single(self.task.user_role, -1, user_response)

        return state
    
    def generate_response(
        self,
        client,
        model,
        messages,
        max_tokens=None,
        extra_body=None,
        retry_on_length=False,
    ):
        output = query(
            client=client,
            model=model,
            messages=messages,
            max_tokens=self.max_new_tokens if max_tokens is None else max_tokens,
            temperature=self.temperature,
            extra_body=extra_body,
            retry_on_length=retry_on_length,
        )
        return output

    def _parse_eval_output(self, output: str, expected_len: int):
        try:
            parsed = json.loads(output)
        except json.JSONDecodeError:
            parsed = ast.literal_eval(output)
        if not isinstance(parsed, dict):
            raise ValueError(f"Judge output is not a dict: {type(parsed)}")
        checklist = parsed["checklist"]
        done = parsed["done"]
        if not isinstance(checklist, list) or len(checklist) != expected_len:
            raise ValueError(
                f"Checklist length mismatch: got {len(checklist) if isinstance(checklist, list) else type(checklist)}, expected {expected_len}"
            )
        for idx, score in enumerate(checklist):
            if isinstance(score, bool) or score not in VALID_SCORES:
                raise ValueError(f"Invalid score at index {idx}: {score!r}")
        if isinstance(done, bool) or done not in (0, 1):
            raise ValueError(f"Invalid done value: {done!r}")
        return sum(checklist), int(done)

    def _query_and_parse_eval(self, state: DialogSession, max_retries=3):
        dial = ''
        for turn in state.history:
            dial += '%s: %s ' % (turn[0], turn[-1])
        eval_prompt = self.task.get_eval_prompt(state.case, dial)
        messages = [{"role": "user", "content": eval_prompt}]
        expected_len = len(state.case['checklist'])
        last_err = None
        for attempt in range(1, max_retries + 1):
            try:
                output = query(
                    client=self.eval_client,
                    model=self.eval_model,
                    messages=messages,
                    max_tokens=self.eval_max_tokens,
                    temperature=self.temperature,
                    response_format=self.eval_response_format,
                    extra_body=self.eval_extra_body,
                    retry_on_length=True,
                    max_retries=max_retries,
                )
                reward, done = self._parse_eval_output(output, expected_len)
                hashable_state = self._to_string_rep(state)
                self.judge_outputs[hashable_state] = output
                return output, reward, done
            except RuntimeError:
                raise
            except Exception as e:
                last_err = e
                logger.error(f"Eval parse failed (attempt {attempt}/{max_retries}): {e}")
                if attempt < max_retries:
                    time.sleep(5)
        raise RuntimeError(
            f"Judge evaluation failed after {max_retries} attempts: {last_err}"
        ) from last_err

    def compute_reward(self):
        output, reward, done = self._query_and_parse_eval(self.state)
        if len(self.state) == self.max_turn:
            logger.info('--> Maximum number of turns reached !')
            done = -1
        self.conversation_all[self.cur_conver_step - 2]['eval'] = output
        self.conversation_all[self.cur_conver_step - 2]['reward'] = reward
        self.conversation_all[self.cur_conver_step - 2]['done'] = done
        return reward, done
    
    def compute_reward_sim(self, state: DialogSession):
        _, reward, done = self._query_and_parse_eval(state)
        if len(state) == self.max_turn:
            done = -1
        return reward, done
    
    def save_dia(self, filename):
        with open(filename, 'wb') as file:
            pickle.dump(self.realizations, file)

    def save_judge(self, filename):
        with open(filename, 'w', encoding='utf-8') as file:
            json.dump(self.judge_outputs, file, indent=4, ensure_ascii=False)
