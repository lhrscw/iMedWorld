import os
import re
from collections.abc import Mapping
from copy import deepcopy
from functools import cache

from imedworld.backends import invoke, load_backend
from imedworld.multi_turn_rl.reward import DEGENERATE_REWARD, trajectory_reward


MAX_ACTIONS = 30
TURN_END = "<|im_end|>"
STOP_SUFFIX = re.compile(r"(?:<\|im_end\|>|<\|im_start\|>|<\|endoftext\|>)+\s*$")


@cache
def environment_factory(spec):
    return load_backend(spec)


def render(tokenizer, messages, tools=None, generating=False):
    return tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=generating,
        enable_thinking=False,
    )


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def opening_tokens(tokenizer, messages, tools):
    opening = render(tokenizer, messages, tools)
    prompt = render(tokenizer, messages, tools, generating=True)
    if not prompt.startswith(opening) or prompt == opening:
        raise ValueError("the chat template must append an assistant generation prompt")
    return encode(tokenizer, prompt), encode(tokenizer, prompt[len(opening):])


def observation_tokens(tokenizer, observations, *, close_action):
    if not observations:
        return encode(tokenizer, f"{TURN_END if close_action else ''}\n")
    context = [{"role": "user", "content": "User"}, {"role": "assistant", "content": ""}]
    segments = render(tokenizer, context + observations).split(TURN_END, 2)
    if len(segments) != 3 or not segments[2].startswith("\n"):
        raise ValueError("the chat template must use Qwen turn boundaries")
    return encode(tokenizer, (TURN_END if close_action else "") + segments[2])


def generated_tokens(output):
    entries = (output.get("meta_info") or {}).get("output_token_logprobs")
    if not entries:
        raise RuntimeError("generation did not return token IDs for the doctor action")
    return [entry[1] for entry in entries]


def action_from_output(output):
    message = output.get("message")
    if isinstance(message, Mapping) and message.get("tool_calls"):
        return deepcopy(dict(message))
    text = STOP_SUFFIX.sub("", output.get("text") or "").strip()
    if output.get("tool_calls"):
        return {"role": "assistant", "content": text, "tool_calls": deepcopy(output["tool_calls"])}
    return text


def finish_reason(output):
    return ((output.get("meta_info") or {}).get("finish_reason") or {}).get("type")


def validate_step(previous, current):
    if not isinstance(current, list) or current[:len(previous)] != previous:
        raise ValueError("the environment must preserve the existing conversation")
    added = current[len(previous):]
    if not added or added[0].get("role") != "assistant":
        raise ValueError("the environment must append the sampled doctor action")
    if any(message.get("role") not in {"user", "tool"} for message in added[1:]):
        raise ValueError("only patient and tool observations may follow the doctor action")
    return added[1:]


async def generate(args, sample, sampling_params, evaluation=False):
    from slime.rollout.sglang_rollout import GenerateState
    from slime.utils.http_utils import post
    from slime.utils.types import Sample

    if args.partial_rollout:
        raise ValueError("iMedWorld trains on complete consultation trajectories")
    spec = os.environ.get("IMEDWORLD_CONSULTATION_BACKEND")
    if not spec:
        raise RuntimeError("Set IMEDWORLD_CONSULTATION_BACKEND to an external environment factory")
    env = await invoke(environment_factory(spec), sample.metadata)
    observation = await invoke(env.observation)
    messages = deepcopy(observation["messages"])
    tools = observation["tools"]
    if not messages or messages[-1].get("role") != "user":
        raise ValueError("the consultation must start from the patient's opening message")
    if any(message.get("role") not in {"system", "user"} for message in messages):
        raise ValueError("the opening history must not include supervised doctor actions")
    tokenizer = GenerateState(args).tokenizer
    tokens, generation_prefix = opening_tokens(tokenizer, messages, tools)
    prompt_length = len(tokens)
    if prompt_length > args.rollout_max_context_len:
        raise ValueError("the opening consultation exceeds the rollout context limit")
    end_id = tokenizer.convert_tokens_to_ids(TURN_END)
    if encode(tokenizer, TURN_END) != [end_id]:
        raise ValueError("the tokenizer must support Qwen turn boundaries")
    loss_mask = []
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
    status = Sample.Status.TRUNCATED
    terminal = "action_limit"
    for action_index in range(MAX_ACTIONS):
        prefix = generation_prefix if action_index else []
        context = tokens + prefix
        remaining = args.rollout_max_context_len - len(context)
        if remaining <= 0:
            terminal = "context_limit"
            break
        params = {**sampling_params, "max_new_tokens": min(
            sampling_params.get("max_new_tokens", args.rollout_max_response_len),
            args.rollout_max_response_len, remaining,
        )}
        payload = {"input_ids": context, "sampling_params": params, "return_logprob": True}
        output = await post(url, payload)
        if finish_reason(output) not in {"abort", "length"} and not action_from_output(output):
            output = await post(url, payload)
        reason = finish_reason(output)
        if reason == "abort":
            status, terminal = Sample.Status.ABORTED, "generation_aborted"
            break
        if reason == "length":
            terminal = "generation_limit"
            break
        action = action_from_output(output)
        if not action:
            terminal = "policy_degenerate"
            entries = (output.get("meta_info") or {}).get("output_token_logprobs") or []
            if entries and len(context) + len(entries) <= args.rollout_max_context_len:
                tokens = context + [entry[1] for entry in entries]
                loss_mask.extend([0] * len(prefix) + [1] * len(entries))
            break
        action_ids = generated_tokens(output)
        result = await invoke(env.step, action)
        updated = deepcopy(result["messages"])
        observations = validate_step(messages, updated)
        outcome = result.get("status", "active")
        if outcome not in {"active", "completed", "truncated", "aborted"}:
            raise ValueError(f"invalid consultation status: {outcome}")
        suffix = observation_tokens(tokenizer, observations, close_action=action_ids[-1] != end_id)
        if len(context) + len(action_ids) + len(suffix) > args.rollout_max_context_len:
            status, terminal = Sample.Status.ABORTED, "observation_context_overflow"
            break
        tokens = context + action_ids + suffix
        loss_mask.extend([0] * len(prefix) + [1] * len(action_ids) + [0] * len(suffix))
        messages = updated
        if outcome != "active":
            status = Sample.Status(outcome)
            terminal = outcome
            break
    if not loss_mask:
        prompt_length -= 1
        loss_mask = [0]
    response_ids = tokens[prompt_length:]
    sample.tokens = tokens
    sample.response = tokenizer.decode(response_ids, skip_special_tokens=False)
    sample.response_length = len(response_ids)
    sample.loss_mask = loss_mask
    sample.status = status
    sample.rollout_log_probs = None
    if terminal == "policy_degenerate":
        sample.reward = DEGENERATE_REWARD
    elif status != Sample.Status.ABORTED and any(sample.loss_mask):
        feedback = await invoke(env.feedback, terminal)
        sample.reward = trajectory_reward(feedback) if feedback is not None else None
    if sample.reward is None:
        sample.remove_sample = True
        sample.reward = 0.0
        if status == Sample.Status.COMPLETED:
            sample.status = Sample.Status.ABORTED
    elif not any(sample.loss_mask):
        sample.remove_sample = True
    return sample
