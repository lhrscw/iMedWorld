import math
import os
import re
from collections.abc import Mapping, Sequence
from functools import cache

from imedworld.backends import invoke, load_backend


STOP_SUFFIX = re.compile(r"(?:(?:<\|im_end\|>|<\|endoftext\|>)\s*)+$")


def final_response(response):
    _, closed, answer = response.partition("</think>")
    if not closed or "<think>" in answer or "</think>" in answer:
        return ""
    return STOP_SUFFIX.sub("", answer).strip()


@cache
def grader(spec):
    return load_backend(spec)


def criterion_weights(rubrics):
    if not isinstance(rubrics, list) or not rubrics:
        raise ValueError("metadata.rubrics must be a nonempty list")
    weights = []
    for item in rubrics:
        if not isinstance(item, Mapping):
            raise ValueError("each rubric item must be an object")
        weight = item.get("points")
        criterion = item.get("criterion")
        if not isinstance(criterion, str) or not criterion.strip():
            raise ValueError("each rubric item must have a nonempty criterion")
        if type(weight) not in (int, float) or not math.isfinite(weight) or weight <= 0:
            raise ValueError("rubric points must be finite positive numbers")
        weights.append(weight)
    return weights


def weighted_score(weights, decisions):
    if not isinstance(decisions, Sequence) or len(decisions) != len(weights):
        raise ValueError("grader must return one decision per rubric criterion, in input order")
    if any(type(value) not in (bool, int) or value not in (0, 1) for value in decisions):
        raise ValueError("criterion decisions must be binary")
    return math.fsum(w for w, met in zip(weights, decisions) if met) / math.fsum(weights)


async def reward_func(args, sample, **kwargs):
    meta = sample.metadata
    rubrics = meta.get("rubrics")
    weights = criterion_weights(rubrics)
    prompt = meta.get("prompt")
    if not isinstance(prompt, (str, list)) or not prompt:
        raise ValueError("metadata.prompt must contain the original user prompt or messages")
    response = final_response(sample.response or "")
    if not response:
        return 0.0
    spec = os.environ.get("IMEDWORLD_RUBRIC_BACKEND")
    if not spec:
        raise RuntimeError("Set IMEDWORLD_RUBRIC_BACKEND to an external grading callable")
    decisions = await invoke(grader(spec), prompt, response, rubrics)
    return weighted_score(weights, decisions)
