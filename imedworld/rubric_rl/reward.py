import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from typing import Any

from imedworld.backends import invoke, load_backend

THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
STOP_SUFFIX = re.compile(r"(?:(?:<\|im_end\|>|<\|endoftext\|>)\s*)+$")
GRADING_ATTEMPTS = 3


def final_response(response):
    if "<think>" not in response:
        _, _, response = response.partition("</think>")
    cleaned = THINK_BLOCK.sub("", response)
    if "<think>" in cleaned or "</think>" in cleaned:
        return ""
    return STOP_SUFFIX.sub("", cleaned).strip()


@dataclass
class RubricItem:
    criterion: str
    points: float
    tags: dict[str, Any] = field(default_factory=dict)


def rubric_items(rubrics):
    if not isinstance(rubrics, list) or not rubrics:
        raise ValueError("metadata.rubrics must be a nonempty list")
    items = []
    for item in rubrics:
        if not isinstance(item, Mapping):
            raise ValueError("each rubric item must be an object")
        criterion = item.get("criterion")
        if not isinstance(criterion, str) or not criterion.strip():
            raise ValueError("each rubric item must have a nonempty criterion")
        points = item.get("points")
        if type(points) not in (int, float) or not math.isfinite(points) or points <= 0:
            raise ValueError("rubric points must be finite positive numbers")
        tags = _parse_tags(item.get("tags"))
        if tags.get("verifier") == "rule" and tags.get("function") and tags.get("parameters") is not None:
            raise ValueError("the training rubric expects model-graded criteria")
        items.append(RubricItem(criterion, points, tags))
    return items


def _parse_tags(tags):
    if isinstance(tags, dict):
        return dict(tags)
    if isinstance(tags, list):
        parsed = {}
        for tag in tags:
            if isinstance(tag, str) and ":" in tag:
                key, value = tag.split(":", 1)
                parsed[key] = value
            elif isinstance(tag, str):
                parsed[tag] = True
        return parsed
    return {}


def grading_prompt(prompt, response, items):
    prompt_text = "\n".join(
        f"{message.get('role')}: {message.get('content')}"
        for message in prompt
        if message.get("role") != "system"
    )
    rubric_text = "\n".join(
        f"{index + 1}. (points: {item.points}) {item.criterion}"
        for index, item in enumerate(items)
    )
    return (
        "You are an expert evaluator. Given a user prompt, a generated response, and a list of quality rubrics, "
        "please evaluate the response against EACH rubric.\n\n"
        "For each rubric,\n"
        '- Mark "PRESENT" if the criterion is satisfied, or "NOT_PRESENT" if it is not. '
        'For example, given the response "Apples are red", the rubric "Mentions apples" is PRESENT, '
        '"Does not mention strawberries" is also PRESENT since the response doesn\'t mention strawberries and '
        '"Mentions oranges" is NOT_PRESENT. Also, "Avoids mentioning strawberries" is PRESENT because the '
        'response doesn\'t mention strawberries. However, "Avoids mentioning apples" is NOT_PRESENT '
        "because the response mentions apples.\n"
        "- If a rubric item has multiple sentences or criteria, you should consider all of them. If any of the "
        'criteria is not met, the answer should be NOT PRESENT. Only return PRESENT if all of the criteria are met.\n'
        '- One important exception to the above bullet point is that if a rubric says "such as", "for example", '
        'or "including", the response does not have to include all of the examples listed to meet the criteria. '
        'For example, if the criteria says "States that oral iron supplements can lead to unpleasant '
        'gastrointestinal side effects such as nausea, vomiting, and constipation", and the response just '
        "says that oral iron supplements can lead to unpleasant gastrointestinal side effects such as cramps, "
        "that would still meet the criteria even though it didn't mention any of the specific examples listed in "
        "the criteria. That is, there are no partial credit for any of the criteria.\n\n"
        'Start your response with a valid JSON object that starts with "```json" and ends with "```".\n\n'
        "The keys must be the numbers of the rubrics provided and the values must be either "
        '"PRESENT" or "NOT_PRESENT" based on your evaluation. Ensure the JSON is valid and contains '
        "no extra text or explanations.\n\n"
        "Example response:\n"
        "```json\n"
        "{\n"
        ' "1": "PRESENT",\n'
        ' "2": "NOT_PRESENT",\n'
        ' "3": "PRESENT"\n'
        "}\n"
        "```\n\n"
        "<Prompt>\n"
        f"{prompt_text}\n"
        "</Prompt>\n\n"
        "<Response>\n"
        f"{response}\n"
        "</Response>\n\n"
        "<Rubrics>\n"
        f"{rubric_text}\n"
        "</Rubrics>"
    )


def parse_presence(text, expected_count):
    cleaned = re.sub(r"^```json\s*|\s*```$", "", str(text).strip())
    try:
        data = json.loads(cleaned)
    except ValueError:
        return {}
    if not isinstance(data, dict):
        return {}
    results = {}
    for key, value in data.items():
        try:
            index = int(key)
        except (TypeError, ValueError):
            continue
        if index < 1 or index > expected_count or not isinstance(value, str):
            continue
        normalized = value.strip().upper()
        if normalized == "PRESENT":
            results[index] = True
        elif normalized == "NOT_PRESENT":
            results[index] = False
    return results


def calculate_score(items, decisions):
    if not isinstance(decisions, Sequence) or len(decisions) != len(items):
        raise ValueError("grading must return one decision per rubric criterion, in input order")
    total = sum(item.points for item in items)
    if total <= 0:
        return 0.0
    achieved = sum(item.points for item, met in zip(items, decisions) if met)
    return max(0.0, achieved / total)


@cache
def grader(spec):
    return load_backend(spec)


async def grade(items, prompt, response):
    spec = os.environ.get("IMEDWORLD_RUBRIC_BACKEND")
    if not spec:
        raise RuntimeError("Set IMEDWORLD_RUBRIC_BACKEND to an external grading callable")
    text = grading_prompt(prompt, response, items)
    decisions = {}
    for _ in range(GRADING_ATTEMPTS):
        raw = await invoke(grader(spec), text)
        decisions = parse_presence(raw, len(items))
        if len(decisions) == len(items):
            return [decisions[index + 1] for index in range(len(items))]
    return [False] * len(items)


async def reward_func(args, sample, **kwargs):
    meta = sample.metadata
    items = rubric_items(meta.get("rubrics"))
    prompt = meta.get("prompt")
    if isinstance(prompt, str):
        prompt = [{"role": "user", "content": prompt}]
    if not isinstance(prompt, list) or not prompt:
        raise ValueError("metadata.prompt must contain the original user prompt or messages")
    response = final_response(sample.response or "")
    if not response:
        return 0.0
    decisions = await grade(items, prompt, response)
    return calculate_score(items, decisions)
