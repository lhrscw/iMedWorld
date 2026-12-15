import math


def _number(values, key, low, high):
    value = values[key]
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"invalid {key}: expected a finite number in [{low}, {high}]")
    return value


def trajectory_reward(feedback):
    dimensions = (
        ("inquiry_sufficiency", 0.30), ("diagnosis_and_medication_accuracy", 0.30),
        ("actionability", 0.20), ("safety", 0.20),
    )
    common = math.fsum(weight * _number(feedback, name, 0, 1) for name, weight in dimensions)
    base = round(min(1.0, max(0.0, 0.70 * common + 0.30 * _number(feedback, "case_score", -math.inf, 1))), 6)
    repetition = _number(feedback, "repetition_penalty", 0, 0.5)
    invalid = _number(feedback, "invalid_action_penalty", 0, 0.5)
    duty = _number(feedback, "duty_penalty", 0, 0.30)
    length = _number(feedback, "inquiry_length_penalty", 0, 0.25)
    bonus = _number(feedback, "duty_bonus", 0, 0.10)
    queries = feedback["successful_evidence_queries"]
    followed = feedback["evidence_queries_followed_by_inquiry"]
    if type(queries) is not int or type(followed) is not int or not 0 <= followed <= queries:
        raise ValueError("evidence counts must be nonnegative integers, with followed <= successful")
    evidence = 0.02 * min(queries, 2) + 0.03 * min(followed, 2)
    return round(max(-2.0, min(1.0, base - repetition - invalid - duty - length + bonus + evidence)), 6)


async def reward_func(args, sample, **kwargs):
    if type(sample.reward) not in (int, float) or not math.isfinite(sample.reward):
        raise ValueError("trajectory rollout did not assign a valid reward")
    return float(sample.reward)
