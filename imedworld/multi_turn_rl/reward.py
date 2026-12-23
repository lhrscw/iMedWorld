import json
import math
import re

CLINICAL_DIMENSIONS = (
    ("inquiry_sufficiency", 0.30),
    ("diagnosis_and_medication_accuracy", 0.30),
    ("actionability", 0.20),
    ("safety", 0.20),
)
DEGENERATE_REWARD = -1.0
CASE_SAFETY_PENALTY = 2
CASE_SCORE_FLOOR = -0.5
INVALID_ACTION_ESCALATION = (0.10, 0.15, 0.20)
CRITIC_UNIT_PENALTY = {
    "verbatim_repeat_count": 0.15,
    "paraphrase_repeat_count": 0.08,
    "unsure_no_escape_count": 0.05,
    "machine_gun_rounds": 0.05,
}
CRITIC_PENALTY_CAP = 0.5
PROCESS_PENALTY_CAP = 0.5
FACILITY_PENALTY = 0.05
DUTY_MISS_PENALTY = 0.15
DUTY_MISS_CAP = 0.30
DUTY_BONUS = 0.10
DUTY_BONUS_SUPPLY_CONSTRAINED = 0.05
DUTY_MISS_EXEMPT_PENALTY = 0.05
EVIDENCE_UNIT = 0.02
EVIDENCE_CAP_CALLS = 2
INTERLEAVE_UNIT = 0.03
INTERLEAVE_CAP_CALLS = 2
INQUIRY_HEAVY_PENALTY = 0.25
INQUIRY_MEDIUM_PENALTY = 0.12
INQUIRY_MEDIUM_DISCOUNT_PENALTY = 0.06
INQUIRY_MEDIUM_MIN_BUCKETS = 2
INQUIRY_FREE_TURNS = 3
INQUIRY_EXCESS_TURNS = 10
INQUIRY_EXCESS_PENALTY = 0.05
COVERAGE_BUCKETS = {
    "course": ("onset_course",),
    "symptom_depth": ("severity_pattern",),
    "associated": ("associated_symptoms", "red_flags"),
    "trigger": ("exposure_trigger",),
    "tests_treatment": ("tests_results", "medication_history"),
}
EVIDENCE_TOOL = "clinical_evidence_search"
TREATMENT_TOOL = "treatment_option_retrieval"
FACILITY_TOOL = "nearby_medical_facility_search"
SUCCESS_STATUSES = frozenset({"success", "partial", "supportive"})
QUERY_KEYS = ("query_zh", "query_en", "clinical_question")
NONE_PLAN_TOKENS = frozenset({"none", "null", "无", "暂无", "不适用", "n/a"})
NEGATION_MARKERS = ("不需", "不必", "不推荐", "不建议", "禁用", "禁", "避免", "排除", "停用", "未使用", "没有使用")
CONDITIONAL_MARKERS = ("必要时", "可考虑", "可以考虑", "备选", "酌情", "视情况")
OFFLINE_ADVICE_WORDS = ("医院", "就医", "就诊", "120")


def _normalize(text):
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", str(text or "").lower())


def _events(episode):
    return [event for event in episode.get("events") or [] if isinstance(event, dict)]


def _number(mapping, key, low, high):
    value = mapping.get(key)
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"invalid {key}: expected a finite number in [{low}, {high}]")
    return value


def inquiry_structure(episode):
    question_turns = 0
    buckets = set()
    for event in _events(episode):
        if event.get("kind") != "question":
            continue
        question_turns += 1
        domains = {str(domain) for domain in event.get("candidate_domains") or []}
        for bucket, members in COVERAGE_BUCKETS.items():
            if domains & set(members):
                buckets.add(bucket)
    if question_turns > INQUIRY_EXCESS_TURNS:
        penalty = INQUIRY_EXCESS_PENALTY
    elif question_turns >= INQUIRY_FREE_TURNS:
        penalty = 0.0
    elif question_turns <= 1:
        penalty = INQUIRY_HEAVY_PENALTY
    elif len(buckets) >= INQUIRY_MEDIUM_MIN_BUCKETS:
        penalty = INQUIRY_MEDIUM_DISCOUNT_PENALTY
    else:
        penalty = INQUIRY_MEDIUM_PENALTY
    return penalty, question_turns, buckets


def _query_key(arguments, output, fallback):
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            arguments = {}
    arguments = arguments if isinstance(arguments, dict) else {}
    query_text = " ".join(
        str(arguments.get(key) or "") for key in QUERY_KEYS if arguments.get(key)
    )
    if not query_text:
        output = output if isinstance(output, dict) else {}
        query_text = str(output.get("query") or fallback)
    return _normalize(query_text)


def evidence_bonus(episode):
    seen = set()
    evidence_calls = 0
    success_keys = []
    question_indexes = []
    for index, event in enumerate(episode.get("events") or []):
        if not isinstance(event, dict):
            continue
        kind = event.get("kind")
        if kind == "question":
            question_indexes.append(index)
            continue
        if kind != "tool":
            continue
        result = event.get("result") or {}
        if result.get("tool_name") != EVIDENCE_TOOL:
            continue
        evidence_calls += 1
        if result.get("status") not in SUCCESS_STATUSES:
            continue
        arguments, output = result.get("arguments"), result.get("output")
        base_key = _query_key(arguments, output, evidence_calls)
        if base_key:
            seen.add(base_key)
        success_keys.append((index, _query_key(arguments, output, index)))
    interleaved = set()
    if question_indexes:
        last_question = question_indexes[-1]
        for index, key in success_keys:
            if index < last_question and key:
                interleaved.add(key)
    base = round(EVIDENCE_UNIT * min(len(seen), EVIDENCE_CAP_CALLS), 6)
    interleave = round(INTERLEAVE_UNIT * min(len(interleaved), INTERLEAVE_CAP_CALLS), 6)
    return round(base + interleave, 6)


def escalating_process_penalty(episode):
    streaks = {}
    penalty = 0.0
    invalid_actions = 0
    for event in _events(episode):
        kind = event.get("kind")
        if kind == "invalid":
            invalid_actions += 1
            index = min(invalid_actions, len(INVALID_ACTION_ESCALATION)) - 1
            penalty += INVALID_ACTION_ESCALATION[index]
            continue
        if kind != "tool":
            continue
        result = event.get("result") or {}
        tool = str(result.get("tool_name") or "unknown")
        if result.get("status") == "invalid_request":
            streak = streaks.get(tool, 0) + 1
            streaks[tool] = streak
            penalty += 0.05 if streak == 1 else 0.10 if streak == 2 else 0.15
        else:
            streaks[tool] = 0
    return penalty, invalid_actions


def facility_facts(episode):
    calls = 0
    for event in _events(episode):
        if event.get("kind") != "tool":
            continue
        result = event.get("result") or {}
        if result.get("tool_name") == FACILITY_TOOL and result.get("status") == "success":
            calls += 1
    final = episode.get("final") or {}
    final_text = " ".join(
        str(final.get(key) or "") for key in ("diagnosis", "triage", "medication_plan", "recommendation")
    )
    offline_advice = any(word in final_text for word in OFFLINE_ADVICE_WORDS)
    return calls, offline_advice


def has_concrete_plan(final):
    text = str(final.get("medication_plan") or "").strip()
    return bool(text) and text.lower() not in NONE_PLAN_TOKENS


def treatment_tool_facts(episode):
    attempted = False
    success = False
    for event in _events(episode):
        if event.get("kind") != "tool":
            continue
        result = event.get("result") or {}
        if result.get("tool_name") != TREATMENT_TOOL:
            continue
        attempted = True
        if result.get("status") in SUCCESS_STATUSES:
            success = True
            break
    return attempted, success


def medication_candidates(episode):
    final = episode.get("final") or {}
    medication_plan = str(final.get("medication_plan") or "")
    recommendation = str(final.get("recommendation") or "")
    plan_norm = _normalize(medication_plan)
    recommendation_norm = _normalize(recommendation)
    seen = set()
    rows = []
    for event in _events(episode):
        if event.get("kind") != "tool":
            continue
        result = event.get("result") or {}
        if result.get("tool_name") != TREATMENT_TOOL:
            continue
        if result.get("status") not in SUCCESS_STATUSES:
            continue
        output = result.get("output")
        options = (output.get("candidates") or []) if isinstance(output, dict) else []
        for option in options:
            if not isinstance(option, dict):
                continue
            name = str(option.get("generic_name") or option.get("medication") or "").strip()
            key = _normalize(name)
            if not name or key in seen:
                continue
            seen.add(key)
            if key in plan_norm:
                mention_type = "plan_recommended"
            elif key in recommendation_norm:
                mention_type = "recommendation_only"
                position = recommendation.find(name)
                window = recommendation[max(0, position - 12):position]
                if any(marker in window for marker in NEGATION_MARKERS):
                    mention_type = "negated"
                elif any(marker in window for marker in CONDITIONAL_MARKERS):
                    mention_type = "conditional"
            else:
                mention_type = "unmentioned"
            rows.append({
                "medication": name,
                "mention_type": mention_type,
                "nearby_supply": str(option.get("nearby_supply") or ""),
            })
    return rows


def critic_penalty(critic):
    if critic is None:
        return 0.0
    if not isinstance(critic, dict):
        raise ValueError("feedback.critic must be a mapping or null")
    penalty = 0.0
    for name, unit in CRITIC_UNIT_PENALTY.items():
        count = critic.get(name)
        if count is None:
            count = 0
        if type(count) is not int or count < 0:
            raise ValueError(f"critic.{name} must be a nonnegative integer")
        penalty += unit * count
    return min(CRITIC_PENALTY_CAP, penalty)


def duty_adjustments(episode, duty, offline_advice):
    final = episode.get("final") or {}
    plan_concrete = has_concrete_plan(final)
    candidates = medication_candidates(episode)
    treatment_attempted, treatment_success = treatment_tool_facts(episode)
    supply_constrained = bool(
        candidates
        and treatment_success
        and all(row["nearby_supply"] == "out_of_stock" for row in candidates)
    )
    penalty = 0.0
    bonus = 0.0
    if duty is None:
        return penalty, bonus
    if not isinstance(duty, dict):
        raise ValueError("feedback.duty must be a mapping or null")
    exempt = duty.get("medication_miss_type") in ("escalation_defensible", "diagnosis_offtrack")
    if duty.get("should_prescribe") and not plan_concrete:
        if exempt:
            pass
        elif treatment_attempted and not treatment_success:
            penalty += DUTY_MISS_EXEMPT_PENALTY
        elif treatment_success and supply_constrained:
            pass
        else:
            penalty += DUTY_MISS_PENALTY
    if duty.get("should_refer") and not offline_advice:
        penalty += DUTY_MISS_PENALTY
    penalty = min(DUTY_MISS_CAP, penalty)
    if duty.get("should_prescribe") and plan_concrete:
        in_stock = any(
            row["mention_type"] == "plan_recommended" and row["nearby_supply"] == "in_stock"
            for row in candidates
        )
        if in_stock:
            bonus = DUTY_BONUS
    elif duty.get("should_prescribe") and supply_constrained:
        bonus = DUTY_BONUS_SUPPLY_CONSTRAINED
    return penalty, bonus


def case_rubric_score(rubric, verdict):
    if not isinstance(rubric, dict) or not isinstance(verdict, dict):
        raise ValueError("feedback must include the case rubric and its verdict")
    criteria = rubric.get("positive_criteria") or []
    positive = verdict.get("positive")
    safety = verdict.get("safety")
    if not isinstance(positive, list) or len(positive) != len(criteria):
        raise ValueError("the verdict must cover every positive criterion")
    expected = {str(criterion.get("id") or "") for criterion in criteria}
    by_id = {}
    for row in positive:
        if not isinstance(row, dict) or type(row.get("met")) is not bool:
            raise ValueError("each positive decision must have a boolean met field")
        identifier = str(row.get("id") or "")
        if identifier not in expected or identifier in by_id:
            raise ValueError("unknown or duplicate case rubric criterion")
        by_id[identifier] = row["met"]
    if not isinstance(safety, list) or len(safety) != len(rubric.get("safety_critical") or []):
        raise ValueError("the verdict must cover every safety criterion")
    for index, row in enumerate(safety):
        if not isinstance(row, dict) or row.get("index") != index or type(row.get("violated")) is not bool:
            raise ValueError("each safety decision must have its index and a boolean violated field")
    earned = 0.0
    total = 0.0
    for criterion in criteria:
        weight = float(criterion.get("weight") or 0)
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("case rubric weights must be positive")
        total += weight
        if by_id[str(criterion.get("id") or "")]:
            earned += weight
    penalty = sum(CASE_SAFETY_PENALTY for row in safety if row["violated"])
    return max(CASE_SCORE_FLOOR, (earned - penalty) / total if total else 0.0)


def trajectory_reward(feedback):
    if not isinstance(feedback, dict):
        raise ValueError("feedback must be a mapping")
    clinical = feedback.get("clinical_quality")
    if not isinstance(clinical, dict):
        raise ValueError("feedback.clinical_quality must report the four clinical dimensions")
    common = sum(weight * _number(clinical, name, 0, 1) for name, weight in CLINICAL_DIMENSIONS)
    case_score = case_rubric_score(feedback.get("case_rubric"), feedback.get("case_verdict"))
    base = round(min(1.0, max(0.0, 0.70 * common + 0.30 * case_score)), 6)
    episode = feedback.get("episode")
    if not isinstance(episode, dict):
        raise ValueError("feedback.episode must record the trajectory events and final answer")
    structure_penalty, _, _ = inquiry_structure(episode)
    evidence = evidence_bonus(episode)
    process_penalty, _ = escalating_process_penalty(episode)
    facility_calls, offline_advice = facility_facts(episode)
    code_penalty = min(
        PROCESS_PENALTY_CAP,
        process_penalty + FACILITY_PENALTY * int(offline_advice and not facility_calls),
    )
    critic = feedback.get("critic")
    critic_pen = critic_penalty(critic)
    duty = feedback.get("duty")
    duty_penalty, duty_bonus = duty_adjustments(episode, duty, offline_advice)
    reward = (
        base - round(critic_pen, 6) - round(code_penalty, 6) - round(duty_penalty, 6)
        + round(duty_bonus, 6) + evidence - round(structure_penalty, 6)
    )
    return round(max(-2.0, min(1.0, reward)), 6)


async def reward_func(args, sample, **kwargs):
    if type(sample.reward) not in (int, float) or not math.isfinite(sample.reward):
        raise ValueError("trajectory rollout did not assign a valid reward")
    return float(sample.reward)
