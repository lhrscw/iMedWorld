# iMedWorld Training

Training code for *A world model for personalized online medication services*. iMedWorld-27B is trained in three stages: mixed supervised fine-tuning, multi-turn reinforcement learning, and rubric-guided reinforcement learning.

## Setup

Use Linux, Python 3.10+, and a CUDA environment for the training frameworks. Training uses two 8-GPU nodes. For SFT, install [ms-swift 4.4.1](https://github.com/modelscope/ms-swift/tree/v4.4.1) with its Megatron extra:

```bash
python -m pip install -e '.[sft]'
```

For RL, follow the [Slime v0.3.2 setup guide](https://github.com/THUDM/slime/blob/v0.3.2/docs/en/get_started/quick_start.md), start Ray, and set `SLIME_ROOT` to a clean checkout of that tag. Install this package in the RL environment:

```bash
python -m pip install -e .
```

Add `--dry-run` to any command below to validate inputs and print the engine command without starting training.

## 1. Mixed SFT

Start from a local Hugging Face checkpoint for Qwen3.8-27B. Use Swift JSONL with `messages`; tool use uses native `tool_call` / `tool_response` messages. Set the graded weight of each supervised action with the message-level `loss` field (for example 1.0, 0.8 or 0.6) and `loss: 0` on historical actions. The launcher registers the `ignore_empty_think_and_lossscale` strategy with official ms-swift, which masks historical actions, drops empty reasoning prefixes and multiplies the per-token weights by the graded action weight.

```bash
imedworld-train mixed-sft --model-size 27b \
  --data data/mixed_sft.jsonl --init-checkpoint "$BASE_HF" --output outputs/sft \
  --node-rank "$NODE_RANK" --master-addr "$MASTER_ADDR"
```

Launch once on each node with `--node-rank 0` and `1`, the same reachable `--master-addr`, and the same `--master-port`.

## 2. Multi-turn RL

Set `SFT_HF` to the final SFT export. The JSONL uses `input` and `metadata.case_id`. The `module:function` backend creates a fresh environment for each trajectory:

- `observation()` returns the opening `messages` and `tools`;
- `step(action)` appends the doctor action and any patient or tool observations and returns `messages` and `status` (`active`, `completed`, `truncated` or `aborted`);
- `feedback(terminal)` returns `clinical_quality`, `case_rubric`, `case_verdict`, `duty`, `critic` and `episode`, or `None` for an unscorable trajectory. `clinical_quality` uses the four keys in `CLINICAL_DIMENSIONS`. The case rubric has `positive_criteria` (`id`, `weight`) and `safety_critical`; the matching verdict has `positive` (`id`, `met`) and `safety` (`index`, `violated`, zero-based).

`episode` contains `events` and `final`. Question events carry `candidate_domains`, tool events carry `result` (including `tool_name`, `status`, `arguments` and `output`), and invalid actions use `kind: invalid`. The three tool roles are evidence retrieval, treatment retrieval and facility search; the expected event identifiers are in `imedworld/multi_turn_rl/reward.py`. `duty` and `critic` provide the semantic decisions and counts. The reward module computes the case score, process penalties, inquiry-length penalties, duty adjustments and evidence bonuses.

```bash
imedworld-train convert-reference --model-size 27b --slime-root "$SLIME_ROOT" \
  --init-checkpoint "$SFT_HF" --output outputs/multi-turn-ref
imedworld-train multi-turn-rl --model-size 27b --slime-root "$SLIME_ROOT" \
  --data data/multi_turn_rl.jsonl --init-checkpoint "$SFT_HF" \
  --reference-checkpoint outputs/multi-turn-ref \
  --backend consultation_backend:create_environment --output outputs/multi-turn
```

## 3. Rubric-guided RL

Set `MULTI_TURN_HF` to the multi-turn HF export. The JSONL uses `input`, `metadata.prompt` and `metadata.rubrics`; each rubric item has a `criterion`, positive `points` and optional `tags`. The backend `grade(grading_prompt)` callable receives the grading prompt built by `imedworld/rubric_rl/reward.py` and returns the raw judge text. The module scores only the final answer, parses the per-criterion `PRESENT` / `NOT_PRESENT` decisions, and returns the positive-weight fraction satisfied. If all three attempts return incomplete verdicts, no criteria are credited.

```bash
imedworld-train convert-reference --model-size 27b --slime-root "$SLIME_ROOT" \
  --init-checkpoint "$MULTI_TURN_HF" --output outputs/rubric-ref
imedworld-train rubric-rl --model-size 27b --slime-root "$SLIME_ROOT" \
  --data data/rubric_rl.jsonl --init-checkpoint "$MULTI_TURN_HF" \
  --reference-checkpoint outputs/rubric-ref \
  --backend rubric_backend:grade --output outputs/rubric
```

Install the backend module on all Ray nodes, and use a fresh output directory for each run.
