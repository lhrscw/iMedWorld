# iMedWorld Training

Training code for *A world model for personalized online medication services*. The 27B and 9B models follow three stages: mixed supervised fine-tuning, multi-turn reinforcement learning, and rubric-guided reinforcement learning.

To protect patient privacy and address data security and safety requirements for medical applications, this repository currently provides a streamlined implementation of the three-stage training pipeline. We are preparing the full training code and plan to release it once it is ready.

## Setup

Use Linux, Python 3.10+, and a CUDA environment for the training framework. The 27B profile uses two 8-GPU nodes; the 9B profile uses one.

For SFT, install [ms-swift 4.4.1](https://github.com/modelscope/ms-swift/tree/v4.4.1) with its Megatron extra:

```bash
python -m pip install -e '.[sft]'
```

For RL, follow the [Slime v0.3.2 setup guide](https://github.com/THUDM/slime/blob/v0.3.2/docs/en/get_started/quick_start.md), start Ray, and set `SLIME_ROOT` to a clean checkout of that tag. Run `python -m pip install -e .` in the RL environment. Use shared paths across nodes. The examples below use the 9B profile; add `--dry-run` to print the training command.

## 1. Mixed SFT

Start from a local Hugging Face checkpoint for Qwen3.5-9B or Qwen3.8-27B. Use Swift JSONL with `messages` and, for tool use, `tools` and native `tool_call` / `tool_response` messages. Set `loss: false` on historical actions and `loss_scale` on weighted targets.

```bash
imedworld-train mixed-sft --model-size 9b \
  --data data/mixed_sft.jsonl --init-checkpoint "$BASE_HF" --output outputs/sft
```

For 9B, repeat with `--continue-9b`, the first run's final HF export, and a new output directory. For 27B, launch with `--model-size 27b` on both nodes, using distinct `--node-rank` values and the same reachable `--master-addr` and `--master-port`.

## 2. Multi-turn RL

Set `SFT_HF` to the final SFT export. The JSONL uses `input` and `metadata.case_id`. The `module:function` backend creates an environment for each trajectory: `observation()` returns opening `messages` and `tools`, `step(action)` appends the doctor action and any patient or tool observations to the history and returns `messages` and `status`, and `feedback(terminal)` returns the components consumed by `trajectory_reward` in `imedworld/multi_turn_rl/reward.py`. Status is `active`, `completed`, `truncated`, or `aborted`.

```bash
imedworld-train convert-reference --model-size 9b --slime-root "$SLIME_ROOT" \
  --init-checkpoint "$SFT_HF" --output outputs/multi-turn-ref
imedworld-train multi-turn-rl --model-size 9b --slime-root "$SLIME_ROOT" \
  --data data/multi_turn_rl.jsonl --init-checkpoint "$SFT_HF" \
  --reference-checkpoint outputs/multi-turn-ref \
  --backend consultation_backend:create_environment --output outputs/multi-turn
```

## 3. Rubric-guided RL

Set `MULTI_TURN_HF` to the multi-turn export (`hf_rollout_49` for 9B, `hf_rollout_69` for 27B). The JSONL uses `input`, `metadata.prompt`, and `metadata.rubrics`. Each rubric item has a `criterion` and positive `points`. The backend `grade(prompt, final_response, rubrics)` returns one binary decision per criterion.

```bash
imedworld-train convert-reference --model-size 9b --slime-root "$SLIME_ROOT" \
  --init-checkpoint "$MULTI_TURN_HF" --output outputs/rubric-ref
imedworld-train rubric-rl --model-size 9b --slime-root "$SLIME_ROOT" \
  --data data/rubric_rl.jsonl --init-checkpoint "$MULTI_TURN_HF" \
  --reference-checkpoint outputs/rubric-ref \
  --backend rubric_backend:grade --output outputs/rubric
```

Use the same model size and initialization checkpoint for each RL stage and its reference conversion. Install the backend on all Ray nodes and use a fresh output directory for each run.
