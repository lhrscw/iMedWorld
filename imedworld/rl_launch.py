import json
import os
import subprocess
import sys


PROFILES = {
    ("multi-turn-rl", "27b"): (2, 8, 2, 16, "1e-6", 40960, 32768, 8192, 10, 70),
    ("multi-turn-rl", "9b"): (1, 4, 1, 16, "1e-6", 40960, 32768, 8192, 10, 50),
    ("rubric-rl", "27b"): (2, 8, 2, 16, "1e-6", 24576, 4096, 16384, 10, 120),
    ("rubric-rl", "9b"): (1, 4, 1, 32, "5e-7", 24576, 4096, 16384, 20, 80),
}


def validate_upstream(root):
    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(root), *args], text=True, stderr=subprocess.DEVNULL,
            env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
        ).strip()

    try:
        valid_root = os.path.samefile(git("rev-parse", "--show-toplevel"), root)
        valid_revision = git("rev-parse", "HEAD") == "3778dbf6d1a533ab478ecf5ddaa11449a47752b2"
        clean = not git("status", "--porcelain", "--untracked-files=all")
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError("--slime-root must point to a Git checkout of official Slime v0.3.2") from error
    if not (valid_root and valid_revision and clean):
        raise ValueError("--slime-root must be a clean official Slime v0.3.2 checkout; see README")


def upstream_env(args):
    env = {**os.environ, "CUDA_DEVICE_MAX_CONNECTIONS": "1"}
    current = env.get("PYTHONPATH")
    env["PYTHONPATH"] = os.pathsep.join([str(args.slime_root)] + ([current] if current else []))
    return env


def default_model_args(args):
    name = "qwen3.5-27B.sh" if args.model_size == "27b" else "qwen3.5-9B.sh"
    return args.slime_root / "scripts" / "models" / name


def load_model_args(path):
    if not path.is_file():
        raise ValueError(f"Slime model argument script not found: {path}")
    result = subprocess.check_output(
        ["bash", "-c", 'set -e; source "$1" >&2; declare -p MODEL_ARGS >/dev/null; printf "%s\\0" "${MODEL_ARGS[@]}"',
         "imedworld-model-args", str(path)],
        text=True,
    )
    options = result.split("\0")[:-1]
    if not options or not options[0].startswith("--"):
        raise ValueError("the model argument script did not define MODEL_ARGS")
    return options


def command(args, model_args):
    nodes, tp, rollout_tp, batch, lr, context, prompt, response, save, steps = PROFILES[
        (args.stage, args.model_size)
    ]
    multi_turn = args.stage == "multi-turn-rl"
    options = {
        "actor-num-nodes": nodes,
        "actor-num-gpus-per-node": 8,
        "hf-checkpoint": args.init_checkpoint,
        "ref-load": args.reference_checkpoint,
        "save": args.output,
        "save-interval": save,
        "save-hf": args.output / "hf_rollout_{rollout_id}",
        "prompt-data": args.data,
        "input-key": "input",
        "metadata-key": "metadata",
        "apply-chat-template-kwargs": json.dumps({"enable_thinking": not multi_turn}),
        "rm-type": "custom",
        "custom-rm-path": (
            "imedworld.multi_turn_rl.reward.reward_func" if multi_turn
            else "imedworld.rubric_rl.reward.reward_func"
        ),
        "rollout-batch-size": batch,
        "n-samples-per-prompt": 8,
        "rollout-max-context-len": context,
        "rollout-max-prompt-len": prompt,
        "rollout-max-response-len": response,
        "rollout-temperature": "0.7",
        "global-batch-size": batch * 8,
        "num-rollout": steps,
        "tensor-model-parallel-size": tp,
        "pipeline-model-parallel-size": 1,
        "context-parallel-size": 1,
        "expert-model-parallel-size": 1,
        "expert-tensor-parallel-size": 1,
        "recompute-granularity": "full",
        "recompute-method": "uniform",
        "recompute-num-layers": 1,
        "max-tokens-per-gpu": 24576,
        "advantage-estimator": "grpo",
        "loss-type": "policy_loss",
        "kl-loss-coef": "0.01",
        "kl-loss-type": "low_var_kl",
        "kl-coef": "0.0",
        "entropy-coef": "0.0",
        "eps-clip": "0.2",
        "optimizer": "adam",
        "lr": lr,
        "lr-decay-style": "constant",
        "weight-decay": "0.1",
        "adam-beta1": "0.9",
        "adam-beta2": "0.98",
        "main-grads-dtype": "fp32",
        "exp-avg-dtype": "fp32",
        "exp-avg-sq-dtype": "fp32",
        "rollout-num-gpus-per-engine": rollout_tp,
        "sglang-mem-fraction-static": "0.75",
        "sglang-mamba-scheduler-strategy": "extra_buffer",
        "attention-dropout": "0.0",
        "hidden-dropout": "0.0",
        "attention-backend": "flash",
    }
    if multi_turn:
        options["custom-generate-function-path"] = "imedworld.multi_turn_rl.rollout.generate"
    flags = [
        "--colocate", "--no-load-optim", "--no-load-rng", "--no-save-optim",
        "--apply-chat-template", "--rollout-shuffle", "--bf16", "--sequence-parallel",
        "--use-dynamic-batch-size", "--calculate-per-token-loss", "--use-kl-loss",
        "--use-precision-aware-optimizer", "--optimizer-cpu-offload",
        "--sglang-disable-cuda-graph", "--attention-softmax-in-fp32",
    ]
    return [
        sys.executable, "-m", "imedworld.rl_worker", str(args.slime_root / "train.py"),
        *model_args, *flags,
        *(part for key, value in options.items() for part in (f"--{key}", str(value))),
    ]


def run(args, argv):
    env = upstream_env(args)
    name = "IMEDWORLD_CONSULTATION_BACKEND" if args.stage == "multi-turn-rl" else "IMEDWORLD_RUBRIC_BACKEND"
    env[name] = args.backend
    env["RAY_ADDRESS"] = args.ray_address
    subprocess.run(argv, cwd=args.slime_root, env=env, check=True)
