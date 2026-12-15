import json
import math
import sys


def validate_dataset(path):
    seen = False
    with path.open(encoding="utf-8") as data:
        for line_number, line in enumerate(data, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                messages = row.get("messages") if isinstance(row, dict) else None
                if not isinstance(messages, list) or not messages:
                    raise ValueError("expected a nonempty messages list")
                for message in messages:
                    if not isinstance(message, dict):
                        raise ValueError("each message must be an object")
                    if {"tool_calls", "function_call", "tool_call_id"} & message.keys():
                        raise ValueError("use Swift tool_call and tool_response messages instead of OpenAI tool fields")
                    if "reasoning_content" in message:
                        raise ValueError("include reasoning and the final answer in the supervised content")
                    if message.get("role") not in ("system", "user", "assistant", "tool_call", "tool_response", "tool"):
                        raise ValueError("invalid Swift message role")
                    if message.get("content") is None:
                        raise ValueError("each message must have non-null content")
                    loss = message.get("loss")
                    if loss is not None and (type(loss) not in (bool, int, float) or loss not in (0, 1)):
                        raise ValueError("use loss_scale for fractional weights; loss is a Boolean mask")
                    scale = message.get("loss_scale")
                    if scale is not None and (
                        type(scale) not in (int, float) or not math.isfinite(scale) or scale < 0
                    ):
                        raise ValueError("loss_scale must be a finite nonnegative number")
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            seen = True
    if not seen:
        raise ValueError("SFT dataset must not be empty")


def distributed_env(args):
    return {
        "NPROC_PER_NODE": "8",
        "NNODES": "2" if args.model_size == "27b" else "1",
        "NODE_RANK": str(args.node_rank),
        "MASTER_ADDR": args.master_addr,
        "MASTER_PORT": str(args.master_port),
    }


def command(args):
    nodes = 2 if args.model_size == "27b" else 1
    if not 0 <= args.node_rank < nodes:
        raise ValueError(f"node rank must be in [0, {nodes})")
    if nodes > 1 and args.master_addr in ("127.0.0.1", "localhost"):
        raise ValueError("27B SFT requires a rendezvous address reachable from both nodes")
    if args.continue_9b and args.model_size != "9b":
        raise ValueError("--continue-9b is only valid for the 9B model")
    options = {
        "model": args.init_checkpoint,
        "dataset": args.data,
        "output_dir": args.output,
        "model_type": "qwen3_5",
        "loss_scale": "ignore_empty_think",
        "is_binary_loss_scale": "false",
        "num_train_epochs": 2,
        "tuner_type": "full",
        "freeze_llm": "false",
        "freeze_vit": "true",
        "freeze_aligner": "true",
        "optimizer": "adam",
        "lr": "1e-5",
        "min_lr": "1e-7",
        "lr_decay_style": "cosine",
        "lr_warmup_fraction": "0.03",
        "adam_beta1": "0.9",
        "adam_beta2": "0.95",
        "weight_decay": "0.1",
        "clip_grad": "1.0",
        "bf16": "true",
        "micro_batch_size": 1,
        "global_batch_size": 256,
        "max_length": 20480,
        "packing": "true",
        "packing_num_proc": 4,
        "dataset_num_proc": 4,
        "load_from_cache_file": "true",
        "tensor_model_parallel_size": 4,
        "pipeline_model_parallel_size": 2,
        "context_parallel_size": 1,
        "sequence_parallel": "true",
        "optimizer_cpu_offload": "true",
        "use_precision_aware_optimizer": "true",
        "recompute_granularity": "full",
        "recompute_method": "uniform",
        "recompute_num_layers": 1,
        "gradient_accumulation_fusion": "false",
        "cross_entropy_loss_fusion": "true",
        "attention_backend": "flash",
        "finetune": "true",
        "save_strategy": "steps",
        "save_steps": 9 if args.continue_9b else 10,
        "save_safetensors": "true",
        "no_save_optim": "true",
        "no_save_rng": "true",
        "eval_steps": 1000,
        "logging_steps": 5 if args.model_size == "27b" else 1,
        "add_version": "false",
        "report_to": "tensorboard",
        "tensorboard_dir": args.output / "tensorboard",
    }
    return [
        sys.executable, "-m", "swift.cli._megatron.main", "sft",
        *(part for key, value in options.items() for part in (f"--{key}", str(value))),
    ]
