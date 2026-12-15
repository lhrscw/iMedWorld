import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

from imedworld import rl_launch
from imedworld.backends import load_backend
from imedworld.mixed_sft import launch as sft_launch


def path_arg(value):
    return Path(value).expanduser().resolve()


def parser():
    cli = argparse.ArgumentParser(prog="imedworld-train")
    stages = cli.add_subparsers(dest="stage", required=True)
    for name in ("mixed-sft", "multi-turn-rl", "rubric-rl"):
        stage = stages.add_parser(name)
        stage.add_argument("--model-size", choices=("27b", "9b"), required=True)
        stage.add_argument("--data", type=path_arg, required=True)
        stage.add_argument("--init-checkpoint", type=path_arg, required=True)
        stage.add_argument("--output", type=path_arg, required=True)
        stage.add_argument("--dry-run", action="store_true")
        if name == "mixed-sft":
            stage.add_argument("--node-rank", type=int, default=0)
            stage.add_argument("--master-addr", default="127.0.0.1")
            stage.add_argument("--master-port", type=int, default=29516)
            stage.add_argument("--continue-9b", action="store_true")
        else:
            stage.add_argument("--slime-root", type=path_arg, required=True)
            stage.add_argument("--reference-checkpoint", type=path_arg, required=True)
            stage.add_argument("--backend", required=True)
            stage.add_argument("--ray-address", default="auto")
    convert = stages.add_parser("convert-reference")
    convert.add_argument("--model-size", choices=("27b", "9b"), required=True)
    convert.add_argument("--slime-root", type=path_arg, required=True)
    convert.add_argument("--init-checkpoint", type=path_arg, required=True)
    convert.add_argument("--output", type=path_arg, required=True)
    convert.add_argument("--dry-run", action="store_true")
    return cli


def require_file(path):
    if not path.is_file():
        raise ValueError(f"file not found: {path}")


def preflight(args):
    require_file(args.init_checkpoint / "config.json")
    if args.stage != "convert-reference":
        require_file(args.data)
    if args.stage == "mixed-sft":
        sft_launch.validate_dataset(args.data)
    else:
        rl_launch.validate_upstream(args.slime_root)
    if args.output == args.init_checkpoint:
        raise ValueError("output cannot overwrite the initialization checkpoint")
    if args.stage in ("multi-turn-rl", "rubric-rl"):
        require_file(args.reference_checkpoint / "latest_checkpointed_iteration.txt")
        require_file(args.slime_root / "train.py")
        if args.output == args.reference_checkpoint:
            raise ValueError("output cannot overwrite the frozen reference checkpoint")
        load_backend(args.backend)
    if args.stage != "mixed-sft" and args.output.exists():
        if not args.output.is_dir() or any(args.output.iterdir()):
            raise ValueError("the output directory for a fresh RL run or reference conversion must be empty")


def reference_command(args, model_args):
    script = args.slime_root / "tools" / "convert_hf_to_torch_dist.py"
    require_file(script)
    return [
        sys.executable, str(script), *model_args,
        "--bf16", "--tensor-model-parallel-size", "1", "--pipeline-model-parallel-size", "1",
        "--hf-checkpoint", str(args.init_checkpoint), "--save", str(args.output),
    ]


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    try:
        preflight(args)
        if args.stage == "mixed-sft":
            command = sft_launch.command(args)
        else:
            model_args = rl_launch.load_model_args(rl_launch.default_model_args(args))
            command = (
                reference_command(args, model_args) if args.stage == "convert-reference"
                else rl_launch.command(args, model_args)
            )
    except (ValueError, TypeError, ImportError, AttributeError, OSError, subprocess.CalledProcessError) as exc:
        cli.error(str(exc))
    if args.dry_run:
        prefix = [f"{key}={value}" for key, value in sft_launch.distributed_env(args).items()] if args.stage == "mixed-sft" else []
        print(shlex.join([*prefix, *command]))
    elif args.stage in ("multi-turn-rl", "rubric-rl"):
        rl_launch.run(args, command)
    elif args.stage == "convert-reference":
        subprocess.run(command, cwd=args.slime_root, env=rl_launch.upstream_env(args), check=True)
    else:
        env = {**os.environ, "CUDA_DEVICE_MAX_CONNECTIONS": "1", **sft_launch.distributed_env(args)}
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
