import os
import runpy
import sys
from pathlib import Path


def main():
    import ray

    script = Path(sys.argv[1]).resolve(strict=True)
    sys.path.insert(0, str(script.parent))
    names = (
        "IMEDWORLD_CONSULTATION_BACKEND", "IMEDWORLD_RUBRIC_BACKEND",
        "CUDA_DEVICE_MAX_CONNECTIONS", "PYTHONPATH",
    )
    ray.init(
        address=os.environ["RAY_ADDRESS"],
        runtime_env={"env_vars": {key: os.environ[key] for key in names if key in os.environ}},
    )
    sys.argv = [str(script), *sys.argv[2:]]
    try:
        runpy.run_path(str(script), run_name="__main__")
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
