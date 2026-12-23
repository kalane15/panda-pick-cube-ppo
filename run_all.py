"""Reproduce the five runs and evaluate their last checkpoints."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

RUNS = {
    "baseline": 1001,
    "max_iters_500": 500,
    "box_target_strong": 1001,
    "qpos_strong": 1001,
    "no_gripper_box": 1001,
}


def run(folder, script, *args):
    log = folder / (Path(script).stem + ".log")
    command = [sys.executable, "-u", script, *map(str, args)]
    print(time.strftime("%H:%M:%S"), *command[2:], flush=True)
    with log.open("w", encoding="utf-8") as out:
        subprocess.run(command, env={**os.environ, "PYTHONUTF8": "1",
                       "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
                       "JAX_COMPILATION_CACHE_DIR": str(Path(".cache/jax").resolve())},
                       check=True, stdout=out, stderr=subprocess.STDOUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=RUNS)
    parser.add_argument("--stage", choices=["train", "eval", "both"], default="both")
    args = parser.parse_args()
    for name, count in RUNS.items():
        if args.only and args.only != name:
            continue
        folder = Path("logs", name)
        folder.mkdir(parents=True, exist_ok=True)
        checkpoint = folder / f"model_{count-1}.pt"
        manifest = folder / "run.json"
        finished = (checkpoint.exists() and manifest.exists()
                    and "seconds" in json.loads(manifest.read_text()))
        if args.stage != "eval" and not finished:
            if list(folder.glob("model_*.pt")):
                raise RuntimeError(f"Unfinished run. Move {folder} before retrying.")
            extra = ["--max_iters", count] if count != 1001 else []
            run(folder, "train.py", *extra, "--exp_name", name)
        if args.stage != "train":
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            run(folder, "inference.py", "--checkpoint", checkpoint, "--episodes", 10, "--metrics")


if __name__ == "__main__":
    main()
