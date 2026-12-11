"""Run the frozen three-seed DQN or PPO experiment one seed at a time.

From the project root:
    .venv/Scripts/python.exe -B scripts/training/run_training_batch.py --algo dqn
    .venv/Scripts/python.exe -B scripts/training/run_training_batch.py --algo ppo
    .venv/Scripts/python.exe -B scripts/training/run_training_batch.py --algo ppo --no-expand

Completed runs with matching step count are skipped; --force retrains them.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from configs.file_path import PROJECT_ROOT
from src.rag_env import RagEvidenceEnv


def load_config() -> dict:
    """Read the Day 10 settings and reject a changed observation schema."""
    path = PROJECT_ROOT / "configs" / "rl_train_config.json"
    with path.open(encoding="utf-8") as file:
        config = json.load(file)
    actual_fingerprint = RagEvidenceEnv(split="val").state_encoder.fingerprint()
    if actual_fingerprint != config["feature_fingerprint"]:
        raise ValueError("Feature schema changed after Day 10; freeze it again")
    return config


def completed_run(
    model_dir: Path, config: dict, algo: str, seed: int, no_expand: bool = False
) -> bool:
    """Check whether the requested model already finished the same experiment."""
    metadata_path = model_dir / "config.json"
    model_path = model_dir / "final_model.zip"
    if not metadata_path.is_file() or not model_path.is_file():
        return False
    with metadata_path.open(encoding="utf-8") as file:
        saved = json.load(file)
    return (
        saved.get("algorithm") == algo
        and saved.get("seed") == seed
        and saved.get("actual_timesteps") == config["steps_per_seed"]
        and saved.get("cost_lambda") == config["cost_lambda"]
        and saved.get("feature_fingerprint") == config["feature_fingerprint"]
        and saved.get("ablation", "none") == ("no_expand" if no_expand else "none")
    )


def command_for_seed(
    config: dict, algo: str, seed: int, no_expand: bool = False
) -> list[str]:
    """Build an argument list so each seed receives identical budgets/settings."""
    steps = config["steps_per_seed"]
    command = [
        sys.executable, "-B", str(PROJECT_ROOT / "scripts" / "training" / "train_rl.py"),
        "--algo", algo,
        "--steps", str(steps),
        "--seed", str(seed),
        "--cost-lambda", str(config["cost_lambda"]),
        "--eval-every", str(config["eval_every"]),
        "--eval-questions", str(config["eval_questions"]),
        "--device", config["device"],
        "--run-name", f"{algo}{'_no_expand' if no_expand else ''}_seed{seed}_{steps}steps",
    ]
    if no_expand:
        command.append("--no-expand")
    return command


def main() -> None:
    """Run missing seeds sequentially and stop immediately on a failed training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", choices=("dqn", "ppo"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-expand", action="store_true")
    args = parser.parse_args()
    config = load_config()
    seeds = args.seeds or config["seeds"]
    if any(seed not in config["seeds"] for seed in seeds):
        parser.error("--seeds must be selected from the frozen config")
    for seed in seeds:
        name = (
            f"{args.algo}{'_no_expand' if args.no_expand else ''}"
            f"_seed{seed}_{config['steps_per_seed']}steps"
        )
        model_dir = PROJECT_ROOT / "models" / "rl" / name
        if completed_run(model_dir, config, args.algo, seed, args.no_expand) and not args.force:
            print(f"Already complete; skipping {name}", flush=True)
            continue
        command = command_for_seed(config, args.algo, seed, args.no_expand)
        print(f"Starting {name}: {' '.join(command)}", flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=PROJECT_ROOT, check=True)
            if not completed_run(model_dir, config, args.algo, seed, args.no_expand):
                raise AssertionError(f"Training did not save a complete run: {name}")
    print(f"Batch {args.algo} finished for seeds {seeds}", flush=True)


if __name__ == "__main__":
    main()
