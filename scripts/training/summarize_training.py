"""Summarize all formal seeds and draw validation learning curves.

From the project root:
    .venv/Scripts/python.exe -B scripts/training/summarize_training.py --algo dqn
    .venv/Scripts/python.exe -B scripts/training/summarize_training.py --algo ppo
    .venv/Scripts/python.exe -B scripts/training/summarize_training.py --algo ppo --no-expand
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from stable_baselines3 import DQN, PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from configs.file_path import PROJECT_ROOT, result_path
from src.ablation_env import NoExpansionWrapper
from src.rag_env import RagEvidenceEnv
from src.rl_eval import evaluate_model


def read_csv(path: Path) -> list[dict]:
    """Load a training curve written by the shared progress callback."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict]) -> None:
    """Save comparable seed-level or checkpoint-level metrics with BOM for Excel."""
    if not rows:
        raise ValueError("Cannot write an empty training summary")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate_run(
    metadata: dict, config: dict, algo: str, seed: int,
    no_expand: bool, observation_fingerprint: str, eval_indices: list[int],
) -> None:
    """Reject changed budgets, validation IDs, action spaces, or masked features."""
    required = {
        "algorithm": algo,
        "seed": seed,
        "actual_timesteps": config["steps_per_seed"],
        "cost_lambda": config["cost_lambda"],
        "feature_fingerprint": config["feature_fingerprint"],
        "validation_questions": config["eval_questions"],
        "validation_indices_zero_based": eval_indices,
        "ablation": "no_expand" if no_expand else "none",
        "action_count": 3 if no_expand else 4,
        "observation_fingerprint": observation_fingerprint,
    }
    for key, expected in required.items():
        # Original four-action runs predate these three metadata fields. Their
        # missing values mean the original environment, not a missing ablation.
        legacy_defaults = {
            "ablation": "none",
            "action_count": 4,
            "observation_fingerprint": metadata.get("feature_fingerprint"),
        }
        actual = metadata.get(key, legacy_defaults.get(key) if not no_expand else None)
        if actual != expected:
            raise ValueError(f"Run {algo} seed {seed} has mismatched {key}")


def compare_with_full_policy(
    algo: str, config: dict, ablated_rows: list[dict], eval_indices: list[int],
) -> list[dict]:
    """Pair each no-expansion seed with its full-action validation result."""
    full_rows = read_csv(result_path(f"{algo}_formal_full_val.csv"))
    full_by_seed = {int(row["seed"]): row for row in full_rows}
    ablated_by_seed = {int(row["seed"]): row for row in ablated_rows}
    expected_seeds = set(config["seeds"])
    if set(full_by_seed) != expected_seeds or set(ablated_by_seed) != expected_seeds:
        raise ValueError("Full and ablated summaries must contain the same frozen seeds")
    output = []
    for seed in config["seeds"]:
        full = full_by_seed[seed]
        ablated = ablated_by_seed[seed]
        full_metadata_path = (
            PROJECT_ROOT / "models" / "rl"
            / f"{algo}_seed{seed}_{config['steps_per_seed']}steps" / "config.json"
        )
        with full_metadata_path.open(encoding="utf-8") as file:
            full_metadata = json.load(file)
        validate_run(
            full_metadata, config, algo, seed, False,
            config["feature_fingerprint"], eval_indices,
        )
        if (
            int(full["actual_timesteps"]) != config["steps_per_seed"]
            or float(full["cost_lambda"]) != config["cost_lambda"]
        ):
            raise ValueError(f"Full {algo} seed {seed} used a different budget")
        output.append({
            "seed": seed,
            "full_complete_hit_rate": float(full["complete_hit_rate"]),
            "no_expand_complete_hit_rate": float(ablated["complete_hit_rate"]),
            "complete_hit_difference": (
                float(full["complete_hit_rate"])
                - float(ablated["complete_hit_rate"])
            ),
            "full_mean_return": float(full["mean_return"]),
            "no_expand_mean_return": float(ablated["mean_return"]),
            "return_difference": (
                float(full["mean_return"]) - float(ablated["mean_return"])
            ),
            "full_mean_docs": float(full["mean_selected_docs"]),
            "no_expand_mean_docs": float(ablated["mean_selected_docs"]),
            "full_word_tokens": float(full["mean_word_tokens"]),
            "no_expand_word_tokens": float(ablated["mean_word_tokens"]),
        })
    return output


def draw_curve(algo: str, curves: dict[int, list[dict]], output: Path) -> None:
    """Plot each seed's validation return and document budget against env steps."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for seed, rows in curves.items():
        steps = [int(row["timesteps"]) for row in rows]
        axes[0].plot(steps, [float(row["val_mean_return"]) for row in rows], label=f"seed {seed}")
        axes[1].plot(steps, [float(row["val_mean_selected_docs"]) for row in rows], label=f"seed {seed}")
    axes[0].set(title=f"{algo.upper()} validation return (100 questions)", xlabel="environment steps", ylabel="mean return")
    axes[1].set(title=f"{algo.upper()} documents (100 questions)", xlabel="environment steps", ylabel="mean selected documents")
    axes[1].set_ylim(0, 5.2)
    axes[1].axhline(5, color="gray", linestyle="--", linewidth=1, label="document cap")
    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main() -> None:
    """Verify all seeds, evaluate final models on 500 val questions and save plots."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", choices=("dqn", "ppo"), required=True)
    parser.add_argument("--no-expand", action="store_true", help="Summarize the three-action ablation")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    with (PROJECT_ROOT / "configs" / "rl_train_config.json").open(encoding="utf-8") as file:
        config = json.load(file)
    base_env = RagEvidenceEnv(split="val", cost_lambda=config["cost_lambda"])
    if base_env.state_encoder.fingerprint() != config["feature_fingerprint"]:
        raise ValueError("Current feature schema does not match the formal runs")
    env = NoExpansionWrapper(base_env) if args.no_expand else base_env
    observation_fingerprint = (
        env.observation_fingerprint() if args.no_expand
        else base_env.state_encoder.fingerprint()
    )
    eval_indices = np.linspace(
        0, len(base_env.data.records) - 1, config["eval_questions"], dtype=int
    ).tolist()
    variant = f"{args.algo}_no_expand" if args.no_expand else args.algo
    model_class = DQN if args.algo == "dqn" else PPO
    summary_rows = []
    curve_rows = []
    curves = {}
    for seed in config["seeds"]:
        run_name = f"{variant}_seed{seed}_{config['steps_per_seed']}steps"
        model_dir = PROJECT_ROOT / "models" / "rl" / run_name
        with (model_dir / "config.json").open(encoding="utf-8") as file:
            metadata = json.load(file)
        validate_run(
            metadata, config, args.algo, seed, args.no_expand,
            observation_fingerprint, eval_indices,
        )
        curve = read_csv(result_path(f"{run_name}_log.csv"))
        if not curve or int(curve[-1]["timesteps"]) != config["steps_per_seed"]:
            raise ValueError(f"Incomplete training log: {run_name}")
        curves[seed] = curve
        curve_rows.extend({"algorithm": variant, "seed": seed, **row} for row in curve)
        model = model_class.load(model_dir / "final_model.zip", device="cpu")
        full = evaluate_model(model, env, list(range(len(base_env.data.records))))
        summary_rows.append({
            "algorithm": variant, "seed": seed,
            "actual_timesteps": metadata["actual_timesteps"],
            "cost_lambda": config["cost_lambda"],
            "mean_return": full["mean_return"],
            "complete_hit_rate": full["complete_hit_rate"],
            "mean_support_recall": full["mean_support_recall"],
            "mean_selected_docs": full["mean_selected_docs"],
            "mean_word_tokens": full["mean_word_tokens"],
            "stop_frequency": full["stop_frequency"],
            "immediate_stop_frequency": full["immediate_stop_frequency"],
            "training_seconds": metadata["training_seconds"],
        })
        print(
            f"{variant.upper()} seed {seed}: return={full['mean_return']:.4f}, "
            f"complete={full['complete_hit_rate']:.3f}, docs={full['mean_selected_docs']:.2f}",
            flush=True,
        )
    write_csv(result_path(f"{variant}_formal_full_val.csv"), summary_rows)
    write_csv(result_path(f"{variant}_formal_curves.csv"), curve_rows)
    draw_curve(variant, curves, result_path(f"{variant}_formal_learning_curve.png"))
    if args.no_expand:
        comparison = compare_with_full_policy(
            args.algo, config, summary_rows, eval_indices,
        )
        write_csv(result_path(f"{args.algo}_no_expansion_ablation_val.csv"), comparison)
    print(f"All {variant.upper()} seeds share {config['steps_per_seed']} environment steps")


if __name__ == "__main__":
    main()
