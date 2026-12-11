"""Day 12: verify DQN/PPO use identical data, features and env step budgets."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from configs.file_path import PROJECT_ROOT, result_path


def read_json(path: Path) -> dict:
    """Read one frozen configuration or saved training-run metadata file."""
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def read_csv(path: Path) -> list[dict]:
    """Read saved learning checkpoints or full-validation model metrics."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write paired seed metrics so the algorithms can be compared directly."""
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_seed(config: dict, seed: int) -> dict:
    """Check both algorithms' metadata and equal checkpoint step sequences."""
    saved = {}
    timelines = {}
    for algo in ("dqn", "ppo"):
        name = f"{algo}_seed{seed}_{config['steps_per_seed']}steps"
        run_dir = PROJECT_ROOT / "models" / "rl" / name
        if not (run_dir / "final_model.zip").is_file():
            raise FileNotFoundError(f"Missing formal model for {name}")
        metadata = read_json(run_dir / "config.json")
        for key, expected in (
            ("seed", seed),
            ("algorithm", algo),
            ("actual_timesteps", config["steps_per_seed"]),
            ("cost_lambda", config["cost_lambda"]),
            ("feature_fingerprint", config["feature_fingerprint"]),
            ("training_split", "train"),
            ("validation_split", "val"),
            ("validation_questions", config["eval_questions"]),
        ):
            if metadata.get(key) != expected:
                raise AssertionError(f"{name}: unequal {key}")
        saved[algo] = metadata
        timelines[algo] = [
            int(row["timesteps"])
            for row in read_csv(result_path(f"{name}_log.csv"))
        ]
    if saved["dqn"]["validation_indices_zero_based"] != saved["ppo"]["validation_indices_zero_based"]:
        raise AssertionError(f"Seed {seed}: validation question sets differ")
    if timelines["dqn"] != timelines["ppo"]:
        raise AssertionError(f"Seed {seed}: checkpoint steps differ")
    return {
        "seed": seed,
        "environment_steps_each": config["steps_per_seed"],
        "checkpoint_steps": timelines["dqn"],
        "same_feature_fingerprint": True,
        "same_validation_indices": True,
        "same_cost_lambda": True,
    }


def pair_metrics(config: dict) -> list[dict]:
    """Pair 500-question final-model metrics for the same three random seeds."""
    dqn = {int(row["seed"]): row for row in read_csv(result_path("dqn_formal_full_val.csv"))}
    ppo = {int(row["seed"]): row for row in read_csv(result_path("ppo_formal_full_val.csv"))}
    if set(dqn) != set(config["seeds"]) or set(ppo) != set(config["seeds"]):
        raise AssertionError("Formal result tables have different or missing seeds")
    rows = []
    for seed in config["seeds"]:
        rows.append({
            "seed": seed,
            "env_steps_each": config["steps_per_seed"],
            "dqn_return": dqn[seed]["mean_return"],
            "ppo_return": ppo[seed]["mean_return"],
            "dqn_complete_hit_rate": dqn[seed]["complete_hit_rate"],
            "ppo_complete_hit_rate": ppo[seed]["complete_hit_rate"],
            "dqn_mean_docs": dqn[seed]["mean_selected_docs"],
            "ppo_mean_docs": ppo[seed]["mean_selected_docs"],
            "dqn_word_tokens": dqn[seed]["mean_word_tokens"],
            "ppo_word_tokens": ppo[seed]["mean_word_tokens"],
            "dqn_stop_frequency": dqn[seed]["stop_frequency"],
            "ppo_stop_frequency": ppo[seed]["stop_frequency"],
        })
    return rows


def main() -> None:
    """Produce a machine-checkable parity report and paired validation table."""
    config = read_json(PROJECT_ROOT / "configs" / "rl_train_config.json")
    checks = [check_seed(config, seed) for seed in config["seeds"]]
    paired = pair_metrics(config)
    report = {
        "seeds": config["seeds"],
        "environment_steps_per_seed_and_algorithm": config["steps_per_seed"],
        "cost_lambda": config["cost_lambda"],
        "feature_fingerprint": config["feature_fingerprint"],
        "test_split_used": False,
        "checks": checks,
    }
    output = result_path("training_parity.json")
    with output.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
    write_csv(result_path("dqn_ppo_paired_val.csv"), paired)
    print(
        f"Parity passed: {len(checks)} paired seeds, "
        f"{config['steps_per_seed']} environment steps per model, "
        "same features and validation indices"
    )
    print(f"Report: {output}")


if __name__ == "__main__":
    main()
