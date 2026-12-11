"""Day 10: inspect DQN pilot scale/degeneration and freeze a comparison config.

Run from the project root:
    .venv/Scripts/python.exe -B scripts/training/diagnose_dqn_pilot.py
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

import torch
from stable_baselines3 import DQN

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from configs.file_path import PROJECT_ROOT, result_path
from src.rag_env import RagEvidenceEnv
from src.rl_eval import evaluate_model_details
from src.rl_metrics import aggregate_scores, score_selection


def read_pilot_log(path: Path) -> list[dict]:
    """Load ordered DQN checkpoints and verify their step counts are increasing."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows or any(
        int(right["timesteps"]) <= int(left["timesteps"])
        for left, right in zip(rows, rows[1:])
    ):
        raise ValueError("Pilot log is missing or its step counts are unordered")
    return rows


def evaluate_fixed_baselines(env: RagEvidenceEnv) -> dict:
    """Measure full-budget baselines against the same validation reward scale."""
    records = env.data.records
    bm25 = [row["ranked_indices"][:5] for row in env.data.bm25_rankings]
    dense = [row["ranked_indices"][:5] for row in env.data.dense_rankings]
    with (PROJECT_ROOT / "data" / "processed" / "evidence_expansion_val.json").open(
        encoding="utf-8"
    ) as file:
        expansion_cache = json.load(file)
    if len(expansion_cache) != len(records):
        raise ValueError("Expansion cache is not aligned with validation data")
    expansion = [row["selected_indices"][:5] for row in expansion_cache]
    return {
        name: aggregate_scores([
            score_selection(record, indices, env.cost_lambda)
            for record, indices in zip(records, selections)
        ])
        for name, selections in (
            ("bm25_top5", bm25), ("dense_top5", dense),
            ("expansion_top5", expansion),
        )
    }


def write_detail_rows(path: Path, rows: list[dict]) -> None:
    """Save question-level model choices and reward components for later review."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: json.dumps(value, ensure_ascii=False) if isinstance(value, list) else value
                for key, value in row.items()
            })


def diagnose(rows: list[dict], summary: dict, log: list[dict], baselines: dict) -> dict:
    """Quantify reward components, stop collapse and near-max retrieval behavior."""
    first, last = log[0], log[-1]
    full_budget_fraction = statistics.mean(row["selected_docs"] >= 5 for row in rows)
    components = {
        "mean_support_bonus": statistics.mean(row["support_bonus"] for row in rows),
        "mean_retrieval_cost": statistics.mean(row["retrieval_cost"] for row in rows),
        "mean_terminal_bonus": statistics.mean(row["terminal_bonus"] for row in rows),
    }
    if abs(
        components["mean_support_bonus"] - components["mean_retrieval_cost"]
        + components["mean_terminal_bonus"] - summary["mean_return"]
    ) > 1e-9:
        raise AssertionError("Mean reward does not match its three components")
    return {
        "pilot_step_count": int(last["timesteps"]),
        "pilot_first_checkpoint_return_100": float(first["val_mean_return"]),
        "pilot_last_checkpoint_return_100": float(last["val_mean_return"]),
        "pilot_first_checkpoint_docs_100": float(first["val_mean_selected_docs"]),
        "pilot_last_checkpoint_docs_100": float(last["val_mean_selected_docs"]),
        "full_validation_final_model": summary,
        "reward_components": components,
        "full_budget_fraction": full_budget_fraction,
        "immediate_stop_collapse": summary["immediate_stop_frequency"] > 0.8,
        "always_read_five_collapse": full_budget_fraction > 0.95,
        "baselines_at_five_documents": baselines,
        "interpretation": (
            "No immediate-stop collapse; retrieval remains close to the five-document "
            "cap because the support and completion bonuses outweigh a typical "
            "single-document cost at lambda=0.1. Keep this provisional coefficient "
            "for equal-budget DQN/PPO runs, then sweep it on validation only."
        ),
    }


def main() -> None:
    """Audit the pilot and write a shared formal-run configuration for both agents."""
    torch.set_num_threads(min(4, torch.get_num_threads()))
    pilot_dir = PROJECT_ROOT / "models" / "rl" / "dqn_pilot_seed42"
    with (pilot_dir / "config.json").open(encoding="utf-8") as file:
        pilot_config = json.load(file)
    if pilot_config.get("actual_timesteps") != 5000:
        raise ValueError("The expected 5,000-step DQN pilot is not complete")
    log = read_pilot_log(result_path("dqn_pilot_seed42_log.csv"))
    env = RagEvidenceEnv(split="val", cost_lambda=pilot_config["cost_lambda"])
    if env.state_encoder.fingerprint() != pilot_config["feature_fingerprint"]:
        raise ValueError("Pilot model and current state schema differ")
    model = DQN.load(pilot_dir / "final_model.zip", device="cpu")
    summary, rows = evaluate_model_details(model, env, list(range(500)))
    baselines = evaluate_fixed_baselines(env)
    report = diagnose(rows, summary, log, baselines)
    detail_path = result_path("dqn_pilot_full_val.csv")
    write_detail_rows(detail_path, rows)
    report_path = result_path("dqn_diagnosis.json")
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    # 30,720 is both within the planned 30k–60k range and divisible by PPO's
    # 512-step rollout, so DQN and PPO can consume exactly the same budget.
    config = {
        "seeds": [42, 43, 44],
        "steps_per_seed": 30_720,
        "cost_lambda": pilot_config["cost_lambda"],
        "eval_every": 2_048,
        "eval_questions": 100,
        "device": "cpu",
        "feature_fingerprint": env.state_encoder.fingerprint(),
        "training_split": "train",
        "validation_split": "val",
        "test_split_used_for_tuning": False,
    }
    config_path = PROJECT_ROOT / "configs" / "rl_train_config.json"
    with config_path.open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=2, ensure_ascii=False)
    print(
        f"Pilot full validation: return={summary['mean_return']:.4f}, "
        f"complete={summary['complete_hit_rate']:.3f}, "
        f"docs={summary['mean_selected_docs']:.2f}, "
        f"immediate stop={summary['immediate_stop_frequency']:.3f}"
    )
    print(f"Read-five fraction: {report['full_budget_fraction']:.3f}")
    print(f"Formal comparison: seeds={config['seeds']}, steps={config['steps_per_seed']}")
    print(f"Config: {config_path}; diagnosis: {report_path}")


if __name__ == "__main__":
    main()
