"""Summarize no-expansion DQN and question types, then freeze test decisions.

This script reads train/validation artifacts only. It selects models by the
already reported full-validation return before any held-out test evaluation.
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import DQN, PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from configs.file_path import DATA_DIR, PROJECT_ROOT, result_path
from src.ablation_env import NoExpansionWrapper
from src.rag_env import RagEvidenceEnv
from src.rl_eval import evaluate_model_details
from src.rl_metrics import aggregate_scores, score_selection


def read_json(path: Path):
    """Load a frozen training configuration or label-free retrieval cache."""
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def read_csv(path: Path) -> list[dict]:
    """Read seed-level validation results without depending on Excel settings."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict]) -> None:
    """Export a reproducible group or ablation table with stable column order."""
    if not rows:
        raise ValueError("No rows to write")
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def baseline_episode_rows(env: RagEvidenceEnv, policy: str, indices: list[list[int]]) -> list[dict]:
    """Score deterministic saved paths by question type after retrieval ends."""
    output = []
    for record, selected in zip(env.data.records, indices):
        scored = score_selection(record, selected, env.cost_lambda)
        output.append({"question_type": record.get("type", ""), **scored})
    if len(output) != len(env.data.records):
        raise ValueError(f"{policy} selections are not aligned")
    return output


def baseline_group_sources(env: RagEvidenceEnv) -> dict[tuple[str, str], list[dict]]:
    """Prepare BM25, dense, expansion and score-stop validation episodes."""
    expansion = read_json(DATA_DIR / "evidence_expansion_val.json")
    rule = read_json(DATA_DIR / "rule_stop_val.json")
    if len(expansion) != len(env.data.records) or len(rule) != len(env.data.records):
        raise ValueError("Saved validation baseline caches have wrong length")
    selections = {
        "bm25_top5": [row["ranked_indices"][:5] for row in env.data.bm25_rankings],
        "dense_top5": [row["ranked_indices"][:5] for row in env.data.dense_rankings],
        "expansion_top5": [row["selected_indices"][:5] for row in expansion],
        "rule_stop": [row["selected_indices"] for row in rule],
    }
    return {
        (policy, ""): baseline_episode_rows(env, policy, paths)
        for policy, paths in selections.items()
    }


def learned_group_sources(env: RagEvidenceEnv, config: dict) -> dict[tuple[str, int], list[dict]]:
    """Evaluate final DQN/PPO and no-expansion DQN models on all validation IDs."""
    sources = {}
    for policy, model_class in (
        ("dqn", DQN), ("ppo", PPO), ("dqn_no_expand", DQN),
    ):
        for seed in config["seeds"]:
            name = f"{policy}_seed{seed}_{config['steps_per_seed']}steps"
            model_dir = PROJECT_ROOT / "models" / "rl" / name
            metadata = read_json(model_dir / "config.json")
            expected_ablation = "no_expand" if policy == "dqn_no_expand" else "none"
            if (
                metadata.get("actual_timesteps") != config["steps_per_seed"]
                or metadata.get("cost_lambda") != config["cost_lambda"]
                or metadata.get("feature_fingerprint") != config["feature_fingerprint"]
                or metadata.get("ablation", "none") != expected_ablation
            ):
                raise ValueError(f"Unequal ablation/training budget: {name}")
            model = model_class.load(model_dir / "final_model.zip", device="cpu")
            policy_env = NoExpansionWrapper(env) if policy == "dqn_no_expand" else env
            if policy == "dqn_no_expand" and (
                metadata.get("observation_fingerprint")
                != policy_env.observation_fingerprint()
            ):
                raise ValueError(f"Ablation mask differs from saved model: {name}")
            _, sources[(policy, seed)] = evaluate_model_details(
                model, policy_env, list(range(len(env.data.records)))
            )
            if policy == "dqn_no_expand":
                if any(2 in row["actions"] for row in sources[(policy, seed)]):
                    raise AssertionError("The ablation selected expansion")
    return sources


def group_metrics(sources: dict) -> list[dict]:
    """Aggregate bridge and comparison questions separately for every policy."""
    output = []
    for (policy, seed), rows in sources.items():
        for question_type in ("bridge", "comparison"):
            subset = [row for row in rows if row["question_type"] == question_type]
            summary = aggregate_scores(subset)
            output.append({
                "policy": policy, "seed": seed, "question_type": question_type,
                **summary,
            })
    return output


def ablation_comparison(sources: dict, seeds: list[int]) -> list[dict]:
    """Pair each full DQN with its same-seed no-expansion variant."""
    rows = []
    for seed in seeds:
        full = aggregate_scores(sources[("dqn", seed)])
        ablated = aggregate_scores(sources[("dqn_no_expand", seed)])
        rows.append({
            "seed": seed,
            "full_complete_hit_rate": full["complete_hit_rate"],
            "no_expand_complete_hit_rate": ablated["complete_hit_rate"],
            "complete_hit_difference": full["complete_hit_rate"] - ablated["complete_hit_rate"],
            "full_mean_return": full["mean_return"],
            "no_expand_mean_return": ablated["mean_return"],
            "return_difference": full["mean_return"] - ablated["mean_return"],
            "full_mean_docs": full["mean_selected_docs"],
            "no_expand_mean_docs": ablated["mean_selected_docs"],
            "full_word_tokens": full["mean_word_tokens"],
            "no_expand_word_tokens": ablated["mean_word_tokens"],
        })
    return rows


def freeze_plan(config: dict) -> dict:
    """Select final checkpoints from validation and fix a 150-ID test sample."""
    candidates = []
    for algo in ("dqn", "ppo"):
        for row in read_csv(result_path(f"{algo}_formal_full_val.csv")):
            candidates.append((float(row["mean_return"]), algo, int(row["seed"])))
    best_return, best_algo, best_seed = max(candidates)
    best_dqn_seed = max(
        (float(row["mean_return"]), int(row["seed"]))
        for row in read_csv(result_path("dqn_formal_full_val.csv"))
    )[1]
    sample = sorted(
        int(index) for index in np.random.default_rng(42).choice(500, 150, replace=False)
    )
    return {
        "frozen_before_test_retrieval": True,
        "selection_source": "validation mean return from final models only",
        "training_split": "train", "selection_split": "val",
        "retrieval_primary": {
            "algorithm": best_algo, "seed": best_seed,
            "run_name": f"{best_algo}_seed{best_seed}_{config['steps_per_seed']}steps",
            "checkpoint": "final_model.zip", "validation_mean_return": best_return,
        },
        "retrieval_cost_aware_secondary": {
            "algorithm": "dqn", "seed": best_dqn_seed,
            "run_name": f"dqn_seed{best_dqn_seed}_{config['steps_per_seed']}steps",
            "checkpoint": "final_model.zip",
        },
        "answer_baselines": ["bm25_top5", "dense_top5"],
        "additional_retrieval_comparisons": ["expansion_top5", "rule_stop"],
        "cost_lambda": config["cost_lambda"],
        "max_selected_documents": 5,
        "test_retrieval_question_count": 500,
        "test_answer_indices_zero_based": sample,
        "test_answer_sample_seed": 42,
        "answer_prompt_principles": [
            "Use only the supplied retrieved paragraphs as evidence.",
            "Return one short exact answer in a machine-readable JSON field named answer.",
            "Use the same prompt, document order and extraction for every policy.",
            "Never place gold answers or supporting-fact labels in a model request.",
        ],
        "no_tuning_on_test_retrieval_results": True,
    }


def main() -> None:
    """Save validation ablation/groups and freeze model/test choices before Day 15."""
    torch.set_num_threads(min(4, torch.get_num_threads()))
    config = read_json(PROJECT_ROOT / "configs" / "rl_train_config.json")
    env = RagEvidenceEnv(split="val", cost_lambda=config["cost_lambda"])
    sources = baseline_group_sources(env)
    sources.update(learned_group_sources(env, config))
    groups = group_metrics(sources)
    ablation = ablation_comparison(sources, config["seeds"])
    write_csv(result_path("bridge_comparison_val.csv"), groups)
    write_csv(result_path("dqn_no_expansion_ablation_val.csv"), ablation)
    plan = freeze_plan(config)
    plan_path = PROJECT_ROOT / "configs" / "frozen_evaluation.json"
    with plan_path.open("w", encoding="utf-8") as file:
        json.dump(plan, file, indent=2, ensure_ascii=False)
    print(f"Primary validation model: {plan['retrieval_primary']['run_name']}")
    print(
        "Mean full-minus-ablated DQN complete-hit difference: "
        f"{statistics.mean(row['complete_hit_difference'] for row in ablation):+.3f}"
    )
    print(f"Frozen plan: {plan_path}")


if __name__ == "__main__":
    main()
