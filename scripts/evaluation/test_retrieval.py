"""Evaluate frozen retrieval policies on 500 held-out HotpotQA questions.

All model/checkpoint, baseline and answer-subset choices come from the Day 14
validation-only plan. This script does not alter that plan or tune test results.
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

import torch
from stable_baselines3 import DQN, PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from configs.file_path import DATA_DIR, PROJECT_ROOT, result_path
from src.evidence_expand import candidate_sections
from src.rag_env import RagEvidenceEnv
from src.rl_eval import evaluate_model_details
from src.rl_metrics import aggregate_scores, score_selection


def read_json(path: Path):
    """Load the frozen validation plan or a saved label-free test selection."""
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write a test summary or offline per-question audit with UTF-8 BOM."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate_frozen_model(spec: dict, config: dict) -> Path:
    """Require a validation-selected final model with the original feature schema."""
    model_dir = PROJECT_ROOT / "models" / "rl" / spec["run_name"]
    metadata = read_json(model_dir / "config.json")
    if (
        spec["checkpoint"] != "final_model.zip"
        or metadata["algorithm"] != spec["algorithm"]
        or metadata["seed"] != spec["seed"]
        or metadata["actual_timesteps"] != config["steps_per_seed"]
        or metadata["feature_fingerprint"] != config["feature_fingerprint"]
        or metadata["cost_lambda"] != config["cost_lambda"]
        or metadata.get("ablation", "none") != "none"
    ):
        raise ValueError(f"Frozen model metadata changed: {spec['run_name']}")
    return model_dir / spec["checkpoint"]


def learned_cases(env: RagEvidenceEnv, spec: dict, config: dict) -> list[dict]:
    """Roll out one fixed DQN/PPO checkpoint on all held-out questions."""
    model_path = validate_frozen_model(spec, config)
    model_class = DQN if spec["algorithm"] == "dqn" else PPO
    model = model_class.load(model_path, device="cpu")
    _, rows = evaluate_model_details(model, env, list(range(len(env.data.records))))
    return rows


def baseline_paths(env: RagEvidenceEnv) -> dict[str, list[list[int]]]:
    """Read frozen BM25/dense rankings and validation-calibrated rule paths."""
    records = env.data.records
    expansion = read_json(DATA_DIR / "evidence_expansion_test.json")
    rule = read_json(DATA_DIR / "rule_stop_test.json")
    if len(expansion) != len(records) or len(rule) != len(records):
        raise ValueError("Test baseline selection cache has wrong length")
    for record, expanded, stopped in zip(records, expansion, rule):
        if record["id"] != expanded["id"] or record["id"] != stopped["id"]:
            raise ValueError("Test baseline selections are not aligned")
        if stopped["threshold"] != 0.5:
            raise ValueError("Rule threshold differs from frozen validation value")
    return {
        "bm25_top5": [row["ranked_indices"][:5] for row in env.data.bm25_rankings],
        "dense_top5": [row["ranked_indices"][:5] for row in env.data.dense_rankings],
        "expansion_top5": [row["selected_indices"][:5] for row in expansion],
        "rule_stop": [row["selected_indices"] for row in rule],
    }


def fixed_cases(env: RagEvidenceEnv, selections: list[list[int]]) -> list[dict]:
    """Score a non-learning policy after its test retrieval paths are fixed."""
    output = []
    for index, (record, selected) in enumerate(zip(env.data.records, selections)):
        scored = score_selection(record, selected, env.cost_lambda)
        sections = candidate_sections(record)
        output.append({
            "dataset_index": index + 1,
            "question_id": record["id"],
            "question_type": record.get("type", ""),
            "selected_indices": selected,
            "selected_titles": [sections[item][0] for item in selected],
            "stop_reason": "fixed_policy",
            **scored,
        })
    if len(output) != len(env.data.records):
        raise ValueError("Fixed test paths are not aligned")
    return output


def save_label_free_selections(env: RagEvidenceEnv, sources: dict, plan: dict) -> Path:
    """Save only IDs and chosen indices for identical later answer prompts."""
    required = [
        "primary", "secondary", *plan["answer_baselines"],
    ]
    payload = {
        "split": "test",
        "question_count": len(env.data.records),
        "source_plan": "configs/frozen_evaluation.json",
        "policies": {
            name: [
                {"id": row["question_id"], "selected_indices": row["selected_indices"]}
                for row in sources[name]
            ]
            for name in required
        },
    }
    path = DATA_DIR / "frozen_test_selections.json"
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
    sample_indices = plan["test_answer_indices_zero_based"]
    if len(sample_indices) != 150 or len(set(sample_indices)) != 150:
        raise ValueError("Frozen 150-question sample has changed")
    sample_path = DATA_DIR / "frozen_answer_sample_150.json"
    with sample_path.open("w", encoding="utf-8") as file:
        json.dump({
            "split": "test", "selection_seed": plan["test_answer_sample_seed"],
            "items": [
                {"dataset_index": index + 1, "id": env.data.records[index]["id"]}
                for index in sample_indices
            ],
        }, file, ensure_ascii=False, indent=2)
    return path


def main() -> None:
    """Run exactly the preselected test comparisons and export read-only metrics."""
    torch.set_num_threads(min(4, torch.get_num_threads()))
    plan = read_json(PROJECT_ROOT / "configs" / "frozen_evaluation.json")
    config = read_json(PROJECT_ROOT / "configs" / "rl_train_config.json")
    if (
        not plan["frozen_before_test_retrieval"]
        or not plan["no_tuning_on_test_retrieval_results"]
        or plan["cost_lambda"] != config["cost_lambda"]
        or plan["test_retrieval_question_count"] != 500
    ):
        raise ValueError("Test evaluation choices were not frozen on validation")
    env = RagEvidenceEnv(split="test", cost_lambda=plan["cost_lambda"])
    if env.state_encoder.fingerprint() != config["feature_fingerprint"]:
        raise ValueError("Test feature schema differs from training")
    sources = {
        "primary": learned_cases(env, plan["retrieval_primary"], config),
        "secondary": learned_cases(env, plan["retrieval_cost_aware_secondary"], config),
    }
    sources.update({
        name: fixed_cases(env, paths)
        for name, paths in baseline_paths(env).items()
    })
    primary_budget = aggregate_scores(sources["primary"])["mean_selected_docs"]
    summary_rows = []
    audit_rows = []
    for policy, rows in sources.items():
        metrics = aggregate_scores(rows)
        summary_rows.append({
            "policy": policy,
            "model_run": (
                plan["retrieval_primary"]["run_name"] if policy == "primary"
                else plan["retrieval_cost_aware_secondary"]["run_name"]
                if policy == "secondary" else "fixed"
            ),
            "questions": metrics["questions"],
            "mean_support_recall": metrics["mean_support_recall"],
            "complete_hit_rate": metrics["complete_hit_rate"],
            "mean_selected_docs": metrics["mean_selected_docs"],
            "mean_word_tokens": metrics["mean_word_tokens"],
            "mean_return": metrics["mean_return"],
            "doc_budget_gap_from_primary": metrics["mean_selected_docs"] - primary_budget,
            "similar_doc_budget_to_primary": abs(metrics["mean_selected_docs"] - primary_budget) <= 0.25,
        })
        for row in rows:
            audit_rows.append({
                "policy": policy,
                "dataset_index": row["dataset_index"],
                "question_id": row["question_id"],
                "question_type": row["question_type"],
                "selected_indices": json.dumps(row["selected_indices"]),
                "selected_titles": json.dumps(row["selected_titles"], ensure_ascii=False),
                "support_recall": row["support_recall"],
                "complete_hit": row["complete_hit"],
                "selected_docs": row["selected_docs"],
                "word_tokens": row["word_tokens"],
                "return": row["expected_return"],
            })
    write_csv(result_path("test_retrieval_summary.csv"), summary_rows)
    write_csv(result_path("test_retrieval_cases.csv"), audit_rows)
    selection_path = save_label_free_selections(env, sources, plan)
    for row in summary_rows:
        print(
            f"{row['policy']:<15} complete={row['complete_hit_rate']:.3f} "
            f"docs={row['mean_selected_docs']:.3f} tokens={row['mean_word_tokens']:.1f}"
        )
    print(f"Frozen label-free selections: {selection_path}")


if __name__ == "__main__":
    main()
