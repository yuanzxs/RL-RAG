"""Day 7: check the environment, seeded random policy and existing baselines.

Run from the project root:
    .venv/Scripts/python.exe -B scripts/environment/check_environment.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from gymnasium.utils.env_checker import check_env

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from configs.file_path import DATA_DIR, result_path
from src.rag_env import RagEvidenceEnv
from src.rl_metrics import aggregate_scores, score_selection


def read_csv(path: Path) -> list[dict]:
    """Read a prior baseline table while accepting either UTF-8 or UTF-8 BOM."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def read_json(path: Path) -> list[dict]:
    """Load a saved label-free retrieval selection cache for comparison."""
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def evaluate_saved_selection(env: RagEvidenceEnv, selections: list[list[int]]) -> dict:
    """Calculate policy-level metrics from stored candidate indices and raw records."""
    if len(selections) != len(env.data.records):
        raise ValueError("Selection cache length differs from validation split")
    rows = [
        score_selection(record, indices, env.cost_lambda)
        for record, indices in zip(env.data.records, selections)
    ]
    return aggregate_scores(rows)


def assert_prior_metric(actual: dict, expected: dict, fields: tuple[str, ...]) -> None:
    """Fail when newly computed baseline metrics disagree with existing tables."""
    for field in fields:
        if not math.isclose(float(actual[field]), float(expected[field]), abs_tol=1e-9):
            raise AssertionError(
                f"Existing baseline differs for {field}: {actual[field]} vs {expected[field]}"
            )


def check_baselines(env: RagEvidenceEnv) -> dict:
    """Recompute BM25, dense, threshold and expansion metrics from saved paths."""
    data = env.data
    bm25 = evaluate_saved_selection(
        env, [row["ranked_indices"][:3] for row in data.bm25_rankings]
    )
    dense = evaluate_saved_selection(
        env, [row["ranked_indices"][:3] for row in data.dense_rankings]
    )
    rule_cache = read_json(DATA_DIR / "rule_stop_val.json")
    expansion_cache = read_json(DATA_DIR / "evidence_expansion_val.json")
    for record, rule, expansion in zip(data.records, rule_cache, expansion_cache):
        if record["id"] != rule["id"] or record["id"] != expansion["id"]:
            raise ValueError("Saved policy cache is not aligned with validation questions")
    rule = evaluate_saved_selection(
        env, [row["selected_indices"] for row in rule_cache]
    )
    expansion = evaluate_saved_selection(
        env, [row["selected_indices"][:3] for row in expansion_cache]
    )

    bm25_prior = next(
        row for row in read_csv(result_path("bm25_baseline_val.csv"))
        if int(row["k"]) == 3
    )
    dense_prior = next(
        row for row in read_csv(result_path("dense_baseline_val.csv"))
        if int(row["k"]) == 3
    )
    policy_prior = read_csv(result_path("evidence_policy_baselines_val.csv"))
    rule_prior = next(row for row in policy_prior if row["policy"] == "rule_stop")
    expansion_prior = next(
        row for row in policy_prior
        if row["policy"] == "evidence_expansion" and row["k"] == "3"
    )
    common = ("mean_support_recall", "complete_hit_rate", "mean_selected_docs")
    for actual, prior in (
        (bm25, bm25_prior), (dense, dense_prior),
        (rule, rule_prior), (expansion, expansion_prior),
    ):
        assert_prior_metric(actual, prior, common)
    assert_prior_metric(
        rule, {"mean_word_tokens": rule_prior["mean_retrieved_word_tokens"]},
        ("mean_word_tokens",)
    )
    assert_prior_metric(
        expansion,
        {"mean_word_tokens": expansion_prior["mean_retrieved_word_tokens"]},
        ("mean_word_tokens",)
    )
    return {"bm25_top3": bm25, "dense_top3": dense,
            "rule_stop": rule, "expansion_top3": expansion}


def run_random_policy(env: RagEvidenceEnv, seed: int) -> tuple[dict, list[dict]]:
    """Run one reproducible random episode per validation question and audit it."""
    rng = np.random.default_rng(seed)
    rows = []
    scores = []
    for index, record in enumerate(env.data.records):
        observation, info = env.reset(options={"index": index})
        total_reward = 0.0
        actions = []
        while True:
            if not env.observation_space.contains(observation):
                raise AssertionError(f"Observation outside space at question {index + 1}")
            if any("gold" in key or "answer" in key or "support" in key for key in info):
                raise AssertionError("A label appeared in environment info")
            selected = info["selected_indices"]
            if len(selected) != len(set(selected)) or len(selected) > env.max_docs:
                raise AssertionError(f"Repeated document or budget overflow at {index + 1}")
            if any(next_index in selected for next_index in info["next_indices"].values()):
                raise AssertionError(f"An action proposes a read document at {index + 1}")
            action = int(rng.integers(env.action_space.n))
            actions.append(action)
            observation, reward, terminated, truncated, info = env.step(action)
            if truncated or not math.isfinite(reward):
                raise AssertionError(f"Invalid episode transition at {index + 1}")
            total_reward += reward
            if terminated:
                break
        scored = score_selection(record, info["selected_indices"], env.cost_lambda)
        if not math.isclose(total_reward, scored["expected_return"], abs_tol=1e-9):
            raise AssertionError(f"Reward sum differs from offline formula at {index + 1}")
        scores.append(scored)
        rows.append({
            "dataset_index": index + 1,
            "question_id": info["question_id"],
            "actions": json.dumps(actions),
            "selected_indices": json.dumps(info["selected_indices"]),
            "selected_titles": json.dumps(info["selected_titles"], ensure_ascii=False),
            "stop_reason": info["stop_reason"],
            "selected_docs": scored["selected_docs"],
            "word_tokens": scored["word_tokens"],
            "support_recall": scored["support_recall"],
            "complete_hit": scored["complete_hit"],
            "episode_return": total_reward,
        })
    summary = aggregate_scores(scores)
    summary["stop_frequency"] = sum(row["stop_reason"] == "agent_stop" for row in rows) / len(rows)
    return summary, rows


def write_outputs(report: dict, rows: list[dict]) -> None:
    """Save a compact gate report and question-level random-policy audit table."""
    with result_path("gate_val.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
    with result_path("random_episodes_val.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Run the Day 7 validation gate using the existing cached validation data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cost-lambda", type=float, default=0.1)
    args = parser.parse_args()
    env = RagEvidenceEnv(split="val", cost_lambda=args.cost_lambda)
    check_env(env, skip_render_check=True)
    baseline = check_baselines(env)
    random_summary, random_rows = run_random_policy(env, args.seed)
    report = {
        "split": "val", "seed": args.seed, "cost_lambda": args.cost_lambda,
        "gymnasium_check_env": "passed", "random_policy": random_summary,
        "baselines": baseline,
    }
    write_outputs(report, random_rows)
    print("Gymnasium checker, duplicate/budget/reward checks and cached baselines: passed")
    for name, metrics in [("random", random_summary), *baseline.items()]:
        print(
            f"{name:<15} return={metrics['mean_return']:.4f} "
            f"docs={metrics['mean_selected_docs']:.3f} "
            f"complete={metrics['complete_hit_rate']:.3f}"
        )
    print(f"Random stop frequency: {random_summary['stop_frequency']:.3f}")
    print(f"Reports: {result_path('gate_val.json')}")


if __name__ == "__main__":
    main()
