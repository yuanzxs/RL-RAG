"""Compare validation retrieval policies and rescore fixed paths at several costs.

The learned policies were trained at lambda=0.1. Changing lambda in this
script changes only the reported reward; it does not retrain or change paths.
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from stable_baselines3 import DQN, PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from configs.file_path import DATA_DIR, PROJECT_ROOT, result_path
from scripts.retrieval.bm25_baseline import get_gold_titles
from src.rag_env import RagEvidenceEnv
from src.rl_eval import evaluate_model_details
from src.rl_metrics import score_selection


LAMBDAS = (0.05, 0.10, 0.20, 0.30, 0.50)


def read_json(path: Path):
    """Load frozen settings or a label-free saved selection cache."""
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write a validation comparison table with Excel-friendly UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def baseline_paths(env: RagEvidenceEnv) -> dict[str, list[list[int]]]:
    """Load BM25, dense, expansion and rule-stop paths without gold labels."""
    records = env.data.records
    expansion = read_json(DATA_DIR / "evidence_expansion_val.json")
    rule = read_json(DATA_DIR / "rule_stop_val.json")
    if len(expansion) != len(records) or len(rule) != len(records):
        raise ValueError("Saved validation selection lengths differ")
    for record, expanded, stopped in zip(records, expansion, rule):
        if record["id"] != expanded["id"] or record["id"] != stopped["id"]:
            raise ValueError("Saved selection IDs are not aligned")
    paths = {}
    for k in (1, 3, 5):
        paths[f"bm25_top{k}"] = [row["ranked_indices"][:k] for row in env.data.bm25_rankings]
        paths[f"dense_top{k}"] = [row["ranked_indices"][:k] for row in env.data.dense_rankings]
    for k in (3, 5):
        paths[f"expansion_top{k}"] = [row["selected_indices"][:k] for row in expansion]
    paths["rule_stop"] = [row["selected_indices"] for row in rule]
    return paths


def baseline_rows(env: RagEvidenceEnv, selections: list[list[int]]) -> list[dict]:
    """Turn selected candidate indices into offline coverage and cost components."""
    rows = []
    for record, indices in zip(env.data.records, selections):
        scored = score_selection(record, indices, 0.0)
        gold_count = len(get_gold_titles(record))
        rows.append({
            "support_recall": scored["support_recall"],
            "complete_hit": scored["complete_hit"],
            "selected_docs": scored["selected_docs"],
            "word_tokens": scored["word_tokens"],
            "support_bonus": 0.5 * gold_count * scored["support_recall"],
            "terminal_bonus": 0.5 * scored["complete_hit"],
        })
    return rows


def learned_rows(env: RagEvidenceEnv, config: dict) -> dict[tuple[str, int], list[dict]]:
    """Roll out each frozen final model once on all 500 validation questions."""
    output = {}
    for algo, model_class in (("dqn", DQN), ("ppo", PPO)):
        for seed in config["seeds"]:
            name = f"{algo}_seed{seed}_{config['steps_per_seed']}steps"
            model_path = PROJECT_ROOT / "models" / "rl" / name / "final_model.zip"
            model = model_class.load(model_path, device="cpu")
            _, output[(algo, seed)] = evaluate_model_details(
                model, env, list(range(len(env.data.records)))
            )
    return output


def summarize_paths(policy: str, seed: int | str, rows: list[dict], lam: float) -> dict:
    """Compute quality, document cost and counterfactual return at one lambda."""
    return {
        "policy": policy,
        "seed": seed,
        "trained_lambda": 0.1 if policy in ("dqn", "ppo") else "",
        "reported_lambda": lam,
        "selection_fixed_across_lambdas": True,
        "questions": len(rows),
        "complete_hit_rate": statistics.mean(row["complete_hit"] for row in rows),
        "mean_support_recall": statistics.mean(row["support_recall"] for row in rows),
        "mean_selected_docs": statistics.mean(row["selected_docs"] for row in rows),
        "mean_word_tokens": statistics.mean(row["word_tokens"] for row in rows),
        "mean_return": statistics.mean(
            row["support_bonus"] + row["terminal_bonus"]
            - lam * row["word_tokens"] / 256
            for row in rows
        ),
    }


def average_seeds(rows: list[dict], lam: float) -> list[dict]:
    """Add one three-seed mean row per learned algorithm for concise plots."""
    averaged = []
    for algo in ("dqn", "ppo"):
        members = [row for row in rows if row["policy"] == algo and row["reported_lambda"] == lam]
        if len(members) != 3:
            raise ValueError("Expected three learned seeds")
        output = dict(members[0])
        output["seed"] = "mean_of_3"
        for field in (
            "complete_hit_rate", "mean_support_recall", "mean_selected_docs",
            "mean_word_tokens", "mean_return",
        ):
            output[field] = statistics.mean(row[field] for row in members)
        averaged.append(output)
    return averaged


def draw_quality_cost(rows: list[dict], path: Path) -> None:
    """Plot support completeness against retrieved word-token count at lambda 0.1."""
    chosen = [
        row for row in rows if row["reported_lambda"] == 0.1
        and (row["seed"] == "" or row["seed"] == "mean_of_3")
        and not row["policy"].endswith("top1")
    ]
    label_offsets = {
        "dense_top3": (4, -13), "rule_stop": (4, 10),
        "bm25_top3": (4, 5), "dense_top5": (4, -13),
        "bm25_top5": (4, 5), "expansion_top5": (-85, 5),
    }
    figure, axis = plt.subplots(figsize=(9, 6), constrained_layout=True)
    for row in chosen:
        policy = row["policy"]
        color = "tab:red" if policy == "dqn" else (
            "tab:purple" if policy == "ppo" else "tab:blue"
        )
        axis.scatter(row["mean_word_tokens"], row["complete_hit_rate"], color=color, s=55)
        axis.annotate(policy, (row["mean_word_tokens"], row["complete_hit_rate"]),
                      xytext=label_offsets.get(policy, (4, 5)),
                      textcoords="offset points", fontsize=8)
    axis.set(
        xlabel="mean retrieved regex-word tokens per question",
        ylabel="complete supporting-document hit rate",
        title="Validation evidence quality versus retrieval cost",
        xlim=(0, None), ylim=(0, 1),
    )
    axis.grid(alpha=0.25)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def draw_reward_sweep(rows: list[dict], path: Path) -> None:
    """Show how fixed paths are reweighted by lambda without retraining them."""
    names = ("dqn", "ppo", "bm25_top5", "dense_top5", "expansion_top5", "rule_stop")
    figure, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for policy in names:
        subset = [
            row for row in rows if row["policy"] == policy
            and row["seed"] in ("", "mean_of_3")
        ]
        subset.sort(key=lambda row: row["reported_lambda"])
        axis.plot(
            [row["reported_lambda"] for row in subset],
            [row["mean_return"] for row in subset],
            marker="o", label=policy,
        )
    axis.set(
        xlabel="reported cost coefficient lambda",
        ylabel="mean return for fixed retrieval paths",
        title="Validation reward reweighting (no retraining)",
    )
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main() -> None:
    """Produce fixed-path lambda sweep and quality-cost comparisons on validation."""
    torch.set_num_threads(min(4, torch.get_num_threads()))
    config = read_json(PROJECT_ROOT / "configs" / "rl_train_config.json")
    env = RagEvidenceEnv(split="val", cost_lambda=config["cost_lambda"])
    if env.state_encoder.fingerprint() != config["feature_fingerprint"]:
        raise ValueError("Feature schema changed since the formal training")
    paths = {
        (name, ""): baseline_rows(env, selections)
        for name, selections in baseline_paths(env).items()
    }
    paths.update(learned_rows(env, config))
    rows = []
    for lam in LAMBDAS:
        rows.extend(
            summarize_paths(policy, seed, episodes, lam)
            for (policy, seed), episodes in paths.items()
        )
        rows.extend(average_seeds(rows, lam))
    write_csv(result_path("cost_sweep_val.csv"), rows)
    draw_quality_cost(rows, result_path("quality_cost_val.png"))
    draw_reward_sweep(rows, result_path("reward_sweep_val.png"))
    print(
        f"Compared {len(paths)} fixed policies/seed paths at {len(LAMBDAS)} "
        "reported lambda values; learned actions were trained only at lambda=0.1"
    )
    print(f"Saved {result_path('cost_sweep_val.csv')}")


if __name__ == "__main__":
    main()
