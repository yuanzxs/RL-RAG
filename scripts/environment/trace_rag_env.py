"""Write three complete, independently checked validation trajectories.

Run from the project root with:
    .venv/Scripts/python.exe -B scripts/environment/trace_rag_env.py

The CSV is an offline audit containing gold labels; it must never be used as
an observation or policy input.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from configs.file_path import result_path
from scripts.retrieval.bm25_baseline import get_gold_titles
from src.evidence_expand import candidate_sections, paragraph_text, tokenize
from src.rag_env import RagEvidenceEnv


# Indices are zero-based in code, one-based in the CSV for easier checking.
CASES = (
    (15, (2, 3), "expand_then_stop_complete"),
    (44, (3,), "stop_early_incomplete"),
    (57, (1, 2, 0, 0), "mixed_actions_budget_reached"),
)

FIELDS = (
    "case",
    "dataset_index",
    "question_id",
    "question",
    "gold_titles",
    "event",
    "action",
    "action_name",
    "next_candidates_before",
    "selected_index",
    "selected_title",
    "word_tokens_new_doc",
    "new_support_bonus",
    "retrieval_cost",
    "initial_reward_carried",
    "terminal_bonus",
    "step_reward",
    "cumulative_return",
    "read_titles_after",
    "all_support_read_after",
    "query_after",
    "stop_reason",
)


def audit_cases(cost_lambda: float) -> list[dict]:
    """Run three fixed episodes and independently verify each reward component."""
    env = RagEvidenceEnv(split="val", cost_lambda=cost_lambda)
    rows = []
    for dataset_index, actions, case in CASES:
        record = env.data.records[dataset_index]
        sections = candidate_sections(record)
        gold = get_gold_titles(record)
        _, info = env.reset(options={"index": dataset_index})
        first = info["selected_indices"][0]
        first_title = sections[first][0]
        first_tokens = len(tokenize(paragraph_text(sections[first])))
        initial_support = 0.5 if first_title in gold else 0.0
        initial_cost = cost_lambda * first_tokens / 256.0
        initial_reward = initial_support - initial_cost
        common = {
            "case": case,
            "dataset_index": dataset_index + 1,
            "question_id": record.get("id", record.get("_id")),
            "question": record["question"],
            "gold_titles": json.dumps(sorted(gold), ensure_ascii=False),
        }
        rows.append(
            {
                **common,
                "event": "reset: BM25 Top-1 read; reward carried to first step",
                "action": "",
                "action_name": "initial_bm25",
                "next_candidates_before": "",
                "selected_index": first,
                "selected_title": first_title,
                "word_tokens_new_doc": first_tokens,
                "new_support_bonus": initial_support,
                "retrieval_cost": -initial_cost,
                "initial_reward_carried": "",
                "terminal_bonus": 0.0,
                "step_reward": 0.0,
                "cumulative_return": 0.0,
                "read_titles_after": json.dumps(info["selected_titles"], ensure_ascii=False),
                "all_support_read_after": gold.issubset(set(info["selected_titles"])),
                "query_after": info["current_query"],
                "stop_reason": "",
            }
        )

        cumulative = 0.0
        for step_number, action in enumerate(actions):
            next_before = dict(info["next_indices"])
            _, reward, terminated, truncated, info = env.step(action)
            selected_index = info["last_selected_index"]
            title = "" if selected_index is None else sections[selected_index][0]
            if action != 3:
                assert selected_index == next_before[env.ACTION_NAMES[action]]
            new_support = 0.5 if title in gold else 0.0
            token_count = (
                0 if selected_index is None else
                len(tokenize(paragraph_text(sections[selected_index])))
            )
            cost = cost_lambda * token_count / 256.0
            carried = initial_reward if step_number == 0 else 0.0
            all_support = gold.issubset(set(info["selected_titles"]))
            terminal_bonus = 0.5 if terminated and all_support else 0.0
            expected = carried + new_support - cost + terminal_bonus
            if not math.isclose(reward, expected, abs_tol=1e-10):
                raise AssertionError(
                    f"{case} step {step_number + 1}: reward={reward}, expected={expected}"
                )
            cumulative += reward
            if len(set(info["selected_indices"])) != len(info["selected_indices"]):
                raise AssertionError(f"{case}: repeated document")
            if len(info["selected_indices"]) > env.max_docs:
                raise AssertionError(f"{case}: document budget exceeded")
            rows.append(
                {
                    **common,
                    "event": f"step_{step_number + 1}",
                    "action": action,
                    "action_name": env.ACTION_NAMES[action],
                    "next_candidates_before": json.dumps(next_before, ensure_ascii=False),
                    "selected_index": "" if selected_index is None else selected_index,
                    "selected_title": title,
                    "word_tokens_new_doc": token_count,
                    "new_support_bonus": new_support,
                    "retrieval_cost": -cost,
                    "initial_reward_carried": carried,
                    "terminal_bonus": terminal_bonus,
                    "step_reward": reward,
                    "cumulative_return": cumulative,
                    "read_titles_after": json.dumps(info["selected_titles"], ensure_ascii=False),
                    "all_support_read_after": all_support,
                    "query_after": info["current_query"],
                    "stop_reason": info["stop_reason"] or "",
                }
            )
            if truncated or (terminated != (step_number == len(actions) - 1)):
                raise AssertionError(f"{case}: action sequence is not a complete episode")
    return rows


def main() -> None:
    """Parse the cost coefficient and export the checked trajectory audit CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cost-lambda", type=float, default=0.1)
    parser.add_argument(
        "--output", type=Path,
        default=result_path("env_trajectories_val_3.csv"),
    )
    args = parser.parse_args()
    rows = audit_cases(args.cost_lambda)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Checked {len(CASES)} complete trajectories; wrote {args.output}")
    for row in rows:
        if row["stop_reason"]:
            print(
                f"  {row['case']}: return={row['cumulative_return']:.6f}, "
                f"read={row['read_titles_after']}, stop={row['stop_reason']}"
            )


if __name__ == "__main__":
    main()
