"""Score cached answers on frozen IDs using HotpotQA answer EM and F1.

The script reads local answer files only; it never calls an API. An incomplete
policy is visibly marked pending, and its partial score is kept separate from
the final result to avoid treating an unfinished sample as a fair comparison.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from configs.file_path import ANSWER_RUNS_DIR, DATA_DIR, PROJECT_ROOT, SPLIT_FILES
from src.answer_metrics import answer_em_f1


POLICIES = (
    "primary", "secondary",
    "ppo_seed42", "ppo_seed413", "ppo_seed1211",
    "dqn_seed42", "dqn_seed413", "dqn_seed1211",
    "bm25_top5", "dense_top5",
)


def read_json(path: Path):
    """Load the frozen answer plan or processed questions."""
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def read_answer_rows(path: Path) -> list[dict]:
    """Load one policy's cached answer summary, or an empty pending set."""
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write a reproducible CSV table with a stable column order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate_rows(rows: list[dict], policy: str, indices: list[int], records: list[dict]) -> dict[int, dict]:
    """Reject duplicate, wrong-policy, wrong-question and non-frozen answers."""
    allowed = set(indices)
    by_index = {}
    for row in rows:
        index = int(row["dataset_index"]) - 1
        if (
            index not in allowed
            or index in by_index
            or row["question_id"] != records[index]["id"]
            or row["policy"] != policy
        ):
            raise ValueError(f"Answer CSV is not aligned to frozen {policy} questions")
        by_index[index] = row
    return by_index


def question_rows(policy: str, indices: list[int], records: list[dict], answers: dict[int, dict]) -> list[dict]:
    """Score only cached completed answers; keep pending rows visibly empty."""
    scored = []
    for index in indices:
        record = records[index]
        result = answers.get(index)
        status = "pending" if result is None else result["status"]
        success = status == "completed"
        answer = result["answer"] if success else ""
        em, f1 = answer_em_f1(answer, record["answer"]) if success else ("", "")
        scored.append({
            "dataset_index": index + 1,
            "question_id": record["id"],
            "policy": policy,
            "question_type": record.get("type", ""),
            "level": record.get("level", ""),
            "status": status,
            "answer": answer,
            "gold_answer": record["answer"] if success else "",
            "em": em,
            "f1": f1,
            "input_tokens": "" if result is None else result.get("input_tokens", ""),
            "cached_input_tokens": "" if result is None else result.get("cached_input_tokens", ""),
            "output_tokens": "" if result is None else result.get("output_tokens", ""),
        })
    return scored


def summarize(policy: str, split: str, rows: list[dict], group: str) -> dict:
    """Report coverage, returned token totals and complete-group EM/F1."""
    subset = rows if group == "all" else [row for row in rows if row["question_type"] == group]
    completed = [row for row in subset if row["status"] == "completed"]
    done = len(completed) == len(subset)
    em = sum(float(row["em"]) for row in completed) / len(completed) if completed else 0.0
    f1 = sum(float(row["f1"]) for row in completed) / len(completed) if completed else 0.0
    return {
        "split": split,
        "policy": policy,
        "question_type": group,
        "expected_questions": len(subset),
        "completed_questions": len(completed),
        "complete": done,
        "answer_em": em if done and subset else "",
        "answer_f1": f1 if done and subset else "",
        "partial_em_completed_only": em if completed and not done else "",
        "partial_f1_completed_only": f1 if completed and not done else "",
        "usage_reported_questions": sum(row["input_tokens"] not in ("", None) for row in subset),
        "total_input_tokens": sum(int(row["input_tokens"]) for row in subset if row["input_tokens"] not in ("", None)),
        "total_cached_input_tokens": sum(int(row["cached_input_tokens"]) for row in subset if row["cached_input_tokens"] not in ("", None)),
        "total_output_tokens": sum(int(row["output_tokens"]) for row in subset if row["output_tokens"] not in ("", None)),
    }


def main() -> None:
    """Score frozen validation or test subsets without changing retrieval choices."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--policies", nargs="+", choices=POLICIES)
    parser.add_argument("--run-id", required=True, help="Folder name used by batch_answers.py")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.run_id):
        parser.error("--run-id must use letters, digits, underscore or hyphen")
    run_dir = ANSWER_RUNS_DIR / args.run_id
    policies = args.policies or (["primary"] if args.split == "val" else ["primary", "bm25_top5", "dense_top5"])
    config = read_json(PROJECT_ROOT / "configs" / "frozen_answer_config.json")
    indices = config["validation_trial_indices_zero_based"] if args.split == "val" else config["test_indices_zero_based"]
    records = read_json(DATA_DIR / SPLIT_FILES[args.split])
    if len(indices) != len(set(indices)) or any(index < 0 or index >= len(records) for index in indices):
        raise ValueError("Frozen answer IDs are invalid")
    details = []
    summaries = []
    for policy in policies:
        path = run_dir / f"{args.split}_{policy}_answers.csv"
        answers = validate_rows(read_answer_rows(path), policy, indices, records)
        rows = question_rows(policy, indices, records, answers)
        details.extend(rows)
        summaries.extend(summarize(policy, args.split, rows, group) for group in ("all", "bridge", "comparison"))
    summary_path = run_dir / f"answer_{args.split}_summary.csv"
    detail_path = run_dir / f"answer_{args.split}_questions.csv"
    write_csv(summary_path, summaries)
    write_csv(detail_path, details)
    for row in summaries:
        if row["question_type"] == "all":
            em = "pending" if row["answer_em"] == "" else f"{row['answer_em']:.3f}"
            f1 = "pending" if row["answer_f1"] == "" else f"{row['answer_f1']:.3f}"
            print(f"{row['policy']}: {row['completed_questions']}/{row['expected_questions']} completed; "
                  f"EM={em} F1={f1} "
                  f"input_tokens={row['total_input_tokens']} output_tokens={row['total_output_tokens']}")
    print(f"Summary: {summary_path}; questions: {detail_path}")


if __name__ == "__main__":
    main()
