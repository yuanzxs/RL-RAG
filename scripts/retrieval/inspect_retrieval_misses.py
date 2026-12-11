"""默认筛选向量检索验证集 Top-3 未完整覆盖支持文档的题目。

Examples:
    python scripts/retrieval/inspect_retrieval_misses.py
    python scripts/retrieval/inspect_retrieval_misses.py --sample 10 --seed 42
    python scripts/retrieval/inspect_retrieval_misses.py --method bm25 --k 5

Gold labels are used only in this offline audit output, never in ranking caches.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from configs.file_path import DATA_DIR, SPLIT_FILES, result_path


def candidate_titles(record: dict) -> list[str]:
    context = record["context"]
    if isinstance(context, dict):
        return context["title"]
    return [title for title, _ in context]


def support_titles(record: dict) -> list[str]:
    facts = record["supporting_facts"]
    titles = facts["title"] if isinstance(facts, dict) else [title for title, _ in facts]
    return list(dict.fromkeys(titles))


def find_misses(records: list[dict], rankings: list[dict], k: int) -> list[dict]:
    if len(records) != len(rankings):
        raise ValueError("Question and ranking counts differ")

    misses = []
    for dataset_index, (record, ranking) in enumerate(zip(records, rankings), start=1):
        question_id = record.get("id", record.get("_id"))
        if question_id != ranking.get("id"):
            raise ValueError(f"Ranking ID mismatch at question {dataset_index}")

        titles = candidate_titles(record)
        order = ranking["ranked_indices"]
        scores = ranking["scores_by_index"]
        if (
            ranking["n_candidates"] != len(titles)
            or len(scores) != len(titles)
            or sorted(order) != list(range(len(titles)))
        ):
            raise ValueError(f"Invalid ranking at question {dataset_index}: {question_id}")

        gold = support_titles(record)
        if not gold:
            raise ValueError(f"No supporting titles at question {dataset_index}")
        selected = order[:k]
        selected_titles = {titles[index] for index in selected}
        missing = [title for title in gold if title not in selected_titles]
        if not missing:
            continue

        title_ranks = {}
        for position, index in enumerate(order, start=1):
            title_ranks.setdefault(titles[index], position)
        hits = len(gold) - len(missing)
        row = {
            "dataset_index": dataset_index,
            "id": question_id,
            "question": record["question"],
            "answer": record.get("answer", ""),
            "type": record.get("type", ""),
            "level": record.get("level", ""),
            "n_candidates": len(titles),
            "gold_titles": " | ".join(gold),
            "gold_ranks": " | ".join(str(title_ranks.get(title, "absent")) for title in gold),
            "missing_gold_titles": " | ".join(missing),
            "support_hits_at_k": hits,
            "support_total": len(gold),
            "miss_type": "zero_hit" if hits == 0 else "partial_hit",
            "manual_note": "",
        }
        for position in range(1, k + 1):
            if position <= len(selected):
                index = selected[position - 1]
                row[f"top{position}_title"] = titles[index]
                row[f"top{position}_score"] = f"{scores[index]:.6f}"
            else:
                row[f"top{position}_title"] = ""
                row[f"top{position}_score"] = ""
        misses.append(row)
    return misses


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("dense", "bm25"), default="dense")
    parser.add_argument("--split", choices=SPLIT_FILES, default="val")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--sample", type=int, help="Export a fixed-size random sample of misses")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.k < 1 or (args.sample is not None and args.sample < 1):
        parser.error("--k and --sample must be positive")

    question_path = DATA_DIR / SPLIT_FILES[args.split]
    ranking_path = DATA_DIR / f"{args.method}_rankings_{args.split}.json"
    with question_path.open(encoding="utf-8") as file:
        records = json.load(file)
    with ranking_path.open(encoding="utf-8") as file:
        rankings = json.load(file)

    misses = find_misses(records, rankings, args.k)
    zero_hits = sum(row["miss_type"] == "zero_hit" for row in misses)
    if args.sample is not None:
        indices = sorted(
            random.Random(args.seed).sample(
                range(len(misses)), min(args.sample, len(misses))
            )
        )
        exported = [misses[index] for index in indices]
        suffix = f"_sample{len(exported)}_seed{args.seed}"
    else:
        exported = misses
        suffix = ""

    output_path = result_path(f"{args.method}_misses_{args.split}_top{args.k}{suffix}.csv")
    fields = [
        "dataset_index", "id", "question", "answer", "type", "level",
        "n_candidates", "gold_titles", "gold_ranks", "missing_gold_titles",
        "support_hits_at_k", "support_total", "miss_type",
    ]
    for position in range(1, args.k + 1):
        fields.extend((f"top{position}_title", f"top{position}_score"))
    fields.append("manual_note")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(exported)

    print(f"Questions: {len(records)}")
    print(f"Top-{args.k} incomplete: {len(misses)} ({len(misses) / len(records):.1%})")
    print(f"  zero hit: {zero_hits}; partial hit: {len(misses) - zero_hits}")
    print(f"Exported: {len(exported)} -> {output_path}")


if __name__ == "__main__":
    main()
