"""Evaluate deterministic evidence expansion and BM25 score-based stopping.

Run from any directory:
    python scripts/retrieval/evidence_policy_baselines.py --split val

The validation split selects a stopping threshold with a Top-3 document budget.
Train/test runs reuse that saved threshold unless --threshold is supplied.
Policy traces contain no answers or supporting-fact labels. The audit CSV does.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from configs.file_path import DATA_DIR, MANUAL_DIR, SPLIT_FILES, result_path
from scripts.retrieval.bm25_baseline import bm25_scores, get_gold_titles
from src.evidence_expand import (
    candidate_sections,
    expand_and_rank,
    paragraph_text,
    select_by_score_threshold,
    tokenize,
)


def build_episodes(records: list[dict], max_docs: int) -> list[dict]:
    """Run both retrieval policies without reading gold labels or answers."""
    episodes = []
    for record in records:
        question_id = record.get("id", record.get("_id"))
        if question_id is None:
            raise ValueError("A question is missing its ID")
        sections = candidate_sections(record)
        question = record["question"]
        scores = bm25_scores(question, [paragraph_text(s) for s in sections])
        order = sorted(range(len(sections)), key=lambda i: (-scores[i], i))
        selected = [order[0]]
        steps = []
        while len(selected) < min(max_docs, len(sections)):
            step = expand_and_rank(question, sections, selected, bm25_scores)
            if step is None:
                break
            if step.selected_index in selected:
                raise AssertionError("Evidence expansion selected an already read document")
            steps.append(step)
            selected.append(step.selected_index)
        episodes.append(
            {
                "id": question_id,
                "question": question,
                "sections": sections,
                "original_scores": scores,
                "original_order": order,
                "expanded_indices": selected,
                "expansion_steps": steps,
            }
        )
    return episodes


def evaluate_selections(
    records: list[dict],
    episodes: list[dict],
    selections: list[list[int]],
    policy: str,
    k: int | str = "",
    threshold: float | str = "",
) -> dict:
    if len(records) != len(episodes) or len(records) != len(selections):
        raise ValueError("Records and selections are not aligned")
    recall_sum = complete_sum = doc_sum = token_sum = 0.0
    for record, episode, selected in zip(records, episodes, selections):
        if record.get("id", record.get("_id")) != episode["id"]:
            raise ValueError("Question ID mismatch")
        sections = episode["sections"]
        if not selected or len(set(selected)) != len(selected) or any(
            index < 0 or index >= len(sections) for index in selected
        ):
            raise ValueError(f"Invalid selected indices for {episode['id']}")
        gold = get_gold_titles(record)
        if not gold:
            raise ValueError(f"Missing supporting facts for {episode['id']}")
        selected_titles = {sections[index][0] for index in selected}
        recall_sum += len(selected_titles & gold) / len(gold)
        complete_sum += gold.issubset(selected_titles)
        doc_sum += len(selected)
        token_sum += sum(
            len(tokenize(paragraph_text(sections[index]))) for index in selected
        )
    n = len(records)
    return {
        "policy": policy,
        "k": k,
        "threshold": threshold,
        "questions": n,
        "mean_support_recall": recall_sum / n,
        "complete_hit_rate": complete_sum / n,
        "mean_selected_docs": doc_sum / n,
        "mean_retrieved_word_tokens": token_sum / n,
    }


def threshold_selections(episodes: list[dict], threshold: float, max_docs: int):
    decisions = [
        select_by_score_threshold(
            episode["original_order"], episode["original_scores"], threshold, max_docs
        )
        for episode in episodes
    ]
    return decisions, [list(decision.selected_indices) for decision in decisions]


def calibrate_threshold(
    records: list[dict],
    episodes: list[dict],
    max_docs: int,
    target_docs: int,
) -> tuple[float, list[dict], float]:
    """Match the validation document budget; labels only report sweep metrics."""
    target_mean = sum(
        min(target_docs, len(episode["sections"])) for episode in episodes
    ) / len(episodes)
    sweep = []
    for hundredth in range(101):
        threshold = hundredth / 100
        _, selections = threshold_selections(episodes, threshold, max_docs)
        sweep.append(
            evaluate_selections(
                records, episodes, selections, "rule_stop", threshold=threshold
            )
        )
    chosen = min(
        sweep,
        key=lambda row: (
            abs(row["mean_selected_docs"] - target_mean),
            row["threshold"],
        ),
    )
    return chosen["threshold"], sweep, target_mean


def audit_rows(
    records: list[dict],
    episodes: list[dict],
    rule_decisions: list,
    sample_size: int,
    seed: int,
) -> list[dict]:
    if len(rule_decisions) != len(episodes):
        raise ValueError("Rule decisions are not aligned with episodes")
    indices = sorted(
        random.Random(seed).sample(
            range(len(records)), min(sample_size, len(records))
        )
    )
    rows = []
    for dataset_index in indices:
        record, episode = records[dataset_index], episodes[dataset_index]
        sections = episode["sections"]
        original = episode["original_order"]
        expanded = episode["expanded_indices"]
        first_step = episode["expansion_steps"][0] if episode["expansion_steps"] else None
        original_next = original[1] if len(original) > 1 else None
        expanded_next = expanded[1] if len(expanded) > 1 else None
        gold = get_gold_titles(record)
        rule_decision = rule_decisions[dataset_index]
        rule_titles = {
            sections[index][0] for index in rule_decision.selected_indices
        }
        original_hit = original_next is not None and sections[original_next][0] in gold
        expanded_hit = expanded_next is not None and sections[expanded_next][0] in gold
        if expanded_hit and not original_hit:
            flag = "helped"
        elif original_hit and not expanded_hit:
            flag = "hurt"
        elif expanded_hit:
            flag = "both_hit"
        else:
            flag = "both_miss"
        rows.append(
            {
                "dataset_index": dataset_index + 1,
                "id": episode["id"],
                "type": record.get("type", ""),
                "question": episode["question"],
                "first_title": sections[original[0]][0],
                "source_sentence": first_step.source_sentence if first_step else "",
                "keywords": " | ".join(first_step.keywords) if first_step else "",
                "expanded_query": first_step.query if first_step else "",
                "original_next_title": (
                    sections[original_next][0] if original_next is not None else ""
                ),
                "expanded_next_title": (
                    sections[expanded_next][0] if expanded_next is not None else ""
                ),
                "original_top3": " | ".join(
                    sections[index][0] for index in original[:3]
                ),
                "expanded_top3": " | ".join(
                    sections[index][0] for index in expanded[:3]
                ),
                "gold_titles": " | ".join(sorted(gold)),
                "first_step_flag": flag,
                "bm25_top3_complete": int(
                    gold.issubset({sections[index][0] for index in original[:3]})
                ),
                "expanded_top3_complete": int(
                    gold.issubset({sections[index][0] for index in expanded[:3]})
                ),
                "rule_stop_docs": len(rule_decision.selected_indices),
                "rule_stop_reason": rule_decision.stop_reason,
                "rule_stop_complete": int(gold.issubset(rule_titles)),
                "manual_note": "",
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def keep_existing_review_notes(path: Path, rows: list[dict]) -> None:
    """Keep human notes when the same query is regenerated."""
    if not path.is_file():
        return
    with path.open(encoding="utf-8-sig", newline="") as file:
        old_rows = list(csv.DictReader(file))
    notes = {
        (row["id"], row["expanded_query"]): row.get("manual_note", "")
        for row in old_rows
        if row.get("manual_note")
    }
    for row in rows:
        row["manual_note"] = notes.get(
            (row["id"], row["expanded_query"]), row["manual_note"]
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLIT_FILES, default="val")
    parser.add_argument("--max-docs", type=int, default=5)
    parser.add_argument("--target-docs", type=int, default=3)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--audit-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 1 <= args.max_docs <= 5:
        parser.error("--max-docs must be between 1 and 5")
    if not 1 <= args.target_docs <= args.max_docs:
        parser.error("--target-docs must be between 1 and --max-docs")
    if args.threshold is not None and not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    audit_size = 20 if args.audit_size is None and args.split == "val" else (
        0 if args.audit_size is None else args.audit_size
    )
    if audit_size < 0:
        parser.error("--audit-size must be nonnegative")

    input_path = DATA_DIR / SPLIT_FILES[args.split]
    with input_path.open(encoding="utf-8") as file:
        records = json.load(file)
    if not records:
        parser.error(f"Empty split: {input_path}")
    episodes = build_episodes(records, args.max_docs)

    calibration_path = result_path("rule_stop_threshold_val.json")
    if args.threshold is not None:
        threshold = args.threshold
    elif args.split == "val":
        threshold, sweep, target_mean = calibrate_threshold(
            records, episodes, args.max_docs, args.target_docs
        )
        write_csv(result_path("rule_stop_sweep_val.csv"), sweep)
        calibration_path.parent.mkdir(parents=True, exist_ok=True)
        with calibration_path.open("w", encoding="utf-8") as file:
            json.dump(
                {
                    "threshold": threshold,
                    "target_mean_docs": target_mean,
                    "selected_mean_docs": next(
                        row["mean_selected_docs"]
                        for row in sweep
                        if row["threshold"] == threshold
                    ),
                    "calibration_split": "val",
                    "max_docs": args.max_docs,
                    "target_docs": args.target_docs,
                    "grid_step": 0.01,
                },
                file,
                indent=2,
            )
    else:
        if not calibration_path.is_file():
            parser.error("Run --split val first, or supply --threshold")
        with calibration_path.open(encoding="utf-8") as file:
            calibration = json.load(file)
        if (
            calibration["max_docs"] != args.max_docs
            or calibration["target_docs"] != args.target_docs
        ):
            parser.error("Saved threshold uses different budget settings")
        threshold = calibration["threshold"]

    decisions, rule_indices = threshold_selections(
        episodes, threshold, args.max_docs
    )
    fixed_k = min(args.target_docs, args.max_docs)
    rows = []
    for k in sorted({fixed_k, args.max_docs}):
        rows.append(
            evaluate_selections(
                records,
                episodes,
                [episode["original_order"][:k] for episode in episodes],
                "fixed_bm25",
                k=k,
            )
        )
        rows.append(
            evaluate_selections(
                records,
                episodes,
                [episode["expanded_indices"][:k] for episode in episodes],
                "evidence_expansion",
                k=k,
            )
        )
    rows.append(
        evaluate_selections(
            records, episodes, rule_indices, "rule_stop", threshold=threshold
        )
    )
    metrics_path = result_path(f"evidence_policy_baselines_{args.split}.csv")
    write_csv(metrics_path, rows)

    trace_path = DATA_DIR / f"evidence_expansion_{args.split}.json"
    with trace_path.open("w", encoding="utf-8") as file:
        json.dump(
            [
                {
                    "id": episode["id"],
                    "n_candidates": len(episode["sections"]),
                    "initial_index": episode["original_order"][0],
                    "selected_indices": episode["expanded_indices"],
                    "steps": [asdict(step) for step in episode["expansion_steps"]],
                }
                for episode in episodes
            ],
            file,
            ensure_ascii=False,
            indent=2,
        )
    rule_path = DATA_DIR / f"rule_stop_{args.split}.json"
    with rule_path.open("w", encoding="utf-8") as file:
        json.dump(
            [
                {
                    "id": episode["id"],
                    "threshold": threshold,
                    **asdict(decision),
                }
                for episode, decision in zip(episodes, decisions)
            ],
            file,
            ensure_ascii=False,
            indent=2,
        )

    if audit_size:
        audit = audit_rows(records, episodes, decisions, audit_size, args.seed)
        # 审核表含人工备注，单独存放，重新生成时保留已填写的内容。
        audit_path = MANUAL_DIR / "reviews" / (
            f"expansion_audit_{args.split}_{len(audit)}_seed{args.seed}.csv"
        )
        keep_existing_review_notes(audit_path, audit)
        write_csv(audit_path, audit)
        print(f"Audit: {audit_path}")

    print(f"Questions: {len(records)}; threshold: {threshold:.2f}")
    print("policy                 k  support_recall  complete_hit  mean_docs  word_tokens")
    for row in rows:
        print(
            f"{row['policy']:<22} {str(row['k']):<2} "
            f"{row['mean_support_recall']:.4f}          "
            f"{row['complete_hit_rate']:.4f}        "
            f"{row['mean_selected_docs']:.3f}      "
            f"{row['mean_retrieved_word_tokens']:.1f}"
        )
    print(f"Metrics: {metrics_path}")
    print(f"Label-free traces: {trace_path}; {rule_path}")


if __name__ == "__main__":
    main()
