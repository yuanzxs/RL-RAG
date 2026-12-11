"""Offline Day 18 answer analysis and evidence-failure audit.

Read existing answer caches only. This script never calls an LLM endpoint.
It keeps the 10-question validation trials separate from the 150-question
test experiment and never reports a partial test score as a final result.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from configs.file_path import ANSWER_RUNS_DIR, DATA_DIR, PROJECT_ROOT, RESULTS_DIR, SPLIT_FILES
from scripts.retrieval.bm25_baseline import get_gold_titles
from src.answer_metrics import answer_em_f1
from src.evidence_expand import candidate_sections
from src.evidence_expand import paragraph_text


OUTPUT_DIR = RESULTS_DIR / "answering" / "analysis"
CASE_FIELDS = (
    "run_id", "provider", "model", "split", "policy", "dataset_index",
    "question_id", "question_type", "question", "status", "answer", "gold_answer",
    "em", "f1", "input_tokens", "cached_input_tokens", "output_tokens",
    "selected_indices", "selected_titles", "gold_titles", "missing_gold_titles",
    "evidence_complete", "gold_answer_literal_in_selected_text", "failure_type", "manual_note",
)
SUMMARY_FIELDS = (
    "run_id", "provider", "model", "split", "policy", "question_type",
    "expected_questions", "completed_questions", "complete", "answer_em", "answer_f1",
    "partial_em_completed_only", "partial_f1_completed_only", "usage_reported_questions",
    "total_input_tokens", "total_cached_input_tokens", "total_output_tokens",
    "retrieval_failures", "answer_failures_with_complete_evidence",
)
REVIEW_FIELDS = (
    "policy", "dataset_index", "question_id", "question_type", "question",
    "gold_answer", "selected_indices", "selected_titles", "gold_titles",
    "missing_gold_titles", "missing_gold_support_sentences", "gold_answer_literal_in_selected_text", "failure_type",
    "answer_status", "manual_note",
)


def read_json(path: Path):
    """Load a local frozen plan, question split, manifest or response cache."""
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def read_csv(path: Path) -> list[dict]:
    """Read a UTF-8 CSV; a missing answer file means no API calls yet."""
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    """Write an Excel-friendly table while retaining existing human notes."""
    if "manual_note" in fields and path.is_file():
        old = {
            (row.get("run_id", ""), row.get("policy", ""), row.get("question_id", "")): row.get("manual_note", "")
            for row in read_csv(path)
            if row.get("manual_note")
        }
        for row in rows:
            key = (row.get("run_id", ""), row.get("policy", ""), row.get("question_id", ""))
            row["manual_note"] = old.get(key, row["manual_note"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def json_cell(value) -> str:
    """Keep lists in one CSV cell without losing Unicode document titles."""
    return json.dumps(value, ensure_ascii=False)


def token_value(value) -> int | None:
    """Distinguish missing API usage from a genuine zero-token reading."""
    return None if value in (None, "", "None") else int(value)


def evidence_details(record: dict, indices: list[int]) -> dict:
    """Compare saved document indices with gold titles after inference only."""
    sections = candidate_sections(record)
    if len(indices) != len(set(indices)) or any(i < 0 or i >= len(sections) for i in indices):
        raise ValueError(f"Invalid selected indices for {record['id']}")
    titles = [sections[i][0] for i in indices]
    selected_text = " ".join(paragraph_text(sections[i]) for i in indices).casefold()
    gold = get_gold_titles(record)
    missing = sorted(gold - set(titles))
    return {
        "selected_indices": json_cell(indices),
        "selected_titles": json_cell(titles),
        "gold_titles": json_cell(sorted(gold)),
        "missing_gold_titles": json_cell(missing),
        "evidence_complete": not missing,
        "gold_answer_literal_in_selected_text": record["answer"].casefold() in selected_text,
    }


def failure_type(status: str, em: float | None, evidence_complete: bool | None) -> str:
    """Separate retrieval misses from answer errors with complete evidence."""
    if status != "completed":
        return "pending_or_incomplete"
    if em == 1:
        return "correct_answer"
    if evidence_complete is False:
        return "retrieval_failure_missing_gold"
    if evidence_complete is True:
        return "answer_failure_with_complete_evidence"
    return "evidence_unavailable"


def find_runs(split: str, run_ids: list[str] | None) -> list[Path]:
    """Find only answer runs for the requested split, in a fixed order."""
    if run_ids:
        if len(run_ids) != len(set(run_ids)):
            raise ValueError("Duplicate --run-ids")
        paths = []
        for run_id in run_ids:
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", run_id):
                raise ValueError(f"Invalid run ID: {run_id}")
            path = ANSWER_RUNS_DIR / run_id
            if not (path / "run_manifest.json").is_file():
                raise ValueError(f"Run manifest not found: {path}")
            paths.append(path)
    else:
        paths = sorted(path for path in ANSWER_RUNS_DIR.iterdir() if (path / "run_manifest.json").is_file())
    return [path for path in paths if read_json(path / "run_manifest.json")["split"] == split]


def analyze_policy(run_dir: Path, manifest: dict, policy: str, records: list[dict], indices: list[int]) -> list[dict]:
    """Align one policy's cached responses to frozen IDs and score them."""
    split = manifest["split"]
    answers = read_csv(run_dir / f"{split}_{policy}_answers.csv")
    allowed = set(indices)
    by_index: dict[int, dict] = {}
    for answer in answers:
        index = int(answer["dataset_index"]) - 1
        if index not in allowed or index in by_index or answer["question_id"] != records[index]["id"] or answer["policy"] != policy:
            raise ValueError(f"Unaligned answer in {run_dir.name}/{policy}: {index + 1}")
        by_index[index] = answer
    cases = []
    for index in indices:
        record = records[index]
        answer = by_index.get(index)
        status = "pending" if answer is None else answer["status"]
        completed = status == "completed"
        prediction = answer["answer"] if completed else ""
        em, f1 = answer_em_f1(prediction, record["answer"]) if completed else (None, None)
        details = {
            "selected_indices": "", "selected_titles": "", "gold_titles": json_cell(sorted(get_gold_titles(record))),
            "missing_gold_titles": "", "evidence_complete": None,
            "gold_answer_literal_in_selected_text": "",
        }
        if answer is not None:
            cache = run_dir / "cache" / split / policy / f"{answer['request_fingerprint']}.json"
            saved = read_json(cache)
            if saved["question_id"] != record["id"] or saved["request_fingerprint"] != answer["request_fingerprint"]:
                raise ValueError(f"Response cache differs from answer row: {cache}")
            details = evidence_details(record, saved["selected_indices"])
        cases.append({
            "run_id": run_dir.name, "provider": manifest["provider"], "model": manifest["model"],
            "split": split, "policy": policy, "dataset_index": index + 1,
            "question_id": record["id"], "question_type": record.get("type", ""),
            "question": record["question"], "status": status, "answer": prediction,
            "gold_answer": record["answer"] if completed else "", "em": em if completed else "",
            "f1": f1 if completed else "", "input_tokens": "" if answer is None else answer["input_tokens"],
            "cached_input_tokens": "" if answer is None else answer["cached_input_tokens"],
            "output_tokens": "" if answer is None else answer["output_tokens"],
            **details, "failure_type": failure_type(status, em, details["evidence_complete"]),
            "manual_note": "",
        })
    return cases


def summarize(cases: list[dict]) -> list[dict]:
    """Summarize completed coverage, EM/F1, reported tokens and error types."""
    groups: dict[tuple[str, str, str], list[dict]] = {}
    for row in cases:
        for question_type in ("all", row["question_type"]):
            groups.setdefault((row["run_id"], row["policy"], question_type), []).append(row)
    output = []
    for (_, _, question_type), rows in sorted(groups.items()):
        done = [row for row in rows if row["status"] == "completed"]
        complete = len(done) == len(rows)
        em = sum(row["em"] for row in done) / len(done) if done else None
        f1 = sum(row["f1"] for row in done) / len(done) if done else None
        first = rows[0]
        output.append({
            "run_id": first["run_id"], "provider": first["provider"], "model": first["model"],
            "split": first["split"], "policy": first["policy"], "question_type": question_type,
            "expected_questions": len(rows), "completed_questions": len(done), "complete": complete,
            "answer_em": em if complete else "", "answer_f1": f1 if complete else "",
            "partial_em_completed_only": em if done and not complete else "",
            "partial_f1_completed_only": f1 if done and not complete else "",
            "usage_reported_questions": sum(token_value(row["input_tokens"]) is not None for row in rows),
            "total_input_tokens": sum(token_value(row["input_tokens"]) or 0 for row in rows),
            "total_cached_input_tokens": sum(token_value(row["cached_input_tokens"]) or 0 for row in rows),
            "total_output_tokens": sum(token_value(row["output_tokens"]) or 0 for row in rows),
            "retrieval_failures": sum(row["failure_type"] == "retrieval_failure_missing_gold" for row in done),
            "answer_failures_with_complete_evidence": sum(
                row["failure_type"] == "answer_failure_with_complete_evidence" for row in done
            ),
        })
    return output


def plot_summary(split: str, summary: list[dict]) -> list[Path]:
    """Plot answer quality and actual API token usage for completed runs."""
    overall = [row for row in summary if row["question_type"] == "all" and row["completed_questions"]]
    if not overall:
        return []
    labels = [f"{row['run_id']}\n{row['model']}\n{row['completed_questions']}/{row['expected_questions']}" for row in overall]
    x = list(range(len(overall)))
    width = max(8, 2.8 * len(overall))
    quality_path = OUTPUT_DIR / f"{split}_answer_quality.png"
    fig, ax = plt.subplots(figsize=(width, 5))
    ax.bar([i - 0.18 for i in x], [row["answer_em"] if row["complete"] else row["partial_em_completed_only"] for row in overall], width=0.36, label="EM")
    ax.bar([i + 0.18 for i in x], [row["answer_f1"] if row["complete"] else row["partial_f1_completed_only"] for row in overall], width=0.36, label="F1")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score on completed questions")
    ax.set_title(f"{split} answer quality (partial groups are not final results)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(quality_path, dpi=170)
    plt.close(fig)
    usage_path = OUTPUT_DIR / f"{split}_token_usage.png"
    fig, axes = plt.subplots(1, 2, figsize=(max(12, width), 5))
    inputs = [row["total_input_tokens"] for row in overall]
    outputs = [row["total_output_tokens"] for row in overall]
    for ax, values, title in zip(axes, (inputs, outputs), ("Input tokens", "Output tokens")):
        ax.bar(x, values)
        ax.set_xticks(x, labels)
        ax.set_ylabel("Reported tokens")
        ax.set_title(title)
        ax.set_ylim(bottom=0)
    fig.suptitle(f"{split} actual API token usage")
    fig.tight_layout()
    fig.savefig(usage_path, dpi=170)
    plt.close(fig)
    failure_path = OUTPUT_DIR / f"{split}_failure_types.png"
    fig, ax = plt.subplots(figsize=(width, 5))
    missing = [row["retrieval_failures"] for row in overall]
    answer = [row["answer_failures_with_complete_evidence"] for row in overall]
    ax.bar(x, missing, label="Missing gold support title")
    ax.bar(x, answer, bottom=missing, label="Answer wrong; titles complete")
    ax.set_xticks(x, labels)
    ax.set_ylabel("EM failure rows")
    ax.set_title(f"{split} observed failure types")
    ax.set_ylim(0, max(a + b for a, b in zip(missing, answer)) + 1)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout()
    fig.savefig(failure_path, dpi=170)
    plt.close(fig)
    return [quality_path, usage_path, failure_path]


def missing_support_sentences(record: dict, missing: list[str]) -> list[str]:
    """Show the annotated sentences behind missing titles for human review."""
    sections = dict(candidate_sections(record))
    facts = record["supporting_facts"]
    pairs = zip(facts["title"], facts["sent_id"]) if isinstance(facts, dict) else facts
    result = []
    for title, sentence_index in pairs:
        if title in missing and title in sections and 0 <= sentence_index < len(sections[title]):
            result.append(f"{title}: {sections[title][sentence_index]}")
    return result


def retrieval_review_sample(count: int) -> list[dict]:
    """Choose distinct frozen-test retrieval misses without using API answers."""
    records = read_json(DATA_DIR / SPLIT_FILES["test"])
    plan = read_json(PROJECT_ROOT / "configs" / "frozen_answer_config.json")
    frozen = set(plan["test_indices_zero_based"])
    source = read_csv(RESULTS_DIR / "retrieval_test" / "test_retrieval_cases.csv")
    by_policy: dict[str, list[dict]] = {}
    for row in source:
        index = int(row["dataset_index"]) - 1
        if index in frozen and row["complete_hit"] == "0":
            by_policy.setdefault(row["policy"], []).append(row)
    # First sample the main RL policy, then both fixed Top-5 baselines.
    priorities = ("primary", "bm25_top5", "dense_top5", "secondary")
    quotas = (count // 2, count // 4, count - count // 2 - count // 4, count)
    chosen: list[dict] = []
    used: set[int] = set()
    for policy, quota in zip(priorities, quotas):
        added = 0
        for row in sorted(by_policy.get(policy, []), key=lambda item: int(item["dataset_index"])):
            index = int(row["dataset_index"]) - 1
            if index in used:
                continue
            chosen.append(row)
            used.add(index)
            added += 1
            if len(chosen) >= count or added >= quota:
                break
        if len(chosen) >= count:
            break
    if len(chosen) < count:
        raise ValueError(f"Only {len(chosen)} distinct frozen retrieval misses, requested {count}")
    output = []
    for row in chosen:
        index = int(row["dataset_index"]) - 1
        record = records[index]
        if record["id"] != row["question_id"]:
            raise ValueError("Day 15 test retrieval row has changed")
        details = evidence_details(record, json.loads(row["selected_indices"]))
        missing = json.loads(details["missing_gold_titles"])
        if not missing:
            raise ValueError("A selected retrieval review case has complete evidence")
        output.append({
            "policy": row["policy"], "dataset_index": index + 1,
            "question_id": record["id"], "question_type": record.get("type", ""),
            "question": record["question"], "gold_answer": record["answer"],
            "selected_indices": details["selected_indices"],
            "selected_titles": details["selected_titles"],
            "gold_titles": details["gold_titles"],
            "missing_gold_titles": details["missing_gold_titles"],
            "missing_gold_support_sentences": json_cell(missing_support_sentences(record, missing)),
            "gold_answer_literal_in_selected_text": details["gold_answer_literal_in_selected_text"],
            "failure_type": "retrieval_failure_missing_gold",
            "answer_status": "not_called", "manual_note": "",
        })
    return output


def main() -> None:
    """Export offline Day 18 tables, two charts and a 20-case audit sample."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), default="val", help="Answer split to analyze (default: val)")
    parser.add_argument("--run-ids", nargs="+", help="Answer run folders; default: all existing runs for --split")
    parser.add_argument("--review-count", type=int, default=20, help="Distinct frozen test retrieval misses to inspect")
    args = parser.parse_args()
    if args.review_count < 1:
        parser.error("--review-count must be positive")
    run_dirs = find_runs(args.split, args.run_ids)
    if not run_dirs:
        raise ValueError(f"No answer runs found for {args.split}; first run batch_answers.py")
    records = read_json(DATA_DIR / SPLIT_FILES[args.split])
    frozen = read_json(PROJECT_ROOT / "configs" / "frozen_answer_config.json")
    indices = frozen["validation_trial_indices_zero_based"] if args.split == "val" else frozen["test_indices_zero_based"]
    cases = []
    for run_dir in run_dirs:
        manifest = read_json(run_dir / "run_manifest.json")
        answer_files = sorted(run_dir.glob(f"{args.split}_*_answers.csv"))
        for path in answer_files:
            policy = path.name[len(args.split) + 1:-len("_answers.csv")]
            cases.extend(analyze_policy(run_dir, manifest, policy, records, indices))
    if not cases:
        raise ValueError("No answer CSVs found in the selected runs")
    summary = summarize(cases)
    failures = [row for row in cases if row["status"] == "completed" and row["em"] == 0]
    review = retrieval_review_sample(args.review_count)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, fields, rows in (
        (f"{args.split}_answer_summary.csv", SUMMARY_FIELDS, summary),
        (f"{args.split}_answer_cases.csv", CASE_FIELDS, cases),
        (f"{args.split}_answer_failures.csv", CASE_FIELDS, failures),
        (f"test_retrieval_review_{args.review_count}.csv", REVIEW_FIELDS, review),
    ):
        write_csv(OUTPUT_DIR / name, fields, rows)
    charts = plot_summary(args.split, summary)
    counts = Counter(row["failure_type"] for row in failures)
    print(f"Analyzed {len(run_dirs)} runs, {len(cases)} frozen answer rows, {len(failures)} EM failures")
    print(f"Answer failure classes: {dict(counts)}")
    print(f"Separate retrieval-only review: {len(review)} distinct frozen test questions (API not called)")
    print(f"Tables: {OUTPUT_DIR}; charts: {', '.join(str(path) for path in charts) or 'none yet'}")


if __name__ == "__main__":
    main()
