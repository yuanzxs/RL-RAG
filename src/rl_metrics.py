"""Offline retrieval metrics; labels are used only after an episode ends."""

from __future__ import annotations

from statistics import mean

from scripts.retrieval.bm25_baseline import get_gold_titles
from src.evidence_expand import candidate_sections, paragraph_text, tokenize


def score_selection(record: dict, selected_indices: list[int], cost_lambda: float) -> dict:
    """Score one finished retrieval path against gold titles and word-token cost.

    This function is for offline evaluation only. Never pass its output to the
    environment observation or a policy during training.
    """
    sections = candidate_sections(record)
    if (
        not selected_indices
        or len(set(selected_indices)) != len(selected_indices)
        or any(index < 0 or index >= len(sections) for index in selected_indices)
    ):
        raise ValueError("Selected candidate indices are empty, repeated or invalid")
    gold = get_gold_titles(record)
    if not gold:
        raise ValueError("Question has no gold supporting titles")
    selected_titles = {sections[index][0] for index in selected_indices}
    hits = len(gold & selected_titles)
    word_tokens = sum(
        len(tokenize(paragraph_text(sections[index]))) for index in selected_indices
    )
    complete = gold.issubset(selected_titles)
    return {
        "support_recall": hits / len(gold),
        "complete_hit": int(complete),
        "selected_docs": len(selected_indices),
        "word_tokens": word_tokens,
        "expected_return": 0.5 * hits - cost_lambda * word_tokens / 256 + 0.5 * complete,
    }


def aggregate_scores(rows: list[dict]) -> dict:
    """Average one row per question into policy-level retrieval and cost metrics."""
    if not rows:
        raise ValueError("Cannot aggregate an empty evaluation")
    return {
        "questions": len(rows),
        "mean_support_recall": mean(row["support_recall"] for row in rows),
        "complete_hit_rate": mean(row["complete_hit"] for row in rows),
        "mean_selected_docs": mean(row["selected_docs"] for row in rows),
        "mean_word_tokens": mean(row["word_tokens"] for row in rows),
        "mean_return": mean(row["expected_return"] for row in rows),
    }
