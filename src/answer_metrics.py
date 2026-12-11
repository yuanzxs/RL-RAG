"""HotpotQA answer-only exact match and token F1 scoring."""

from __future__ import annotations

import re
import string
from collections import Counter


def normalize_answer(answer: str) -> str:
    """Lowercase, remove ASCII punctuation/articles, and collapse spaces."""
    lowered = answer.lower()
    unpunctuated = lowered.translate(str.maketrans("", "", string.punctuation))
    without_articles = re.sub(r"\b(?:a|an|the)\b", " ", unpunctuated)
    return " ".join(without_articles.split())


def answer_em_f1(prediction: str, gold: str) -> tuple[float, float]:
    """Return official-style answer EM and word-overlap F1 for one question."""
    predicted = normalize_answer(prediction)
    reference = normalize_answer(gold)
    em = float(predicted == reference)
    special = {"yes", "no", "noanswer"}
    if predicted != reference and (predicted in special or reference in special):
        return em, 0.0
    predicted_words = predicted.split()
    reference_words = reference.split()
    common = sum((Counter(predicted_words) & Counter(reference_words)).values())
    if common == 0:
        return em, 0.0
    precision = common / len(predicted_words)
    recall = common / len(reference_words)
    return em, 2 * precision * recall / (precision + recall)
