"""确定性证据扩展与基于 BM25 分数阈值的停止机制。
这些函数仅使用问题、候选上下文、已读取的文档和检索分数。标准支持事实和答案从不作为输入。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Callable, Sequence

# 定义分词规则
TOKEN_PATTERN = re.compile(r"\b\w+\b", flags=re.UNICODE)
STOPWORDS = frozenset(
    """
    a about after all also an and are as at be been before being between both
    but by can did do does each for from had has have he her his how in into is
    it its known more most of on or other our out over she so than that the
    their them there these they this those through to was were what when where
    which while who whom whose why will with would you your born first one two
    """.split()
)

Candidate = tuple[str, tuple[str, ...]]
ScoreFunction = Callable[[str, list[str]], list[float]]


@dataclass(frozen=True)
class ExpansionStep:
    read_indices: tuple[int, ...]
    read_titles: tuple[str, ...]
    source_sentence: str
    keywords: tuple[str, ...]
    query: str
    selected_index: int
    selected_score: float


@dataclass(frozen=True)
class ThresholdSelection:
    selected_indices: tuple[int, ...]
    stop_reason: str
    rejected_score_ratio: float | None


def tokenize(text: str) -> list[str]:
    """Match the existing BM25 baseline's case-folded word tokenization."""
    return TOKEN_PATTERN.findall(text.casefold())


def candidate_sections(record: dict) -> tuple[Candidate, ...]:
    """Read only HotpotQA context, supporting both common JSON layouts."""
    context = record["context"]
    if isinstance(context, dict):
        titles, groups = context["title"], context["sentences"]
        if len(titles) != len(groups):
            raise ValueError("Context title and sentence counts differ")
        pairs = zip(titles, groups)
    else:
        pairs = context
    sections = tuple((title, tuple(sentences)) for title, sentences in pairs)
    if not sections:
        raise ValueError("Question has no candidate paragraphs")
    return sections


def paragraph_text(section: Candidate) -> str:
    title, sentences = section
    return f"{title} {' '.join(sentences)}"


def _best_sentence(
    question: str,
    sentences: Sequence[str],
    sections: Sequence[Candidate],
    read_indices: Sequence[int],
) -> str:
    if not sentences:
        return ""
    question_terms = set(tokenize(question)) - STOPWORDS
    return max(
        enumerate(sentences),
        key=lambda item: (
            bool(_mentioned_titles(item[1], sections, read_indices)),
            len(question_terms & set(tokenize(item[1]))),
            -item[0],
        ),
    )[1]


def _contains_phrase(sentence_terms: list[str], title_terms: list[str]) -> bool:
    width = len(title_terms)
    return any(
        sentence_terms[start : start + width] == title_terms
        for start in range(len(sentence_terms) - width + 1)
    )


def _mentioned_titles(
    sentence: str,
    sections: Sequence[Candidate],
    read_indices: Sequence[int],
) -> list[tuple[int, int, int, str]]:
    """Find unread candidate titles explicitly named in a read sentence."""
    sentence_terms = tokenize(sentence)
    read_set = set(read_indices)
    mentions = []
    for index, (title, _) in enumerate(sections):
        if index in read_set:
            continue
        full_terms = tokenize(title)
        base_terms = tokenize(title.split(" (", 1)[0])
        alternatives = [full_terms]
        # A short alias such as "The Island" is too generic to identify a film.
        if base_terms != full_terms and sum(
            term not in STOPWORDS for term in base_terms
        ) >= 2:
            alternatives.append(base_terms)
        matched = next(
            (
                terms
                for terms in alternatives
                if 1 <= len(terms) <= 8
                and _contains_phrase(sentence_terms, terms)
            ),
            None,
        )
        if matched:
            # Append only words seen in the read sentence. A candidate title's
            # parenthetical disambiguator may not occur in that sentence.
            phrase = title if matched == full_terms else title.split(" (", 1)[0]
            mentions.append((-len(matched), -len(title), index, phrase))
    return mentions


def _keywords(
    question: str,
    read_titles: tuple[str, ...],
    source_sentence: str,
    sections: Sequence[Candidate],
    read_indices: Sequence[int],
) -> tuple[str, ...]:
    """Prefer an unread candidate title actually mentioned in read evidence."""
    if not source_sentence:
        return ()
    excluded = set(tokenize(question))
    for title in read_titles:
        excluded.update(tokenize(title))

    title_mentions = [
        mention
        for mention in _mentioned_titles(source_sentence, sections, read_indices)
        if any(
            term not in excluded and term not in STOPWORDS
            for term in tokenize(mention[3])
        )
    ]

    keywords = []
    used_terms = set(excluded)
    if title_mentions:
        title = min(title_mentions)[3]
        keywords.append(title)
        used_terms.update(tokenize(title))

    candidates = []
    for position, match in enumerate(TOKEN_PATTERN.finditer(source_sentence)):
        word = match.group()
        term = word.casefold()
        if (
            len(term) < 3
            or len(term) > 30
            or not word.isalpha()
            or term in STOPWORDS
            or term in used_terms
        ):
            continue
        candidates.append((-int(word[0].isupper()), -len(term), position, word))
    for _, _, _, word in sorted(candidates):
        term = word.casefold()
        if term not in used_terms:
            keywords.append(word)
            used_terms.add(term)
        if len(keywords) == 2:
            break
    return tuple(keywords)


def expand_and_rank(
    question: str,
    sections: Sequence[Candidate],
    read_indices: Sequence[int],
    score_fn: ScoreFunction,
) -> ExpansionStep | None:
    """Build a query from read evidence and rank only unread paragraphs."""
    if not read_indices:
        raise ValueError("Read the initial BM25 document before expansion")
    if len(set(read_indices)) != len(read_indices) or any(
        index < 0 or index >= len(sections) for index in read_indices
    ):
        raise ValueError("Invalid or repeated read indices")
    read_set = set(read_indices)
    unread = [index for index in range(len(sections)) if index not in read_set]
    if not unread:
        return None

    read_titles = tuple(dict.fromkeys(sections[index][0] for index in read_indices))
    source_sentence = _best_sentence(
        question, sections[read_indices[-1]][1], sections, read_indices
    )
    keywords = _keywords(
        question, read_titles, source_sentence, sections, read_indices
    )
    query = " ".join((question, *read_titles, *keywords)).strip()
    scores = score_fn(query, [paragraph_text(sections[index]) for index in unread])
    if len(scores) != len(unread) or any(not math.isfinite(score) for score in scores):
        raise ValueError("BM25 scorer returned invalid scores")
    best_local = max(
        range(len(unread)), key=lambda position: (scores[position], -unread[position])
    )
    return ExpansionStep(
        read_indices=tuple(read_indices),
        read_titles=read_titles,
        source_sentence=source_sentence,
        keywords=keywords,
        query=query,
        selected_index=unread[best_local],
        selected_score=float(scores[best_local]),
    )


def select_by_score_threshold(
    ranked_indices: Sequence[int],
    scores_by_index: Sequence[float],
    threshold: float,
    max_docs: int = 5,
) -> ThresholdSelection:
    """Use frozen original-query BM25 scores to decide when to stop."""
    if not 0 <= threshold <= 1 or max_docs < 1:
        raise ValueError("Threshold must be in [0, 1] and max_docs positive")
    if (
        not ranked_indices
        or len(ranked_indices) != len(scores_by_index)
        or sorted(ranked_indices) != list(range(len(scores_by_index)))
        or any(not math.isfinite(score) or score < 0 for score in scores_by_index)
    ):
        raise ValueError("Invalid original BM25 ranking")

    cap = min(max_docs, len(ranked_indices))
    first_score = scores_by_index[ranked_indices[0]]
    selected = [ranked_indices[0]]
    for index in ranked_indices[1:cap]:
        ratio = scores_by_index[index] / first_score if first_score > 0 else 0.0
        if ratio < threshold:
            return ThresholdSelection(
                tuple(selected), "score_below_threshold", float(ratio)
            )
        selected.append(index)
    reason = "candidate_pool_exhausted" if cap == len(ranked_indices) else "budget_reached"
    return ThresholdSelection(tuple(selected), reason, None)
