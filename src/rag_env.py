"""Gymnasium environment for sequential HotpotQA evidence selection.

Actions: 0 original-query BM25, 1 original-query dense retrieval,
2 BM25 with a deterministic query from read evidence, 3 stop.
Each reset reads the first BM25 paragraph. Its reward is added to the first
step reward so the episode return includes every retrieved paragraph.
Observations and info contain no answer or supporting-fact labels.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from configs.file_path import DATA_DIR, SPLIT_FILES
from scripts.retrieval.bm25_baseline import bm25_scores, get_gold_titles
from scripts.retrieval.dense_baseline import (
    DEFAULT_MODEL,
    input_fingerprint,
    load_cache,
    prepare_inputs,
)
from src.evidence_expand import (
    candidate_sections,
    expand_and_rank,
    paragraph_text,
    tokenize,
)
from src.state_features import StateEncoder


@dataclass
class RetrievalData:
    records: list[dict]
    bm25_rankings: list[dict]
    dense_rankings: list[dict]
    question_embeddings: np.ndarray
    document_embeddings: np.ndarray
    offsets: np.ndarray


def load_split_data(split: str, model_name: str = DEFAULT_MODEL) -> RetrievalData:
    """Load aligned split, label-free rankings, and validated vector cache."""
    if split not in SPLIT_FILES:
        raise ValueError(f"Unknown split: {split}")
    with (DATA_DIR / SPLIT_FILES[split]).open(encoding="utf-8") as file:
        records = json.load(file)
    with (DATA_DIR / f"bm25_rankings_{split}.json").open(encoding="utf-8") as file:
        bm25_rankings = json.load(file)
    with (DATA_DIR / f"dense_rankings_{split}.json").open(encoding="utf-8") as file:
        dense_rankings = json.load(file)

    questions, documents, offsets, ids = prepare_inputs(records)
    fingerprint = input_fingerprint(questions, documents, offsets, ids)
    cache_path = DATA_DIR / f"dense_embeddings_{split}.npz"
    cached = load_cache(cache_path, model_name, fingerprint, offsets, ids)
    if cached is None:
        raise ValueError(
            f"Missing or outdated embeddings: {cache_path}. "
            f"Run scripts/retrieval/dense_baseline.py --split {split} first."
        )
    return RetrievalData(
        records, bm25_rankings, dense_rankings, cached[0], cached[1], offsets
    )


class RagEvidenceEnv(gym.Env):
    """A single question is one episode; action 3 or the evidence cap ends it.

    Observation: question embedding, mean read-document embedding, the next
    BM25/dense/expanded candidate embeddings, nine scalar features, a padded
    read mask of ten candidates, and a four-element previous-action indicator.
    Text and labels stay outside the numeric policy observation.
    """

    metadata = {"render_modes": []}
    ACTION_NAMES = ("bm25", "dense", "expand", "stop")

    def __init__(
        self,
        split: str = "train",
        cost_lambda: float = 0.1,
        max_docs: int = 5,
        max_candidates: int = 10,
        model_name: str = DEFAULT_MODEL,
        data: RetrievalData | None = None,
    ) -> None:
        """Load one split and fix action, observation, cost and document limits."""
        super().__init__()
        if not math.isfinite(cost_lambda) or cost_lambda < 0:
            raise ValueError("cost_lambda must be finite and nonnegative")
        if not 2 <= max_docs <= 5:
            raise ValueError("max_docs must be between 2 and 5")
        if max_candidates < 2:
            raise ValueError("max_candidates must be at least 2")
        self.split = split
        self.cost_lambda = float(cost_lambda)
        self.max_docs = max_docs
        self.max_candidates = max_candidates
        self.data = data if data is not None else load_split_data(split, model_name)
        self._validate_data()

        self.embedding_dim = self.data.question_embeddings.shape[1]
        self.state_encoder = StateEncoder(self.embedding_dim, max_docs, max_candidates)
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.state_encoder.size,), dtype=np.float32
        )
        self._active = False
        self._done = False

    def _validate_data(self) -> None:
        """Reject mismatched IDs, candidate counts, rankings or vector caches."""
        data = self.data
        count = len(data.records)
        if not count or len(data.bm25_rankings) != count or len(data.dense_rankings) != count:
            raise ValueError("Split and ranking lengths differ or are empty")
        offsets = np.asarray(data.offsets)
        queries = np.asarray(data.question_embeddings)
        documents = np.asarray(data.document_embeddings)
        if (
            len(offsets) != count + 1
            or offsets[0] != 0
            or np.any(np.diff(offsets) < 2)
            or queries.ndim != 2
            or documents.ndim != 2
            or queries.shape[0] != count
            or documents.shape[0] != offsets[-1]
            or queries.shape[1] != documents.shape[1]
            or not np.isfinite(queries).all()
            or not np.isfinite(documents).all()
        ):
            raise ValueError("Invalid or unaligned embedding cache")
        for row, record in enumerate(data.records):
            record_id = record.get("id", record.get("_id"))
            n_candidates = len(candidate_sections(record))
            if n_candidates > self.max_candidates or offsets[row + 1] - offsets[row] != n_candidates:
                raise ValueError(f"Candidate count mismatch for {record_id}")
            for name, rankings in (
                ("BM25", data.bm25_rankings), ("dense", data.dense_rankings)
            ):
                ranking = rankings[row]
                scores = ranking["scores_by_index"]
                order = ranking["ranked_indices"]
                if (
                    ranking["id"] != record_id
                    or ranking["n_candidates"] != n_candidates
                    or len(scores) != n_candidates
                    or sorted(order) != list(range(n_candidates))
                    or any(not math.isfinite(score) for score in scores)
                    or order != sorted(range(n_candidates), key=lambda i: (-scores[i], i))
                ):
                    raise ValueError(f"Invalid {name} ranking for {record_id}")

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """Choose one question and read its first BM25 document before acting."""
        super().reset(seed=seed)
        options = options or {}
        if "index" in options:
            index = options["index"]
            if not isinstance(index, int) or not 0 <= index < len(self.data.records):
                raise ValueError("options['index'] is out of range")
        else:
            index = int(self.np_random.integers(len(self.data.records)))

        self._index = index
        self._record = self.data.records[index]
        self._sections = candidate_sections(self._record)
        self._gold_titles = get_gold_titles(self._record)
        if not self._gold_titles:
            raise ValueError(f"No supporting documents for {self._record.get('id')}")
        self._bm25 = self.data.bm25_rankings[index]
        self._dense = self.data.dense_rankings[index]
        self._doc_vectors = self.data.document_embeddings[
            self.data.offsets[index] : self.data.offsets[index + 1]
        ]
        self._word_lengths = [
            len(tokenize(paragraph_text(section))) for section in self._sections
        ]
        first = self._bm25["ranked_indices"][0]
        self._selected = [first]
        self._selected_word_tokens = self._word_lengths[first]
        self._pending_initial_reward = (
            (0.5 if self._sections[first][0] in self._gold_titles else 0.0)
            - self._cost(first)
        )
        self._current_query = self._record["question"]
        self._last_action = None
        self._last_selected_index = first
        self._last_score = float(self._bm25["scores_by_index"][first])
        self._stop_reason = None
        self._done = False
        self._active = True
        observation = self._observation()
        return observation, self._info()

    def _cost(self, index: int) -> float:
        """Charge a retrieved paragraph by its fixed regex-word length."""
        return self.cost_lambda * self._word_lengths[index] / 256.0

    def _next_unread(self, order: list[int]) -> int | None:
        """Return the first ranked candidate that has not yet been read."""
        read = set(self._selected)
        return next((index for index in order if index not in read), None)

    def _candidate_options(self) -> dict[int, tuple[int, float, str]]:
        """Prepare the next unread BM25, dense and expanded-query candidates."""
        if self._done:
            self._expansion_step = None
            return {}
        bm25_index = self._next_unread(self._bm25["ranked_indices"])
        dense_index = self._next_unread(self._dense["ranked_indices"])
        expansion = expand_and_rank(
            self._record["question"], self._sections, self._selected, bm25_scores
        )
        self._expansion_step = expansion
        if bm25_index is None or dense_index is None or expansion is None:
            raise RuntimeError("A nonterminal state has no unread candidate")
        return {
            0: (bm25_index, float(self._bm25["scores_by_index"][bm25_index]), self._record["question"]),
            1: (dense_index, float(self._dense["scores_by_index"][dense_index]), self._record["question"]),
            2: (expansion.selected_index, expansion.selected_score, expansion.query),
        }

    def _observation(self) -> np.ndarray:
        """Encode the current state with fixed, label-free features."""
        self._options = self._candidate_options()
        next_embeddings = {
            action: self._doc_vectors[option[0]]
            for action, option in self._options.items()
        }
        return self.state_encoder.encode(
            question_embedding=self.data.question_embeddings[self._index],
            read_embeddings=self._doc_vectors[self._selected],
            next_embeddings=next_embeddings,
            next_scores={action: option[1] for action, option in self._options.items()},
            first_bm25_score=self._bm25["scores_by_index"][self._bm25["ranked_indices"][0]],
            selected_indices=self._selected,
            selected_word_tokens=self._selected_word_tokens,
            current_query_word_tokens=len(tokenize(self._current_query)),
            expansion_keyword_count=(
                len(self._expansion_step.keywords) if self._expansion_step else 0
            ),
            last_action=self._last_action,
            n_candidates=len(self._sections),
        )

    def _info(self) -> dict:
        """Return trace metadata without answer or supporting-fact labels."""
        return {
            "question_id": self._record.get("id", self._record.get("_id")),
            "dataset_index": self._index + 1,
            "selected_indices": list(self._selected),
            "selected_titles": [self._sections[index][0] for index in self._selected],
            "selected_word_tokens": self._selected_word_tokens,
            "current_query": self._current_query,
            "next_indices": {self.ACTION_NAMES[a]: v[0] for a, v in self._options.items()},
            "last_action": self._last_action,
            "last_selected_index": self._last_selected_index,
            "last_score": self._last_score,
            "stop_reason": self._stop_reason,
        }

    def step(self, action: int):
        """Apply one retrieval/stop action and return the exact shaped reward."""
        if not self._active:
            raise RuntimeError("Call reset() before step()")
        if self._done:
            raise RuntimeError("Episode ended; call reset()")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")
        action = int(action)
        reward = self._pending_initial_reward
        self._pending_initial_reward = 0.0
        self._last_action = action
        self._last_selected_index = None
        self._last_score = None

        if action == 3:
            self._done = True
            self._stop_reason = "agent_stop"
        else:
            index, score, query = self._options[action]
            if index in self._selected:
                raise AssertionError("Retrieval repeated a document")
            previously_read_titles = {self._sections[i][0] for i in self._selected}
            title = self._sections[index][0]
            if title in self._gold_titles and title not in previously_read_titles:
                reward += 0.5
            reward -= self._cost(index)
            self._selected.append(index)
            self._selected_word_tokens += self._word_lengths[index]
            self._current_query = query
            self._last_selected_index = index
            self._last_score = score
            cap = min(self.max_docs, len(self._sections))
            if len(self._selected) >= cap:
                self._done = True
                self._stop_reason = (
                    "candidate_pool_exhausted" if cap == len(self._sections)
                    else "budget_reached"
                )

        if self._done:
            read_titles = {self._sections[index][0] for index in self._selected}
            if self._gold_titles.issubset(read_titles):
                reward += 0.5
        observation = self._observation()
        return observation, float(reward), bool(self._done), False, self._info()
