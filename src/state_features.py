"""Fixed, label-free numeric state encoding shared by DQN and PPO.

No mean/variance is fitted on a data split. The fixed scales below prevent
validation or test statistics from entering the training features.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np


SCALAR_FIELDS = (
    ("bm25_next_over_first", "next original BM25 score / first BM25 score"),
    ("dense_next_cosine", "cached cosine score, already in [-1, 1]"),
    ("expanded_bm25_squashed", "max(expanded score, 0) / (1 + max(score, 0))"),
    ("read_fraction", "number of read documents / max_docs"),
    ("remaining_fraction", "remaining document slots / max_docs"),
    ("candidate_fraction", "candidate count / max_candidates"),
    ("read_word_tokens_scaled", "min(read regex-word count / 1024, 1)"),
    ("query_word_tokens_scaled", "min(current query regex-word count / 64, 1)"),
    ("expansion_keyword_fraction", "number of expansion keywords / 2"),
)


class StateEncoder:
    """Convert retrieval state into the same bounded float vector for both agents."""

    def __init__(self, embedding_dim: int, max_docs: int, max_candidates: int) -> None:
        """Fix embedding width and evidence limits before any episode starts."""
        if embedding_dim < 1 or max_docs < 1 or max_candidates < 1:
            raise ValueError("Invalid fixed state dimensions")
        self.embedding_dim = embedding_dim
        self.max_docs = max_docs
        self.max_candidates = max_candidates
        self.size = 5 * embedding_dim + len(SCALAR_FIELDS) + max_candidates + 4

    def schema(self) -> list[dict]:
        """Describe every observation slice and its fixed normalization rule."""
        fields = []
        position = 0
        for name in (
            "question_embedding", "mean_read_embedding", "next_bm25_embedding",
            "next_dense_embedding", "next_expansion_embedding",
        ):
            fields.append({
                "name": name, "start": position,
                "stop_exclusive": position + self.embedding_dim,
                "normalization": "L2-normalized cache vector; mean for read evidence",
            })
            position += self.embedding_dim
        for name, normalization in SCALAR_FIELDS:
            fields.append({
                "name": name, "start": position, "stop_exclusive": position + 1,
                "normalization": normalization,
            })
            position += 1
        fields.append({
            "name": "read_candidate_mask", "start": position,
            "stop_exclusive": position + self.max_candidates,
            "normalization": "1 if the candidate has been read, otherwise 0; padded with 0",
        })
        position += self.max_candidates
        fields.append({
            "name": "previous_action_one_hot", "start": position,
            "stop_exclusive": position + 4,
            "normalization": "one-hot action 0/1/2/3; all zero immediately after reset",
        })
        assert position + 4 == self.size
        return fields

    def fingerprint(self) -> str:
        """Hash the fixed feature order and normalization for model metadata."""
        payload = json.dumps(self.schema(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def encode(
        self,
        *,
        question_embedding: np.ndarray,
        read_embeddings: np.ndarray,
        next_embeddings: dict[int, np.ndarray],
        next_scores: dict[int, float],
        first_bm25_score: float,
        selected_indices: list[int],
        selected_word_tokens: int,
        current_query_word_tokens: int,
        expansion_keyword_count: int,
        last_action: int | None,
        n_candidates: int,
    ) -> np.ndarray:
        """Encode only text vectors, retrieval scores, budget and action history.

        Answer text and gold supporting titles are intentionally absent from
        this function's arguments, so they cannot influence policy input.
        """
        d = self.embedding_dim
        question = np.asarray(question_embedding, dtype=np.float32)
        read = np.asarray(read_embeddings, dtype=np.float32)
        if question.shape != (d,) or read.ndim != 2 or read.shape != (len(selected_indices), d):
            raise ValueError("Question or read-document embeddings have wrong shape")
        if (
            not selected_indices or len(set(selected_indices)) != len(selected_indices)
            or len(selected_indices) > self.max_docs
            or not 1 <= n_candidates <= self.max_candidates
            or any(index < 0 or index >= n_candidates for index in selected_indices)
        ):
            raise ValueError("Read candidate indices are invalid")
        vectors = [question, read.mean(axis=0)]
        for action in (0, 1, 2):
            vector = np.asarray(next_embeddings.get(action, np.zeros(d)), dtype=np.float32)
            if vector.shape != (d,):
                raise ValueError("Next candidate embedding has wrong shape")
            vectors.append(vector)
        if not all(np.isfinite(vector).all() and np.max(np.abs(vector)) <= 1.001 for vector in vectors):
            raise ValueError("Embeddings must be finite and already normalized")

        # All scales are fixed here; no statistics from validation/test are fitted.
        bm25_next = next_scores.get(0, 0.0)
        bm25_ratio = bm25_next / first_bm25_score if first_bm25_score > 0 else 0.0
        dense_score = next_scores.get(1, 0.0)
        expanded_positive = max(next_scores.get(2, 0.0), 0.0)
        scalars = np.asarray([
            bm25_ratio,
            dense_score,
            expanded_positive / (1.0 + expanded_positive),
            len(selected_indices) / self.max_docs,
            (self.max_docs - len(selected_indices)) / self.max_docs,
            n_candidates / self.max_candidates,
            min(selected_word_tokens / 1024.0, 1.0),
            min(current_query_word_tokens / 64.0, 1.0),
            expansion_keyword_count / 2.0,
        ], dtype=np.float32)
        if not np.isfinite(scalars).all() or np.max(np.abs(scalars)) > 1.001:
            raise ValueError("A normalized scalar feature escaped [-1, 1]")

        read_mask = np.zeros(self.max_candidates, dtype=np.float32)
        read_mask[selected_indices] = 1.0
        action_one_hot = np.zeros(4, dtype=np.float32)
        if last_action is not None:
            if last_action not in (0, 1, 2, 3):
                raise ValueError("Previous action must be 0, 1, 2 or 3")
            action_one_hot[last_action] = 1.0
        observation = np.concatenate([*vectors, scalars, read_mask, action_one_hot])
        if observation.shape != (self.size,):
            raise AssertionError("Unexpected fixed observation length")
        return np.clip(observation, -1.0, 1.0).astype(np.float32)
