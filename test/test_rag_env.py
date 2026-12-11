"""Focused checks for episode transitions, reward accounting and label isolation."""

from __future__ import annotations

import copy
import math
import unittest

import numpy as np

from src.evidence_expand import candidate_sections, paragraph_text, tokenize
from src.rag_env import RagEvidenceEnv, RetrievalData


def sample_data() -> RetrievalData:
    record = {
        "id": "q1",
        "question": "What links A and C?",
        "answer": "secret answer",
        "supporting_facts": {"title": ["A", "C"], "sent_id": [0, 0]},
        "context": {
            "title": ["A", "B", "C"],
            "sentences": [["A links C."], ["B is unrelated."], ["C links A."]],
        },
    }
    return RetrievalData(
        records=[record],
        bm25_rankings=[
            {"id": "q1", "n_candidates": 3,
             "ranked_indices": [0, 1, 2], "scores_by_index": [3.0, 2.0, 1.0]}
        ],
        dense_rankings=[
            {"id": "q1", "n_candidates": 3,
             "ranked_indices": [2, 1, 0], "scores_by_index": [0.1, 0.2, 0.9]}
        ],
        question_embeddings=np.asarray([[0.6, 0.8]], dtype=np.float32),
        document_embeddings=np.asarray(
            [[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]], dtype=np.float32
        ),
        offsets=np.asarray([0, 3], dtype=np.int64),
    )


class RagEvidenceEnvTests(unittest.TestCase):
    def setUp(self) -> None:
        self.data = sample_data()
        self.env = RagEvidenceEnv(data=self.data, max_candidates=3, cost_lambda=0.1)
        sections = candidate_sections(self.data.records[0])
        self.costs = [
            0.1 * len(tokenize(paragraph_text(section))) / 256.0
            for section in sections
        ]

    def test_initial_document_stop_and_label_isolation(self) -> None:
        observation, info = self.env.reset(seed=42)
        self.assertTrue(self.env.observation_space.contains(observation))
        self.assertEqual(info["selected_indices"], [0])
        self.assertEqual(info["next_indices"]["bm25"], 1)
        self.assertEqual(info["next_indices"]["dense"], 2)
        self.assertFalse(any("gold" in key or "answer" in key for key in info))

        changed = copy.deepcopy(self.data)
        changed.records[0]["answer"] = "different secret"
        changed.records[0]["supporting_facts"]["title"] = ["B", "C"]
        other = RagEvidenceEnv(data=changed, max_candidates=3, cost_lambda=0.1)
        other_observation, other_info = other.reset(seed=42)
        np.testing.assert_array_equal(observation, other_observation)
        self.assertEqual(info, other_info)

        _, reward, terminated, truncated, info = self.env.step(3)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["stop_reason"], "agent_stop")
        self.assertEqual(info["selected_indices"], [0])
        self.assertTrue(math.isclose(reward, 0.5 - self.costs[0]))
        with self.assertRaises(RuntimeError):
            self.env.step(3)

    def test_mixed_retrieval_budget_and_terminal_bonus(self) -> None:
        self.env.reset(seed=42)
        _, first_reward, done, _, info = self.env.step(0)
        self.assertFalse(done)
        self.assertEqual(info["selected_indices"], [0, 1])
        self.assertTrue(math.isclose(first_reward, 0.5 - self.costs[0] - self.costs[1]))
        _, second_reward, done, _, info = self.env.step(1)
        self.assertTrue(done)
        self.assertEqual(info["stop_reason"], "candidate_pool_exhausted")
        self.assertEqual(info["selected_indices"], [0, 1, 2])
        self.assertTrue(math.isclose(second_reward, 1.0 - self.costs[2]))
        self.assertTrue(math.isclose(first_reward + second_reward, 1.5 - sum(self.costs)))

    def test_stop_after_both_gold_and_max_docs(self) -> None:
        self.env.reset(seed=42)
        _, first_reward, done, _, info = self.env.step(1)
        self.assertFalse(done)
        self.assertEqual(info["selected_indices"], [0, 2])
        self.assertTrue(math.isclose(first_reward, 1.0 - self.costs[0] - self.costs[2]))
        _, final_reward, done, _, _ = self.env.step(3)
        self.assertTrue(done)
        self.assertEqual(final_reward, 0.5)

        capped = RagEvidenceEnv(
            data=self.data, max_candidates=3, max_docs=2, cost_lambda=0.1
        )
        capped.reset(seed=42)
        _, reward, done, _, info = capped.step(1)
        self.assertTrue(done)
        self.assertEqual(info["stop_reason"], "budget_reached")
        self.assertTrue(math.isclose(reward, 1.5 - self.costs[0] - self.costs[2]))

    def test_expansion_uses_unread_document(self) -> None:
        _, info = self.env.reset(seed=42)
        next_index = info["next_indices"]["expand"]
        self.assertNotEqual(next_index, 0)
        _, _, _, _, info = self.env.step(2)
        self.assertEqual(info["last_selected_index"], next_index)
        self.assertIn("A", info["current_query"])
        self.assertEqual(len(set(info["selected_indices"])), 2)


if __name__ == "__main__":
    unittest.main()
