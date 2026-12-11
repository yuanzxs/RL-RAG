"""Focused checks for deterministic retrieval decisions."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.retrieval.bm25_baseline import bm25_scores, get_paragraphs
from src.evidence_expand import (
    candidate_sections,
    expand_and_rank,
    paragraph_text,
    select_by_score_threshold,
)


class EvidenceExpansionTests(unittest.TestCase):
    def setUp(self):
        self.record = {
            "question": "Which book did Alice write?",
            "context": {
                "title": ["Alice", "The Blue Planet", "Red Rock"],
                "sentences": [
                    ["Alice wrote the book The Blue Planet in 1990."],
                    ["The Blue Planet is a novel by Alice."],
                    ["Red Rock is a mountain."],
                ],
            },
            "answer": "ignored by retrieval",
            "supporting_facts": {"title": ["Alice", "The Blue Planet"]},
        }

    def test_bridge_title_expands_query_and_skips_read_document(self):
        sections = candidate_sections(self.record)
        first = expand_and_rank(
            self.record["question"], sections, [0], bm25_scores
        )
        second = expand_and_rank(
            self.record["question"], sections, [0], bm25_scores
        )
        self.assertEqual(first, second)
        self.assertEqual(first.selected_index, 1)
        self.assertIn("The Blue Planet", first.keywords)
        self.assertIn("Alice", first.query)
        self.assertEqual(
            [paragraph_text(section) for section in sections],
            [text for _, text in get_paragraphs(self.record)],
        )

    def test_no_unread_candidate_and_repeated_read_rejected(self):
        sections = candidate_sections(self.record)
        self.assertIsNone(
            expand_and_rank(self.record["question"], sections, [0, 1, 2], bm25_scores)
        )
        with self.assertRaises(ValueError):
            expand_and_rank(self.record["question"], sections, [0, 0], bm25_scores)

    def test_later_sentence_with_second_hop_title_is_used(self):
        record = {
            "question": "Which book did Alice write on Friday?",
            "context": {
                "title": ["Alice", "The Blue Planet", "Red Rock"],
                "sentences": [
                    ["Alice wrote on Friday.", "She wrote The Blue Planet."],
                    ["The Blue Planet is a novel."],
                    ["Red Rock is a mountain."],
                ],
            },
        }
        step = expand_and_rank(
            record["question"], candidate_sections(record), [0], bm25_scores
        )
        self.assertEqual(step.source_sentence, "She wrote The Blue Planet.")
        self.assertIn("The Blue Planet", step.keywords)

    def test_generic_parenthetical_alias_is_not_a_title_link(self):
        record = {
            "question": "Which actor appeared in The Island?",
            "context": {
                "title": ["Corsica wine", "The Island (2005 film)"],
                "sentences": [
                    ["The island is near France."],
                    ["The Island is a film."],
                ],
            },
        }
        step = expand_and_rank(
            record["question"], candidate_sections(record), [0], bm25_scores
        )
        self.assertNotIn("The Island (2005 film)", step.keywords)

    def test_parenthetical_title_uses_only_phrase_seen_in_evidence(self):
        record = {
            "question": "Which hockey team did Alex play for?",
            "context": {
                "title": ["Alex", "Winnipeg Jets (1972–96)", "Other team"],
                "sentences": [
                    ["Alex played for the Winnipeg Jets."],
                    ["The Winnipeg Jets were a hockey team."],
                    ["Other team played elsewhere."],
                ],
            },
        }
        step = expand_and_rank(
            record["question"], candidate_sections(record), [0], bm25_scores
        )
        self.assertIn("Winnipeg Jets", step.keywords)
        self.assertNotIn("1972", step.query)

    def test_support_labels_cannot_change_retrieval(self):
        sections = candidate_sections(self.record)
        changed = {
            **self.record,
            "answer": "another answer",
            "supporting_facts": {"title": ["Red Rock"]},
        }
        self.assertEqual(
            expand_and_rank(self.record["question"], sections, [0], bm25_scores),
            expand_and_rank(
                changed["question"], candidate_sections(changed), [0], bm25_scores
            ),
        )

    def test_threshold_handles_score_gap_budget_and_zero_scores(self):
        decision = select_by_score_threshold([0, 1, 2], [10, 6, 2], 0.5)
        self.assertEqual(decision.selected_indices, (0, 1))
        self.assertEqual(decision.stop_reason, "score_below_threshold")
        self.assertEqual(
            select_by_score_threshold([0, 1, 2], [10, 6, 2], 0.0, 2)
            .selected_indices,
            (0, 1),
        )
        self.assertEqual(
            select_by_score_threshold([0, 1], [0, 0], 0.1).selected_indices,
            (0,),
        )


if __name__ == "__main__":
    unittest.main()
