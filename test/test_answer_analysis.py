"""Check Day 18's two critical safeguards: failure attribution and partial scores."""

from __future__ import annotations

import unittest

from scripts.answering.analyze_answers import evidence_details, failure_type, summarize


class Day18AnalysisTests(unittest.TestCase):
    """Exercise offline classification without requiring an API or local dataset."""

    def test_missing_support_is_not_called_an_answer_failure(self) -> None:
        """A missing gold title must remain a retrieval failure."""
        record = {
            "id": "q1", "answer": "Paris", "supporting_facts": [["A", 0], ["B", 0]],
            "context": [["A", ["Paris is mentioned here."]], ["B", ["Second-hop fact."]]],
        }
        details = evidence_details(record, [0])
        self.assertFalse(details["evidence_complete"])
        self.assertTrue(details["gold_answer_literal_in_selected_text"])
        self.assertEqual(failure_type("completed", 0.0, details["evidence_complete"]), "retrieval_failure_missing_gold")
        self.assertEqual(failure_type("completed", 0.0, True), "answer_failure_with_complete_evidence")

    def test_incomplete_group_has_no_final_em_f1(self) -> None:
        """A partial API run may show provisional metrics but not final ones."""
        base = {
            "run_id": "trial", "provider": "example", "model": "demo", "split": "test",
            "policy": "primary", "question_type": "bridge", "cached_input_tokens": "",
            "output_tokens": "", "failure_type": "pending_or_incomplete",
        }
        rows = [
            {**base, "status": "completed", "em": 1.0, "f1": 1.0, "input_tokens": "25", "failure_type": "correct_answer"},
            {**base, "status": "pending", "em": "", "f1": "", "input_tokens": ""},
        ]
        overall = next(row for row in summarize(rows) if row["question_type"] == "all")
        self.assertEqual(overall["expected_questions"], 2)
        self.assertEqual(overall["completed_questions"], 1)
        self.assertEqual(overall["answer_em"], "")
        self.assertEqual(overall["answer_f1"], "")
        self.assertEqual(overall["partial_em_completed_only"], 1.0)
        self.assertEqual(overall["total_input_tokens"], 25)


if __name__ == "__main__":
    unittest.main()
