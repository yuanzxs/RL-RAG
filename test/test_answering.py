"""Verify answer prompts ignore labels and JSON extraction is strict."""

from __future__ import annotations

import copy
import unittest

from src.answering import build_answer_prompt, extract_answer, prompt_fingerprint
from test_rag_env import sample_data


class AnsweringTests(unittest.TestCase):
    """Check prompt invariance and useful structured-output failure modes."""

    def test_prompt_uses_only_question_and_selected_context(self) -> None:
        """Changing answer/supporting facts cannot change the model request."""
        original = sample_data().records[0]
        altered = copy.deepcopy(original)
        altered["answer"] = "DIFFERENT_GOLD_ANSWER"
        altered["supporting_facts"]["title"] = ["B"]
        first = build_answer_prompt(original, [0, 2])
        second = build_answer_prompt(altered, [0, 2])
        self.assertEqual(first, second)
        self.assertIn("Document 1: A", first)
        self.assertIn("Document 2: C", first)
        self.assertNotIn("DIFFERENT_GOLD_ANSWER", first)
        self.assertEqual(
            prompt_fingerprint("test-model", first),
            prompt_fingerprint("test-model", second),
        )

    def test_json_answer_parser(self) -> None:
        """Accept one answer string and reject malformed or extra fields."""
        self.assertEqual(extract_answer('{"answer":"  Rosie   Mac "}'), "Rosie Mac")
        for output in ('not json', '{"answer": 5}', '{"answer":"x","gold":"y"}'):
            with self.assertRaises(ValueError):
                extract_answer(output)


if __name__ == "__main__":
    unittest.main()
