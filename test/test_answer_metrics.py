"""Check the answer metric against representative HotpotQA cases."""

from __future__ import annotations

import unittest

from src.answer_metrics import answer_em_f1, normalize_answer


class AnswerMetricTests(unittest.TestCase):
    """Verify normalization, overlap and special yes/no scoring."""

    def test_normalization_and_exact_match(self) -> None:
        """Ignore case, articles, punctuation and repeated whitespace."""
        self.assertEqual(normalize_answer(" The   Beatles! "), "beatles")
        self.assertEqual(answer_em_f1("The Beatles", "beatles"), (1.0, 1.0))

    def test_partial_overlap_and_special_answers(self) -> None:
        """Give partial word credit except for incompatible yes/no answers."""
        self.assertEqual(answer_em_f1("Rosie Mac", "Rosie Macdonald"), (0.0, 0.5))
        self.assertEqual(answer_em_f1("yes", "no"), (0.0, 0.0))
        self.assertEqual(answer_em_f1("yes indeed", "yes"), (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
