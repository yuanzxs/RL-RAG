"""Check topic routing for result files after the folder migration."""

from __future__ import annotations

import unittest

from configs.file_path import RESULTS_DIR, result_path


class ResultPathTests(unittest.TestCase):
    """Keep common outputs together and reject unclassified filenames."""

    def test_result_categories(self) -> None:
        """Route representative files to their intended topic folders."""
        expected = {
            "bm25_baseline_val.csv": "bm25",
            "dense_baseline_val.csv": "dense",
            "dense_misses_val_top3.csv": "dense",
            "dqn_seed42_30720steps_log.csv": "dqn",
            "ppo_seed42_30720steps_log.csv": "ppo",
            "gate_val.json": "environment",
            "dqn_ppo_paired_val.csv": "analysis",
            "dqn_no_expansion_ablation_val.csv": "analysis",
            "ppo_no_expansion_ablation_val.csv": "analysis",
            "ppo_no_expand_formal_full_val.csv": "ppo",
            "quality_cost_val.png": "analysis",
            "test_retrieval_summary.csv": "retrieval_test",
            "test_retrieval_review_20.csv": "answering/analysis",
            "prompt_examples.json": "answering/prompt",
            "preview_test_primary.csv": "answering/preflight",
            "val_answer_summary.csv": "answering/analysis",
        }
        for filename, folder in expected.items():
            with self.subTest(filename=filename):
                self.assertEqual(result_path(filename).parent, RESULTS_DIR / folder)

    def test_unknown_or_nested_name_is_rejected(self) -> None:
        """Require new output types to be explicitly placed in the layout."""
        for filename in ("unknown.csv", "../bm25_baseline_val.csv"):
            with self.subTest(filename=filename), self.assertRaises(ValueError):
                result_path(filename)


if __name__ == "__main__":
    unittest.main()
