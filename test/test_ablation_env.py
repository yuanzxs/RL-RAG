"""Check that the shared DQN/PPO ablation cannot select or observe expansion evidence."""

from __future__ import annotations

import unittest

import numpy as np

from src.ablation_env import NoExpansionWrapper
from src.rag_env import RagEvidenceEnv
from test_rag_env import sample_data


class NoExpansionTests(unittest.TestCase):
    """Verify the three-action mapping and feature mask on a small question."""

    def test_hidden_expansion_and_stop_mapping(self) -> None:
        """Mask expansion fields and map policy action 2 to terminal stop."""
        base = RagEvidenceEnv(data=sample_data(), max_candidates=3)
        env = NoExpansionWrapper(base)
        observation, info = env.reset(seed=42)
        self.assertEqual(env.action_space.n, 3)
        self.assertNotIn("expand", info["next_indices"])
        for part in env.hidden_slices:
            np.testing.assert_array_equal(observation[part], 0.0)
        observation, reward, terminated, truncated, info = env.step(2)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["last_action"], 2)
        self.assertEqual(info["stop_reason"], "agent_stop")
        self.assertGreater(reward, 0)
        for part in env.hidden_slices:
            np.testing.assert_array_equal(observation[part], 0.0)


if __name__ == "__main__":
    unittest.main()
