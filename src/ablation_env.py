"""Three-action environment that removes evidence expansion from DQN or PPO."""

from __future__ import annotations

import hashlib

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.rag_env import RagEvidenceEnv


class NoExpansionWrapper(gym.Wrapper):
    """Expose BM25, dense and stop while hiding expansion-specific features."""

    ablate_expansion = True
    ACTION_NAMES = ("bm25", "dense", "stop")

    def __init__(self, env: RagEvidenceEnv) -> None:
        """Replace the four-action space with three actions and fixed masks."""
        super().__init__(env)
        self.action_space = spaces.Discrete(3)
        self.observation_space = env.observation_space
        hidden_names = {
            "next_expansion_embedding", "expanded_bm25_squashed",
            "expansion_keyword_fraction",
        }
        self.hidden_slices = tuple(
            slice(field["start"], field["stop_exclusive"])
            for field in env.state_encoder.schema()
            if field["name"] in hidden_names
        )
        if len(self.hidden_slices) != len(hidden_names):
            raise ValueError("Feature schema lacks an expansion field")

    def observation_fingerprint(self) -> str:
        """Identify the base schema together with the hidden expansion slices."""
        source = self.env.state_encoder.fingerprint()
        masks = ",".join(f"{field.start}:{field.stop}" for field in self.hidden_slices)
        return hashlib.sha256(f"{source}|no_expand|{masks}".encode()).hexdigest()

    def base_action(self, action: int) -> int:
        """Map policy stop action 2 to the original environment stop action 3."""
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid ablation action: {action}")
        return 3 if int(action) == 2 else int(action)

    def _mask_observation(self, observation: np.ndarray) -> np.ndarray:
        """Zero the unavailable expansion candidate, score and keyword features."""
        masked = observation.copy()
        for part in self.hidden_slices:
            masked[part] = 0.0
        return masked

    def _filter_info(self, info: dict) -> dict:
        """Remove the expansion option from action hints returned for inspection."""
        filtered = dict(info)
        filtered["next_indices"] = {
            name: index for name, index in info["next_indices"].items()
            if name != "expand"
        }
        if filtered["last_action"] == 3:
            filtered["last_action"] = 2
        return filtered

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """Reset the underlying question and mask unavailable action features."""
        observation, info = self.env.reset(seed=seed, options=options)
        return self._mask_observation(observation), self._filter_info(info)

    def step(self, action: int):
        """Execute BM25/dense/stop and return an expansion-free observation."""
        observation, reward, terminated, truncated, info = self.env.step(
            self.base_action(action)
        )
        return (
            self._mask_observation(observation), reward, terminated,
            truncated, self._filter_info(info),
        )
