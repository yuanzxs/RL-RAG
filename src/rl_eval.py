"""Deterministic, offline validation of a trained retrieval policy."""

from __future__ import annotations

import math

from scripts.retrieval.bm25_baseline import get_gold_titles
from src.rag_env import RagEvidenceEnv
from src.rl_metrics import aggregate_scores, score_selection


def evaluate_model_details(model, env: RagEvidenceEnv, indices: list[int]) -> tuple[dict, list[dict]]:
    """Return summary and per-question rows for deterministic policy episodes.

    Gold titles are read only after each episode ends. The model receives the
    numeric observation from RagEvidenceEnv and never the scored rows.
    """
    if not indices or len(set(indices)) != len(indices):
        raise ValueError("Evaluation indices must be nonempty and unique")
    rows = []
    base_env = env.unwrapped
    no_expansion = getattr(env, "ablate_expansion", False)
    action_counts = [0, 0, 0, 0]
    stop_count = immediate_stop_count = 0
    for index in indices:
        observation, info = env.reset(options={"index": index})
        episode_return = 0.0
        actions = []
        while True:
            action, _ = model.predict(observation, deterministic=True)
            action = int(action)
            if not env.action_space.contains(action):
                raise AssertionError("Policy returned an invalid action")
            full_action = env.base_action(action) if no_expansion else action
            action_counts[full_action] += 1
            actions.append(full_action)
            observation, reward, terminated, truncated, info = env.step(action)
            episode_return += reward
            if truncated:
                raise AssertionError("Unexpected truncation in finite retrieval episode")
            if terminated:
                break
        scored = score_selection(
            base_env.data.records[index], info["selected_indices"], base_env.cost_lambda
        )
        if not math.isclose(episode_return, scored["expected_return"], abs_tol=1e-8):
            raise AssertionError(f"Environment return differs from offline formula: {index}")
        gold_count = len(get_gold_titles(base_env.data.records[index]))
        rows.append({
            "dataset_index": index + 1,
            "question_id": info["question_id"],
            "question_type": base_env.data.records[index].get("type", ""),
            "actions": actions,
            "selected_indices": info["selected_indices"],
            "selected_titles": info["selected_titles"],
            "stop_reason": info["stop_reason"],
            "support_bonus": 0.5 * scored["support_recall"] * gold_count,
            "retrieval_cost": base_env.cost_lambda * scored["word_tokens"] / 256,
            "terminal_bonus": 0.5 * scored["complete_hit"],
            **scored,
        })
        stop_count += info["stop_reason"] == "agent_stop"
        immediate_stop_count += actions == [3]
    summary = aggregate_scores(rows)
    summary.update({
        "stop_frequency": stop_count / len(indices),
        "immediate_stop_frequency": immediate_stop_count / len(indices),
        "action_counts": action_counts,
        "action_fractions": [count / sum(action_counts) for count in action_counts],
    })
    return summary, rows


def evaluate_model(model, env: RagEvidenceEnv, indices: list[int]) -> dict:
    """Return only aggregate metrics for quick fixed-subset training checkpoints."""
    return evaluate_model_details(model, env, indices)[0]
