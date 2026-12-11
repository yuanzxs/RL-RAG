"""Train DQN or PPO on identical retrieval states; log fixed validation metrics.

Pilot example from project root:
    .venv/Scripts/python.exe -B scripts/training/train_rl.py --algo dqn --steps 5000 --seed 42 --run-name dqn_pilot_seed42

Formal comparison uses the same --steps (a multiple of PPO's 512 rollout steps),
--cost-lambda, feature schema and validation question indices for both agents.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_checker import check_env

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from configs.file_path import PROJECT_ROOT, result_path
from src.ablation_env import NoExpansionWrapper
from src.rag_env import RagEvidenceEnv, load_split_data
from src.rl_eval import evaluate_model


PPO_ROLLOUT_STEPS = 512
LOG_FIELDS = (
    "timesteps", "elapsed_seconds", "steps_per_second", "exploration_rate",
    "train_episodes", "train_mean_return_100", "train_mean_docs_100",
    "train_stop_frequency_100", "train_immediate_stop_frequency_100",
    "val_questions", "val_mean_return", "val_complete_hit_rate",
    "val_mean_support_recall", "val_mean_selected_docs", "val_mean_word_tokens",
    "val_stop_frequency", "val_immediate_stop_frequency",
    "val_action_bm25", "val_action_dense", "val_action_expand", "val_action_stop",
)


def window_mean(values) -> float:
    """Average the latest completed training episodes, or mark an empty window."""
    return sum(values) / len(values) if values else float("nan")


class RetrievalProgressCallback(BaseCallback):
    """Collect training episodes and periodically score fixed validation IDs."""

    def __init__(
        self, eval_env: RagEvidenceEnv, eval_indices: list[int], eval_every: int,
        log_path: Path, best_model_path: Path,
    ) -> None:
        """Store evaluation settings and bounded training episode windows."""
        super().__init__()
        self.eval_env = eval_env
        self.eval_indices = eval_indices
        self.eval_every = eval_every
        self.log_path = log_path
        self.best_model_path = best_model_path
        self.episode_rewards = deque(maxlen=100)
        self.episode_docs = deque(maxlen=100)
        self.episode_stops = deque(maxlen=100)
        self.episode_immediate_stops = deque(maxlen=100)
        self.current_return = 0.0
        self.total_episodes = 0
        self.best_mean_return = -math.inf
        self.last_logged_step = 0
        self.started = time.monotonic()

    def _on_training_start(self) -> None:
        """Create the CSV once, before any policy updates or evaluations."""
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("w", encoding="utf-8-sig", newline="") as file:
            csv.DictWriter(file, fieldnames=LOG_FIELDS).writeheader()

    def _on_step(self) -> bool:
        """Read one SB3 vector step, record completed episodes and log checkpoints."""
        self.current_return += float(self.locals["rewards"][0])
        if bool(self.locals["dones"][0]):
            info = self.locals["infos"][0]
            docs = len(info["selected_indices"])
            stopped = info["stop_reason"] == "agent_stop"
            self.episode_rewards.append(self.current_return)
            self.episode_docs.append(docs)
            self.episode_stops.append(float(stopped))
            self.episode_immediate_stops.append(float(stopped and docs == 1))
            self.current_return = 0.0
            self.total_episodes += 1
        if self.num_timesteps % self.eval_every == 0:
            self.log_checkpoint()
        return True

    def _on_training_end(self) -> None:
        """Write a final evaluation even when steps are not a checkpoint multiple."""
        if self.num_timesteps != self.last_logged_step:
            self.log_checkpoint()

    def log_checkpoint(self) -> None:
        """Evaluate the current policy, append metrics and save a better checkpoint."""
        metrics = evaluate_model(self.model, self.eval_env, self.eval_indices)
        elapsed = max(time.monotonic() - self.started, 1e-6)
        row = {
            "timesteps": self.num_timesteps,
            "elapsed_seconds": round(elapsed, 3),
            "steps_per_second": round(self.num_timesteps / elapsed, 3),
            "exploration_rate": getattr(self.model, "exploration_rate", ""),
            "train_episodes": self.total_episodes,
            "train_mean_return_100": window_mean(self.episode_rewards),
            "train_mean_docs_100": window_mean(self.episode_docs),
            "train_stop_frequency_100": window_mean(self.episode_stops),
            "train_immediate_stop_frequency_100": window_mean(self.episode_immediate_stops),
            "val_questions": metrics["questions"],
            "val_mean_return": metrics["mean_return"],
            "val_complete_hit_rate": metrics["complete_hit_rate"],
            "val_mean_support_recall": metrics["mean_support_recall"],
            "val_mean_selected_docs": metrics["mean_selected_docs"],
            "val_mean_word_tokens": metrics["mean_word_tokens"],
            "val_stop_frequency": metrics["stop_frequency"],
            "val_immediate_stop_frequency": metrics["immediate_stop_frequency"],
            "val_action_bm25": metrics["action_fractions"][0],
            "val_action_dense": metrics["action_fractions"][1],
            "val_action_expand": metrics["action_fractions"][2],
            "val_action_stop": metrics["action_fractions"][3],
        }
        with self.log_path.open("a", encoding="utf-8-sig", newline="") as file:
            csv.DictWriter(file, fieldnames=LOG_FIELDS).writerow(row)
        if metrics["mean_return"] > self.best_mean_return:
            self.best_mean_return = metrics["mean_return"]
            self.model.save(self.best_model_path)
        self.last_logged_step = self.num_timesteps
        print(
            f"{self.num_timesteps:>6} steps | val return {metrics['mean_return']:.3f} | "
            f"complete {metrics['complete_hit_rate']:.3f} | "
            f"docs {metrics['mean_selected_docs']:.2f} | "
            f"stop {metrics['stop_frequency']:.2f}",
            flush=True,
        )


def make_model(algo: str, env: RagEvidenceEnv, seed: int, device: str):
    """Create a small MLP DQN or PPO with recorded, task-specific hyperparameters."""
    if algo == "dqn":
        parameters = {
            "learning_rate": 1e-4, "buffer_size": 50_000,
            "learning_starts": 1_000, "batch_size": 64,
            "gamma": 0.99, "train_freq": 4, "gradient_steps": 1,
            "target_update_interval": 1_000,
            "exploration_fraction": 0.3,
            "exploration_initial_eps": 1.0,
            "exploration_final_eps": 0.05,
            "policy_kwargs": {"net_arch": [128, 128]},
        }
        return DQN("MlpPolicy", env, seed=seed, device=device, verbose=0, **parameters), parameters
    if algo == "ppo":
        parameters = {
            "learning_rate": 3e-4, "n_steps": PPO_ROLLOUT_STEPS,
            "batch_size": 64, "n_epochs": 4,
            "gamma": 0.99, "gae_lambda": 0.95,
            "ent_coef": 0.01,
            "policy_kwargs": {"net_arch": [128, 128]},
        }
        return PPO("MlpPolicy", env, seed=seed, device=device, verbose=0, **parameters), parameters
    raise ValueError(f"Unknown algorithm: {algo}")


def write_metadata(path: Path, metadata: dict) -> None:
    """Record seeds, feature fingerprint, split choice and actual step budget."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)


def main() -> None:
    """Train one requested run and persist final/best models with CSV progress."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", choices=("dqn", "ppo"), required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cost-lambda", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--eval-questions", type=int, default=100)
    parser.add_argument("--run-name")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--no-expand", action="store_true", help="DQN/PPO ablation: remove action 2")
    args = parser.parse_args()
    if args.steps < 1 or args.eval_every < 1 or not 1 <= args.eval_questions <= 500:
        parser.error("steps/eval-every must be positive; eval-questions must be 1..500")
    if args.algo == "ppo" and args.steps % PPO_ROLLOUT_STEPS:
        parser.error(f"PPO steps must be a multiple of {PPO_ROLLOUT_STEPS} for equal budgets")
    variant = f"{args.algo}_no_expand" if args.no_expand else args.algo
    run_name = args.run_name or f"{variant}_seed{args.seed}_{args.steps}steps"
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_name):
        parser.error("run-name may use only letters, digits, underscore and hyphen")

    # Small MLPs are often faster on CPU with few PyTorch threads.
    torch.set_num_threads(min(4, torch.get_num_threads()))
    train_data = load_split_data("train")
    val_data = load_split_data("val")
    train_base = RagEvidenceEnv(split="train", cost_lambda=args.cost_lambda, data=train_data)
    val_base = RagEvidenceEnv(split="val", cost_lambda=args.cost_lambda, data=val_data)
    if train_base.state_encoder.fingerprint() != val_base.state_encoder.fingerprint():
        raise AssertionError("Train/validation feature schemas differ")
    train_env = NoExpansionWrapper(train_base) if args.no_expand else train_base
    val_env = NoExpansionWrapper(val_base) if args.no_expand else val_base
    check_env(train_env)
    eval_indices = np.linspace(
        0, len(val_data.records) - 1, args.eval_questions, dtype=int
    ).tolist()
    if len(set(eval_indices)) != len(eval_indices):
        raise AssertionError("Evaluation question indices must be unique")
    model, parameters = make_model(args.algo, train_env, args.seed, args.device)
    model_dir = PROJECT_ROOT / "models" / "rl" / run_name
    model_dir.mkdir(parents=True, exist_ok=True)
    log_path = result_path(f"{run_name}_log.csv")
    metadata_path = model_dir / "config.json"
    metadata = {
        "algorithm": args.algo, "seed": args.seed,
        "requested_timesteps": args.steps,
        "cost_lambda": args.cost_lambda, "device": args.device,
        "training_split": "train", "validation_split": "val",
        "validation_questions": args.eval_questions,
        "validation_indices_zero_based": eval_indices,
        "feature_fingerprint": train_base.state_encoder.fingerprint(),
        "observation_fingerprint": (
            train_env.observation_fingerprint() if args.no_expand
            else train_base.state_encoder.fingerprint()
        ),
        "ablation": "no_expand" if args.no_expand else "none",
        "action_count": int(train_env.action_space.n),
        "observation_size": train_base.state_encoder.size,
        "hyperparameters": parameters,
        "sb3_version": __import__("stable_baselines3").__version__,
    }
    write_metadata(metadata_path, metadata)
    callback = RetrievalProgressCallback(
        val_env, eval_indices, args.eval_every,
        log_path, model_dir / "best_model",
    )
    started = time.monotonic()
    model.learn(total_timesteps=args.steps, callback=callback, progress_bar=False)
    model.save(model_dir / "final_model")
    metadata.update({
        "actual_timesteps": model.num_timesteps,
        "training_seconds": round(time.monotonic() - started, 3),
        "best_validation_mean_return": callback.best_mean_return,
    })
    write_metadata(metadata_path, metadata)
    print(f"Final model: {model_dir / 'final_model.zip'}")
    print(f"Progress log: {log_path}")


if __name__ == "__main__":
    main()
