"""Freeze one answer prompt/extractor and audit 20 validation questions offline.

The first 10 sampled validation IDs are reserved for the later API trial.
No API request is made by this script.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import DQN, PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from configs.file_path import PROJECT_ROOT, result_path
from src.answering import (
    EXTRACTOR_VERSION, INSTRUCTIONS, PROMPT_VERSION,
    build_answer_prompt, extract_answer, prompt_fingerprint,
)
from src.rag_env import RagEvidenceEnv


def read_json(path: Path):
    """Read the pre-test retrieval plan or an existing answer configuration."""
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def model_selections(model, env: RagEvidenceEnv, index: int) -> list[int]:
    """Run the frozen validation policy without reading answer or gold labels."""
    observation, info = env.reset(options={"index": index})
    while True:
        action, _ = model.predict(observation, deterministic=True)
        observation, _, terminated, truncated, info = env.step(int(action))
        if truncated:
            raise AssertionError("Unexpected truncated validation retrieval")
        if terminated:
            return info["selected_indices"]


def audit_question(record: dict, selected_indices: list[int]) -> dict:
    """Check label invariance, extraction roundtrip and fixed prompt size."""
    prompt = build_answer_prompt(record, selected_indices)
    altered = copy.deepcopy(record)
    altered["answer"] = "CHANGED_GOLD_ANSWER"
    altered["supporting_facts"] = {"title": ["CHANGED_GOLD_TITLE"]}
    if prompt != build_answer_prompt(altered, selected_indices):
        raise AssertionError("Answer/support labels leaked into the prompt")
    if extract_answer(json.dumps({"answer": record["answer"]})) != " ".join(
        record["answer"].strip().split()
    ):
        raise AssertionError("The answer extractor failed its roundtrip")
    return {
        "question_id": record["id"],
        "selected_indices": json.dumps(selected_indices),
        "prompt_chars": len(prompt),
        "prompt_utf8_bytes": len((INSTRUCTIONS + prompt).encode("utf-8")),
        "prompt_fingerprint": prompt_fingerprint("__prompt_spec__", prompt),
        "labels_invariant": True,
        "extractor_roundtrip": True,
    }


def write_audit(path: Path, rows: list[dict]) -> None:
    """Save the validation-only prompt audit without copying gold labels."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def freeze_answer_config(plan: dict, trial_indices: list[int]) -> Path:
    """Freeze retrieval and prompt choices while leaving API options local."""
    config = {
        "prompt_version": PROMPT_VERSION,
        "extractor_version": EXTRACTOR_VERSION,
        "prompt_spec_fingerprint": prompt_fingerprint("__prompt_spec__", ""),
        "instructions_sha256": hashlib.sha256(INSTRUCTIONS.encode()).hexdigest(),
        "primary_policy": plan["retrieval_primary"],
        "secondary_policy": plan["retrieval_cost_aware_secondary"],
        "answer_baselines": plan["answer_baselines"],
        "validation_trial_indices_zero_based": trial_indices,
        "test_indices_zero_based": plan["test_answer_indices_zero_based"],
        "never_send_answer_or_support_labels": True,
    }
    path = PROJECT_ROOT / "configs" / "frozen_answer_config.json"
    if path.is_file():
        previous = read_json(path)
        frozen_fields = (
            "primary_policy", "secondary_policy", "answer_baselines",
            "validation_trial_indices_zero_based", "test_indices_zero_based",
        )
        if any(previous.get(field) != config[field] for field in frozen_fields):
            raise ValueError("Existing frozen question or retrieval choices differ")
    with path.open("w", encoding="utf-8") as file:
        json.dump(config, file, ensure_ascii=False, indent=2)
    return path


def main() -> None:
    """Audit one prompt on 20 val questions and reserve 10 for an API pilot."""
    torch.set_num_threads(min(4, torch.get_num_threads()))
    plan = read_json(PROJECT_ROOT / "configs" / "frozen_evaluation.json")
    spec = plan["retrieval_primary"]
    model_class = DQN if spec["algorithm"] == "dqn" else PPO
    model = model_class.load(
        PROJECT_ROOT / "models" / "rl" / spec["run_name"] / spec["checkpoint"],
        device="cpu",
    )
    env = RagEvidenceEnv(split="val", cost_lambda=plan["cost_lambda"])
    drawn = [int(item) for item in np.random.default_rng(42).choice(500, 20, replace=False)]
    indices = sorted(drawn)
    rows = []
    examples = []
    for index in indices:
        record = env.data.records[index]
        selected = model_selections(model, env, index)
        rows.append({"dataset_index": index + 1, **audit_question(record, selected)})
        if len(examples) < 3:
            examples.append({
                "dataset_index": index + 1, "question_id": record["id"],
                "selected_indices": selected,
                "instructions": INSTRUCTIONS,
                "prompt": build_answer_prompt(record, selected),
            })
    trial_indices = sorted(drawn[:10])
    audit_path = result_path("prompt_audit_val_20.csv")
    write_audit(audit_path, rows)
    config_path = freeze_answer_config(plan, trial_indices)
    trial = [row for row in rows if row["dataset_index"] - 1 in trial_indices]
    preview_path = result_path("prompt_examples.json")
    with preview_path.open("w", encoding="utf-8") as file:
        json.dump({
            "examples": examples,
            "trial_question_count": len(trial),
            "prompt_utf8_bytes_total": sum(row["prompt_utf8_bytes"] for row in trial),
            "note": "Prompt samples and UTF-8 input size only.",
        }, file, ensure_ascii=False, indent=2)
    print(f"Audited 20 validation prompts and JSON extraction; no API calls made")
    print(f"Mean prompt bytes: {sum(row['prompt_utf8_bytes'] for row in rows) / len(rows):.0f}")
    print("Reserved 10 validation questions for the API trial")
    print("Prompt size is recorded without a price estimate")
    print(f"Audit: {audit_path}; config: {config_path}; examples: {preview_path}")


if __name__ == "__main__":
    main()
