"""Day 8: freeze feature schema and audit label isolation on validation data.

Run from the project root:
    .venv/Scripts/python.exe -B scripts/environment/check_state_features.py
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from configs.file_path import result_path
from src.evidence_expand import candidate_sections
from src.rag_env import RagEvidenceEnv, RetrievalData


def one_record_data(source: RetrievalData, index: int, record: dict) -> RetrievalData:
    """Build a one-question cache view without copying the large embedding arrays."""
    start, end = source.offsets[index:index + 2]
    return RetrievalData(
        records=[record],
        bm25_rankings=[source.bm25_rankings[index]],
        dense_rankings=[source.dense_rankings[index]],
        question_embeddings=source.question_embeddings[index:index + 1],
        document_embeddings=source.document_embeddings[start:end],
        offsets=np.asarray([0, end - start], dtype=np.int64),
    )


def audit_label_isolation(source: RetrievalData, indices: list[int]) -> int:
    """Alter answer and support labels, then compare complete policy inputs."""
    checked = 0
    for index in indices:
        original = source.records[index]
        changed = copy.deepcopy(original)
        changed["answer"] = "DELIBERATELY_CHANGED_LABEL"
        changed["supporting_facts"] = {"title": [candidate_sections(original)[0][0]]}
        plain = RagEvidenceEnv(split="val", data=one_record_data(source, index, original))
        altered = RagEvidenceEnv(split="val", data=one_record_data(source, index, changed))
        left_obs, left_info = plain.reset(seed=42)
        right_obs, right_info = altered.reset(seed=42)
        for action in (0, 1, 2, 3):
            np.testing.assert_array_equal(left_obs, right_obs)
            if left_info != right_info:
                raise AssertionError("Info changed when only labels changed")
            if any("answer" in key or "gold" in key or "support" in key for key in left_info):
                raise AssertionError("Gold information is exposed through info")
            left_obs, _, left_done, _, left_info = plain.step(action)
            right_obs, _, right_done, _, right_info = altered.step(action)
            if left_done != right_done:
                raise AssertionError("Labels changed an episode transition")
            if left_done:
                np.testing.assert_array_equal(left_obs, right_obs)
                if left_info != right_info:
                    raise AssertionError("Terminal info changed with labels")
                break
        checked += 1
    return checked


def write_report(env: RagEvidenceEnv, checked: int) -> Path:
    """Write the field map, fixed scales and measured validation bounds to JSON."""
    encoder = env.state_encoder
    observations = np.stack([
        env.reset(options={"index": index})[0]
        for index in range(len(env.data.records))
    ])
    if not np.isfinite(observations).all() or not np.all(np.abs(observations) <= 1):
        raise AssertionError("Validation observations contain nonfinite/out-of-range values")
    report = {
        "encoder_fingerprint": encoder.fingerprint(),
        "observation_size": encoder.size,
        "dtype": "float32",
        "range": [-1.0, 1.0],
        "fields": encoder.schema(),
        "normalization_fit": "fixed constants only; no statistics fitted on any split",
        "label_perturbation_questions_checked": checked,
        "answer_or_support_labels_in_observation": False,
        "test_split_loaded": False,
        "validation_reset_observation_min": float(observations.min()),
        "validation_reset_observation_max": float(observations.max()),
    }
    output = result_path("state_schema.json")
    with output.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
    return output


def main() -> None:
    """Audit reproducible state layout and absence of policy-visible labels."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 1 <= args.audit_size <= 500:
        parser.error("--audit-size must be between 1 and 500")
    env = RagEvidenceEnv(split="val")
    indices = np.random.default_rng(args.seed).choice(
        len(env.data.records), size=args.audit_size, replace=False
    ).tolist()
    checked = audit_label_isolation(env.data, indices)
    output = write_report(env, checked)
    print(
        f"State fixed: {env.state_encoder.size} float32 features; "
        f"{checked} answer/support-label perturbations left observations unchanged"
    )
    print(f"Schema fingerprint: {env.state_encoder.fingerprint()}")
    print(f"Schema: {output}")


if __name__ == "__main__":
    main()
