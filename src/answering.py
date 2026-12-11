"""Shared, label-free HotpotQA answer prompt and strict JSON answer parser."""

from __future__ import annotations

import hashlib
import json

from src.evidence_expand import candidate_sections


PROMPT_VERSION = "hotpot_answer_v1"
EXTRACTOR_VERSION = "json_answer_v1"
MAX_CHARS_PER_DOCUMENT = 3500
INSTRUCTIONS = (
    "Answer the question using only the supplied documents. "
    "Return one short exact answer. For a yes/no question, answer yes or no. "
    "If the documents do not support an answer, return an empty string. "
    "Do not explain your answer or cite document numbers."
)


def response_text_format() -> dict:
    """Require a single string field named answer in Responses structured output."""
    return {
        "format": {
            "type": "json_schema",
            "name": PROMPT_VERSION,
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
                "additionalProperties": False,
            },
        }
    }


def build_answer_prompt(record: dict, selected_indices: list[int]) -> str:
    """Build the same question-and-evidence input for every retrieval policy.

    Only question and candidate context are read. Gold answer and supporting
    facts are never accessed, even when they exist in the original record.
    """
    sections = candidate_sections(record)
    if (
        not 1 <= len(selected_indices) <= 5
        or len(set(selected_indices)) != len(selected_indices)
        or any(index < 0 or index >= len(sections) for index in selected_indices)
    ):
        raise ValueError("Selected document indices are empty, repeated or invalid")
    blocks = []
    for position, index in enumerate(selected_indices, start=1):
        title, sentences = sections[index]
        body = " ".join(sentences).strip()[:MAX_CHARS_PER_DOCUMENT]
        blocks.append(f"Document {position}: {title}\n{body}")
    return (
        f"Question: {record['question']}\n\n"
        + "\n\n".join(blocks)
        + "\n\nReturn a JSON object with the single field answer."
    )


def extract_answer(output_text: str) -> str:
    """Parse a completed structured response and return its concise answer."""
    try:
        data = json.loads(output_text)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Model output is not valid JSON") from exc
    if not isinstance(data, dict) or set(data) != {"answer"}:
        raise ValueError("Model output must contain only the answer field")
    answer = data["answer"]
    if not isinstance(answer, str):
        raise ValueError("Answer must be a string")
    return " ".join(answer.strip().split())


def prompt_fingerprint(model: str, prompt: str) -> str:
    """Hash model, instructions, schema and prompt for safe cache reuse."""
    payload = json.dumps({
        "model": model,
        "prompt_version": PROMPT_VERSION,
        "instructions": INSTRUCTIONS,
        "format": response_text_format(),
        "prompt": prompt,
    }, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
