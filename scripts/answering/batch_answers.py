"""Run cached, capped answer experiments with one frozen prompt.

Dry run (no API call):
    .venv/Scripts/python.exe -B scripts/answering/batch_answers.py --run-id val_primary_run02 --split val --policy primary

Ten-question token-usage trial after configs/local_api_config.json is filled locally:
    .venv/Scripts/python.exe -B scripts/answering/batch_answers.py --run-id val_primary_run02 --split val --policy primary --execute

Full frozen test policy after reviewing the trial's actual token usage:
    .venv/Scripts/python.exe -B scripts/answering/batch_answers.py --run-id test_primary_run01 --split test --policy primary --max-new-requests 150 --execute

On the same 150 test IDs, use explicit PPO/DQN seed policy names to compare
every trained model. Primary/secondary remain aliases for validation-selected models.

Provider, API style, endpoint, model, decoding and key all come from
the ignored local config file. The key is never written to caches or logs.
The adapters support OpenAI Responses and OpenAI-compatible Chat Completions.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

import torch
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI, RateLimitError
from stable_baselines3 import DQN, PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from configs.file_path import ANSWER_RUNS_DIR, DATA_DIR, PROJECT_ROOT, SPLIT_FILES
from src.answering import (
    EXTRACTOR_VERSION, INSTRUCTIONS, PROMPT_VERSION,
    build_answer_prompt, extract_answer, prompt_fingerprint, response_text_format,
)
from src.rag_env import RagEvidenceEnv


LOCAL_API_CONFIG = PROJECT_ROOT / "configs" / "local_api_config.json"
SEED_POLICIES = {
    "ppo_seed42": ("ppo", 42),
    "ppo_seed413": ("ppo", 413),
    "ppo_seed1211": ("ppo", 1211),
    "dqn_seed42": ("dqn", 42),
    "dqn_seed413": ("dqn", 413),
    "dqn_seed1211": ("dqn", 1211),
}
POLICIES = (
    "primary", "secondary", *SEED_POLICIES, "bm25_top5", "dense_top5",
)


def read_json(path: Path):
    """Read frozen decisions or an existing completed response cache entry."""
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def load_api_config(path: Path = LOCAL_API_CONFIG, require_key: bool = False) -> dict:
    """Validate local provider settings without exposing its plaintext key."""
    if not path.is_file():
        raise RuntimeError(f"Create the local API configuration file: {path}")
    config = read_json(path)
    if not isinstance(config, dict):
        raise ValueError("Local API configuration must be a JSON object")
    if not isinstance(config.get("provider"), str) or not config["provider"].strip():
        raise ValueError("Set a provider label in the local API configuration")
    if config.get("api_style") not in ("responses", "chat_completions"):
        raise ValueError("api_style must be responses or chat_completions")
    endpoint = urlsplit(config.get("base_url", ""))
    if endpoint.scheme not in ("http", "https") or not endpoint.netloc or endpoint.username or endpoint.password or endpoint.query:
        raise ValueError("base_url must be a plain HTTP(S) API endpoint without credentials")
    if not isinstance(config.get("model"), str) or not config["model"].strip():
        raise ValueError("Set the model name in the local API configuration")
    if config.get("response_format") not in ("json_schema", "json_object", "none"):
        raise ValueError("response_format must be json_schema, json_object or none")
    if not isinstance(config.get("max_output_tokens"), int) or config["max_output_tokens"] < 1:
        raise ValueError("max_output_tokens must be a positive integer")
    if config.get("chat_max_tokens_parameter") not in ("max_tokens", "max_completion_tokens"):
        raise ValueError("chat_max_tokens_parameter must name a supported token parameter")
    if config.get("reasoning_effort") is not None and not isinstance(config["reasoning_effort"], str):
        raise ValueError("reasoning_effort must be a string or null")
    if config.get("temperature") is not None and not isinstance(config["temperature"], (float, int)):
        raise ValueError("temperature must be a number or null")
    if not isinstance(config.get("store"), bool):
        raise ValueError("store must be true or false")
    if config["api_style"] == "chat_completions" and config["store"]:
        raise ValueError("store=true is not supported by the generic chat adapter")
    if not isinstance(config.get("timeout_seconds"), (float, int)) or config["timeout_seconds"] <= 0:
        raise ValueError("timeout_seconds must be positive")
    if not isinstance(config.get("retry_attempts"), int) or not 1 <= config["retry_attempts"] <= 10:
        raise ValueError("retry_attempts must be an integer from 1 to 10")
    limits = config.get("limits")
    if not isinstance(limits, dict) or any(
        not isinstance(limits.get(name), int) or not 1 <= limits[name] <= maximum
        for name, maximum in (("validation_max_new_requests", 10), ("test_max_new_requests", 150))
    ):
        raise ValueError("Set request limits within the frozen 10/150 question samples")
    key = config.get("api_key")
    if not isinstance(key, str):
        raise ValueError("api_key must be a string (empty is allowed for local servers)")
    if require_key and not key.strip() and endpoint.hostname not in ("localhost", "127.0.0.1", "::1"):
        raise RuntimeError(f"Fill api_key in {path} before --execute")
    return config


def request_fingerprint(config: dict, prompt: str) -> str:
    """Hash prompt and all output-affecting API options, excluding the key."""
    fields = (
        "provider", "api_style", "base_url", "model", "response_format",
        "max_output_tokens", "chat_max_tokens_parameter", "reasoning_effort",
        "temperature", "store",
    )
    payload = {name: config[name] for name in fields}
    payload["prompt_fingerprint"] = prompt_fingerprint(config["model"], prompt)
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    """Write one cache item atomically so an interrupted run can resume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False, indent=2)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_run_manifest(run_dir: Path, split: str, runtime: dict, frozen: dict) -> Path:
    """Record nonsecret run settings and reject reuse with changed settings."""
    indices = frozen["validation_trial_indices_zero_based"] if split == "val" else frozen["test_indices_zero_based"]
    manifest = {
        "run_id": run_dir.name,
        "split": split,
        "provider": runtime["provider"],
        "api_style": runtime["api_style"],
        "api_host": urlsplit(runtime["base_url"]).hostname,
        "model": runtime["model"],
        "response_format": runtime["response_format"],
        "max_output_tokens": runtime["max_output_tokens"],
        "reasoning_effort": runtime["reasoning_effort"],
        "temperature": runtime["temperature"],
        "store": runtime["store"],
        "prompt_version": frozen["prompt_version"],
        "extractor_version": frozen["extractor_version"],
        "frozen_question_indices_zero_based": indices,
    }
    path = run_dir / "run_manifest.json"
    if path.is_file() and read_json(path) != manifest:
        raise ValueError(f"Run ID already belongs to different settings: {run_dir.name}")
    if not path.is_file():
        atomic_json(path, manifest)
    return path


def explicit_seed_spec(policy: str) -> dict:
    """Name one trained DQN/PPO model by algorithm and seed."""
    algorithm, seed = SEED_POLICIES[policy]
    training = read_json(PROJECT_ROOT / "configs" / "rl_train_config.json")
    if seed not in training["seeds"]:
        raise ValueError(f"{algorithm.upper()} seed is not in the training config: {seed}")
    return {
        "algorithm": algorithm, "seed": seed,
        "run_name": f"{algorithm}_seed{seed}_{training['steps_per_seed']}steps",
        "checkpoint": "final_model.zip",
    }


def model_selected_indices(
    spec: dict, indices: list[int], split: str = "val",
) -> dict[int, list[int]]:
    """Replay a saved policy on fixed IDs using observations without gold labels."""
    env = RagEvidenceEnv(split=split)
    training = read_json(PROJECT_ROOT / "configs" / "rl_train_config.json")
    model_dir = PROJECT_ROOT / "models" / "rl" / spec["run_name"]
    metadata = read_json(model_dir / "config.json")
    if (
        spec["checkpoint"] != "final_model.zip"
        or metadata["algorithm"] != spec["algorithm"]
        or metadata["seed"] != spec["seed"]
        or metadata["actual_timesteps"] != training["steps_per_seed"]
        or metadata["cost_lambda"] != training["cost_lambda"]
        or metadata["feature_fingerprint"] != training["feature_fingerprint"]
        or env.state_encoder.fingerprint() != training["feature_fingerprint"]
        or metadata.get("ablation", "none") != "none"
    ):
        raise ValueError(f"Saved policy differs from frozen training: {spec['run_name']}")
    model_class = DQN if spec["algorithm"] == "dqn" else PPO
    model = model_class.load(
        model_dir / spec["checkpoint"],
        device="cpu",
    )
    selected = {}
    for index in indices:
        observation, info = env.reset(options={"index": index})
        while True:
            action, _ = model.predict(observation, deterministic=True)
            observation, _, terminated, truncated, info = env.step(int(action))
            if truncated:
                raise AssertionError("Frozen retrieval was unexpectedly truncated")
            if terminated:
                selected[index] = info["selected_indices"]
                break
    return selected


def selections_for_split(split: str, policy: str, config: dict) -> list[tuple[int, dict, list[int]]]:
    """Pair frozen question IDs and label-free selected documents for one policy."""
    with (DATA_DIR / SPLIT_FILES[split]).open(encoding="utf-8") as file:
        records = json.load(file)
    indices = (
        config["validation_trial_indices_zero_based"] if split == "val"
        else config["test_indices_zero_based"]
    )
    if split == "test" and policy not in SEED_POLICIES:
        cache = read_json(DATA_DIR / "frozen_test_selections.json")
        if cache["split"] != "test" or len(cache["policies"][policy]) != len(records):
            raise ValueError("Frozen test selections are missing or unaligned")
        paths = {}
        for index in indices:
            item = cache["policies"][policy][index]
            if item["id"] != records[index]["id"]:
                raise ValueError("Test selection ID differs from frozen question")
            paths[index] = item["selected_indices"]
    elif policy in ("primary", "secondary", *SEED_POLICIES):
        if policy in SEED_POLICIES:
            spec = explicit_seed_spec(policy)
        elif policy == "primary":
            spec = config["primary_policy"]
        else:
            spec = config["secondary_policy"]
        paths = model_selected_indices(spec, indices, split)
    else:
        ranking_name = "bm25" if policy == "bm25_top5" else "dense"
        rankings = read_json(DATA_DIR / f"{ranking_name}_rankings_val.json")
        paths = {}
        for index in indices:
            if rankings[index]["id"] != records[index]["id"]:
                raise ValueError("Validation ranking ID differs from the question")
            paths[index] = rankings[index]["ranked_indices"][:5]
    return [(index, records[index], paths[index]) for index in indices]


def prepare_items(split: str, policy: str, frozen: dict, runtime: dict, limit: int | None, run_dir: Path) -> list[dict]:
    """Build prompts and cache keys with identical formatting across policies."""
    selected = selections_for_split(split, policy, frozen)
    if limit is not None:
        selected = selected[:limit]
    items = []
    for index, record, doc_indices in selected:
        prompt = build_answer_prompt(record, doc_indices)
        fingerprint = request_fingerprint(runtime, prompt)
        cache_path = run_dir / "cache" / split / policy / f"{fingerprint}.json"
        items.append({
            "dataset_index": index + 1,
            "question_id": record["id"],
            "selected_indices": doc_indices,
            "prompt": prompt,
            "prompt_fingerprint": prompt_fingerprint(runtime["model"], prompt),
            "request_fingerprint": fingerprint,
            "cache_path": cache_path,
            "prompt_utf8_bytes": len((INSTRUCTIONS + prompt).encode("utf-8")),
        })
    return items


def token_usage(response, config: dict) -> dict:
    """Normalize Responses or Chat Completions usage into one token schema."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return {"input_tokens": None, "cached_input_tokens": None, "output_tokens": None}
    if config["api_style"] == "responses":
        input_tokens = int(usage.input_tokens)
        output_tokens = int(usage.output_tokens)
        details = getattr(usage, "input_tokens_details", None)
    else:
        input_tokens = int(usage.prompt_tokens)
        output_tokens = int(usage.completion_tokens)
        details = getattr(usage, "prompt_tokens_details", None)
    cached = int(getattr(details, "cached_tokens", 0) or 0)
    if min(input_tokens, output_tokens, cached) < 0 or cached > input_tokens:
        raise ValueError("Response has inconsistent token usage")
    return {
        "input_tokens": input_tokens,
        "cached_input_tokens": cached,
        "output_tokens": output_tokens,
    }


def retryable(exc: Exception) -> bool:
    """Retry only transient network, timeout, rate limit and server failures."""
    return isinstance(exc, (APIConnectionError, APITimeoutError, RateLimitError)) or (
        isinstance(exc, APIStatusError) and (exc.status_code in (408, 409) or exc.status_code >= 500)
    )


def request_arguments(item: dict, config: dict) -> dict:
    """Build only parameters supported by the selected compatible API style."""
    style = config["api_style"]
    if style == "responses":
        arguments = {
            "model": config["model"],
            "input": item["prompt"],
            "instructions": INSTRUCTIONS,
            "max_output_tokens": config["max_output_tokens"],
            "store": config["store"],
        }
        if config["response_format"] == "json_schema":
            arguments["text"] = response_text_format()
        elif config["response_format"] == "json_object":
            arguments["text"] = {"format": {"type": "json_object"}}
        if config["reasoning_effort"] is not None:
            arguments["reasoning"] = {"effort": config["reasoning_effort"]}
    else:
        arguments = {
            "model": config["model"],
            "messages": [
                {"role": "system", "content": INSTRUCTIONS},
                {"role": "user", "content": item["prompt"]},
            ],
            config["chat_max_tokens_parameter"]: config["max_output_tokens"],
        }
        if config["response_format"] == "json_schema":
            schema = response_text_format()["format"]
            arguments["response_format"] = {
                "type": "json_schema",
                "json_schema": {key: value for key, value in schema.items() if key != "type"},
            }
        elif config["response_format"] == "json_object":
            arguments["response_format"] = {"type": "json_object"}
        if config["reasoning_effort"] is not None:
            arguments["reasoning_effort"] = config["reasoning_effort"]
    if config["temperature"] is not None:
        arguments["temperature"] = config["temperature"]
    return arguments


def call_answer(client: OpenAI, item: dict, config: dict):
    """Call the chosen endpoint with retries for transient service failures."""
    arguments = request_arguments(item, config)
    create = client.responses.create if config["api_style"] == "responses" else client.chat.completions.create
    for attempt in range(config["retry_attempts"]):
        try:
            return create(**arguments)
        except Exception as exc:
            if attempt + 1 == config["retry_attempts"] or not retryable(exc):
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("Retry loop unexpectedly ended")


def response_output(response, config: dict) -> tuple[str, str]:
    """Extract text and completion status from either response protocol."""
    if config["api_style"] == "responses":
        return response.output_text or "", response.status
    if not response.choices:
        raise ValueError("Chat completion returned no choices")
    choice = response.choices[0]
    raw = choice.message.content or ""
    if not isinstance(raw, str):
        raise ValueError("Chat completion content is not plain text")
    reason = choice.finish_reason
    return raw, "completed" if reason in ("stop", "eos", "end_turn") else f"incomplete_{reason or 'unknown'}"


def cache_response(item: dict, response, config: dict) -> dict:
    """Store response text, parsed answer and actual usage without gold labels."""
    usage = token_usage(response, config)
    raw, status = response_output(response, config)
    try:
        answer = extract_answer(raw) if status == "completed" else ""
    except ValueError:
        status = "parse_error"
        answer = ""
    result = {
        "question_id": item["question_id"],
        "dataset_index": item["dataset_index"],
        "selected_indices": item["selected_indices"],
        "provider": config["provider"],
        "api_style": config["api_style"],
        "model": config["model"],
        "prompt_version": PROMPT_VERSION,
        "extractor_version": EXTRACTOR_VERSION,
        "prompt_fingerprint": item["prompt_fingerprint"],
        "request_fingerprint": item["request_fingerprint"],
        "status": status,
        "answer": answer,
        "raw_output_text": raw,
        "response_id": response.id,
        **usage,
    }
    atomic_json(item["cache_path"], result)
    return result


def cached_result(item: dict, config: dict) -> dict | None:
    """Reuse only a matching prompt, model, question and completed cache item."""
    path = item["cache_path"]
    if not path.is_file():
        return None
    result = read_json(path)
    if (
        result.get("question_id") != item["question_id"]
        or result.get("selected_indices") != item["selected_indices"]
        or result.get("provider") != config["provider"]
        or result.get("api_style") != config["api_style"]
        or result.get("model") != config["model"]
        or result.get("prompt_fingerprint") != item["prompt_fingerprint"]
        or result.get("request_fingerprint") != item["request_fingerprint"]
    ):
        raise ValueError(f"Response cache metadata differs from current input: {path}")
    return result


def write_preview(items: list[dict], results: dict, split: str, policy: str, config: dict, run_dir: Path) -> Path:
    """List frozen pending requests without exposing prompts or the key."""
    rows = []
    for item in items:
        cached = results.get(item["request_fingerprint"])
        rows.append({
            "dataset_index": item["dataset_index"],
            "question_id": item["question_id"],
            "provider": config["provider"],
            "api_style": config["api_style"],
            "model": config["model"],
            "selected_docs": len(item["selected_indices"]),
            "prompt_fingerprint": item["prompt_fingerprint"],
            "request_fingerprint": item["request_fingerprint"],
            "prompt_utf8_bytes": item["prompt_utf8_bytes"],
            "cached_status": "" if cached is None else cached["status"],
        })
    path = run_dir / f"preview_{split}_{policy}.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_summary(items: list[dict], results: dict, split: str, policy: str, run_dir: Path) -> Path:
    """Save cached answers and returned token counts for EM/F1 evaluation."""
    rows = []
    for item in items:
        result = results.get(item["request_fingerprint"])
        if result is None:
            continue
        rows.append({
            "dataset_index": item["dataset_index"],
            "question_id": item["question_id"],
            "policy": policy,
            "provider": result["provider"],
            "api_style": result["api_style"],
            "model": result["model"],
            "status": result["status"],
            "answer": result["answer"],
            "input_tokens": result["input_tokens"],
            "cached_input_tokens": result["cached_input_tokens"],
            "output_tokens": result["output_tokens"],
            "prompt_fingerprint": item["prompt_fingerprint"],
            "request_fingerprint": item["request_fingerprint"],
        })
    path = run_dir / f"{split}_{policy}_answers.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return path


def main() -> None:
    """Dry-run by default; execute within frozen per-run request limits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--policy", choices=POLICIES, default="primary")
    parser.add_argument("--run-id", required=True, help="Folder name for this independent answer run")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--max-new-requests", type=int, default=10)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.run_id):
        parser.error("--run-id must use letters, digits, underscore or hyphen")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.max_new_requests < 1:
        parser.error("--max-new-requests must be positive")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    frozen = read_json(PROJECT_ROOT / "configs" / "frozen_answer_config.json")
    if (
        frozen["prompt_version"] != PROMPT_VERSION
        or frozen["extractor_version"] != EXTRACTOR_VERSION
        or frozen["prompt_spec_fingerprint"] != prompt_fingerprint("__prompt_spec__", "")
        or frozen["never_send_answer_or_support_labels"] is not True
    ):
        raise ValueError("The answer prompt or extraction config is no longer frozen")
    runtime = load_api_config(require_key=args.execute)
    limits = runtime["limits"]
    request_cap = limits["validation_max_new_requests"] if args.split == "val" else limits["test_max_new_requests"]
    if args.max_new_requests > request_cap:
        parser.error(f"--max-new-requests exceeds the local {args.split} limit of {request_cap}")
    run_dir = ANSWER_RUNS_DIR / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    write_run_manifest(run_dir, args.split, runtime, frozen)
    items = prepare_items(args.split, args.policy, frozen, runtime, args.limit, run_dir)
    results = {
        item["request_fingerprint"]: cached
        for item in items
        if (cached := cached_result(item, runtime)) is not None
    }
    preview_path = write_preview(items, results, args.split, args.policy, runtime, run_dir)
    pending = [item for item in items if item["request_fingerprint"] not in results]
    print(
        f"{args.split}/{args.policy} with {runtime['provider']}/{runtime['model']}: "
        f"{len(items)} frozen questions, "
        f"{len(results)} cached, {len(pending)} pending"
    )
    print(f"Preview: {preview_path}")
    if not args.execute:
        print("Dry run only; fill configs/local_api_config.json with a new key before --execute")
        return
    try:
        client = OpenAI(
            api_key=runtime["api_key"].strip() or "local-no-key",
            base_url=runtime["base_url"],
            max_retries=0,
            timeout=runtime["timeout_seconds"],
        )
    except Exception as exc:
        print(f"API client setup failed: {type(exc).__name__}", file=sys.stderr)
        raise SystemExit(1) from None
    new_count = 0
    try:
        for item in pending:
            if new_count >= args.max_new_requests:
                break
            try:
                response = call_answer(client, item, runtime)
                result = cache_response(item, response, runtime)
            except APIStatusError as exc:
                print(f"API request failed: HTTP {exc.status_code} ({type(exc).__name__})", file=sys.stderr)
                raise SystemExit(1) from None
            except Exception as exc:
                print(f"API request failed: {type(exc).__name__}", file=sys.stderr)
                raise SystemExit(1) from None
            results[item["request_fingerprint"]] = result
            new_count += 1
            print(
                f"{new_count}/{args.max_new_requests} new: question {item['dataset_index']} "
                f"status={result['status']} input={result['input_tokens']} "
                f"output={result['output_tokens']}",
                flush=True,
            )
    finally:
        summary_path = write_summary(items, results, args.split, args.policy, run_dir)
        print(f"Answer summary: {summary_path}")


if __name__ == "__main__":
    main()
