from pathlib import Path

# 统一的项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 数据路径配置
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
DATA_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
MANUAL_DIR = PROJECT_ROOT / "manual"
ANSWER_RUNS_DIR = RESULTS_DIR / "answering" / "runs"
MODEL_CACHE_DIR = PROJECT_ROOT / "models" / "hf_cache"

# 字典/常量
SPLIT_FILES = {
    "train": "train_4000_seed42.json",
    "val": "val_500_seed42.json",
    "test": "test_500_seed42.json",
}


def result_path(filename: str) -> Path:
    """Route a named result to its topic folder and create that folder."""
    if Path(filename).name != filename or not filename:
        raise ValueError("Result filename must not contain directory components")
    if filename.startswith("bm25_"):
        folder = "bm25"
    elif filename.startswith("dense_"):
        folder = "dense"
    elif filename.startswith(("evidence_policy_", "rule_stop_")):
        folder = "evidence"
    elif filename.startswith(("gate_", "random_episodes_", "state_schema", "env_trajectories_")):
        folder = "environment"
    elif filename.startswith((
        "dqn_ppo_paired_", "dqn_no_expansion_ablation_",
        "ppo_no_expansion_ablation_", "training_parity",
        "cost_sweep_", "quality_cost_", "reward_sweep_", "bridge_comparison_",
    )):
        folder = "analysis"
    elif filename.startswith("dqn_"):
        folder = "dqn"
    elif filename.startswith("ppo_"):
        folder = "ppo"
    elif filename.startswith("test_retrieval_review_"):
        folder = "answering/analysis"
    elif filename.startswith("test_retrieval_"):
        folder = "retrieval_test"
    elif filename.startswith("prompt_"):
        folder = "answering/prompt"
    elif filename.startswith(("answer_test_", "preview_test_")):
        folder = "answering/preflight"
    elif filename.startswith(("val_answer_", "test_answer_", "val_token_usage", "test_token_usage", "val_failure_types", "test_failure_types")):
        folder = "answering/analysis"
    else:
        raise ValueError(f"No results folder is assigned for {filename}")
    path = RESULTS_DIR / folder / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
