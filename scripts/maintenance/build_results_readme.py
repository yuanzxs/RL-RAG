"""Describe every current result file in results/README.md.

Run this script after producing another answer run so the per-question cache
files and their question numbers appear in the inventory automatically.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from configs.file_path import RESULTS_DIR


SECTION_TITLES = {
    "bm25": "BM25 检索",
    "dense": "向量检索",
    "evidence": "证据扩展与规则停止",
    "environment": "环境检查",
    "dqn": "DQN 训练与诊断",
    "ppo": "PPO 训练",
    "analysis": "跨算法与消融分析",
    "retrieval_test": "留出集检索评测",
    "answering/prompt": "回答提示词检查",
    "answering/preflight": "回答实验预检",
    "answering/analysis": "答案指标与失败分析",
}

EXACT_DESCRIPTIONS = {
    "dense_misses_val_top3.csv": "验证集向量检索 Top-3 未完整命中支持文档的全部题目及排序位置。",
    "dense_misses_val_top3_sample10_seed42.csv": "从上一文件固定抽样的 10 道漏检题，含人工备注列。",
    "rule_stop_sweep_val.csv": "验证集检索分数停止阈值扫描及覆盖率、文档数。",
    "rule_stop_threshold_val.json": "根据验证集选定的规则停止阈值与预算参数。",
    "gate_val.json": "环境和三类基线的可复现性、奖励与预算检查结果。",
    "random_episodes_val.csv": "随机策略在验证题上的逐回合动作、奖励和取文档情况。",
    "state_schema.json": "固定状态特征字段、维度、归一化和标签隔离检查。",
    "env_trajectories_val_3.csv": "脚本导出的 3 条完整环境轨迹及逐步奖励，供人工核对。",
    "diagnostic_random.png": "DQN 验证集检索行为诊断图：证据效果与 token、停止原因、召回分布及动作频率。",
    "dqn_diagnosis.json": "DQN 试运行的奖励尺度、策略退化和配置诊断。",
    "dqn_pilot_full_val.csv": "DQN 试运行模型在完整验证集上的检索指标。",
    "dqn_formal_curves.csv": "三个 DQN 种子的各评测检查点指标，供画学习曲线。",
    "dqn_formal_full_val.csv": "三个 DQN 最终模型在 500 道验证题上的汇总指标。",
    "dqn_formal_learning_curve.png": "DQN 正式训练的验证集学习曲线图。",
    "ppo_formal_curves.csv": "三个 PPO 种子的各评测检查点指标，供画学习曲线。",
    "ppo_formal_full_val.csv": "三个 PPO 最终模型在 500 道验证题上的汇总指标。",
    "ppo_formal_learning_curve.png": "PPO 正式训练的验证集学习曲线图。",
    "ppo_no_expand_formal_curves.csv": "三个无证据扩展动作 PPO 种子的逐检查点验证指标。",
    "ppo_no_expand_formal_full_val.csv": "三个无证据扩展动作 PPO 最终模型在 500 道验证题上的指标。",
    "ppo_no_expand_formal_learning_curve.png": "无证据扩展动作 PPO 的验证回报与文档数学习曲线。",
    "dqn_ppo_paired_val.csv": "同种子 DQN 与 PPO 的验证集回报、覆盖率、预算配对比较。",
    "training_parity.json": "DQN/PPO 训练步数、状态特征和验证题集合一致性检查。",
    "cost_sweep_val.csv": "固定检索路径下重新计算不同强化学习成本系数的回报与覆盖率。",
    "quality_cost_val.png": "验证集证据质量与文档/token 预算的关系图。",
    "reward_sweep_val.png": "不同强化学习成本系数下的验证回报曲线图。",
    "bridge_comparison_val.csv": "验证题按 bridge/comparison 分组的策略覆盖率和预算。",
    "dqn_no_expansion_ablation_val.csv": "逐种子比较完整 DQN 与移除证据扩展动作的 DQN。",
    "ppo_no_expansion_ablation_val.csv": "逐种子比较完整 PPO 与移除证据扩展动作的 PPO。",
    "test_retrieval_summary.csv": "500 道留出题的策略级检索覆盖率、文档数与回报。",
    "test_retrieval_cases.csv": "500 道留出题的逐题证据选择、支持文档命中与预算。",
    "prompt_audit_val_20.csv": "20 道验证题的提示词长度、指纹和金标签隔离检查。",
    "prompt_examples.json": "三个提示词示例及 10 道试运行题的输入大小。",
    "answer_test_questions.csv": "尚未调用的测试样本逐题占位表；pending 不代表模型错误。",
    "answer_test_summary.csv": "尚未调用的测试样本分组占位汇总；EM/F1 为空。",
    "val_answer_summary.csv": "两次 10 题验证运行各自的整体及题型 EM/F1、实际 token、失败类型计数。",
    "val_answer_cases.csv": "20 条已调用验证回答的逐题答案、证据覆盖与错误归因。",
    "val_answer_failures.csv": "验证运行中 8 条 EM 未命中的回答，含 4 道不同题的证据核查。",
    "test_retrieval_review_20.csv": "固定 150 题测试样本中 20 道不同题的检索漏证据案例与答案字面匹配检查；尚无 API 回答。",
    "val_answer_quality.png": "两次验证运行的 EM/F1 图；样本仅 10 题，不能当正式测试结果。",
    "val_token_usage.png": "两次验证运行的实际 API 输入与输出 token 图。",
    "val_failure_types.png": "两次验证运行的检索漏证据与证据齐全但回答错误计数图。",
}


def describe(path: Path) -> str:
    """Return a specific Chinese description for one result file."""
    relative = path.relative_to(RESULTS_DIR)
    parts = relative.parts
    name = path.name
    if len(parts) >= 3 and parts[:2] == ("answering", "runs"):
        if "cache" in parts:
            with path.open(encoding="utf-8") as file:
                row = json.load(file)
            return (
                f"第 {row['dataset_index']} 题的单次响应缓存：原始输出、解析答案、证据编号、"
                f"状态 {row['status']} 和返回的 token 用量；不含 API 密钥或标准答案。"
            )
        run_descriptions = {
            "run_manifest.json": "该次运行的服务商、模型、提示词版本与固定题号；不含 API 密钥。",
            "preview_val_primary.csv": "10 道验证题的证据数量、请求指纹和缓存状态预览。",
            "val_primary_answers.csv": "10 道题的模型答案、响应状态和实际返回的 token 数。",
            "answer_val_questions.csv": "逐题预测与标准答案、EM/F1、题型及 token 用量。",
            "answer_val_summary.csv": "整体和 bridge/comparison 分组的 EM/F1 与 token 总数。",
        }
        if name in run_descriptions:
            return run_descriptions[name]
        match = re.fullmatch(r"(val|test)_(.+)_answers\.csv", name)
        if match:
            return f"{match.group(1)} 划分、{match.group(2)} 策略的已缓存回答、状态与实际 token 用量。"
        match = re.fullmatch(r"(?:preview|answer)_(val|test)_(.+)\.csv", name)
        if match:
            return f"{match.group(1)} 划分、{match.group(2)} 策略的该次运行表。"
    if name in EXACT_DESCRIPTIONS:
        return EXACT_DESCRIPTIONS[name]
    match = re.fullmatch(r"test_retrieval_review_(\d+)\.csv", name)
    if match:
        return f"固定测试样本中 {match.group(1)} 道不同题的检索漏证据人工检查表；不含 API 回答。"
    match = re.fullmatch(r"(val|test)_answer_(summary|cases|failures)\.csv", name)
    if match:
        kind = {"summary": "分组指标", "cases": "逐题评分与证据", "failures": "错误案例"}[match.group(2)]
        return f"{match.group(1)} 回答实验的{kind}表。"
    match = re.fullmatch(r"(val|test)_(answer_quality|token_usage|failure_types)\.png", name)
    if match:
        kind = {"answer_quality": "EM/F1", "token_usage": "实际 token 用量", "failure_types": "失败类型计数"}[match.group(2)]
        return f"{match.group(1)} 回答实验的{kind}图。"
    match = re.fullmatch(r"(bm25|dense)_baseline_(train|val|test)\.csv", name)
    if match:
        return f"{match.group(2)} 划分的 {match.group(1).upper()} Top-1/3/5 支持文档召回与完整命中指标。"
    match = re.fullmatch(r"evidence_policy_baselines_(train|val|test)\.csv", name)
    if match:
        return f"{match.group(1)} 划分的固定 BM25、证据扩展和阈值停止基线指标。"
    match = re.fullmatch(r"preview_test_(primary|secondary|bm25_top5|dense_top5)\.csv", name)
    if match:
        return f"150 道测试题的 {match.group(1)} 证据选择与请求预览；没有模型答案。"
    match = re.fullmatch(r"(dqn|ppo)_(?:no_expand_)?seed(\d+)_(\d+)steps_log\.csv", name)
    if match:
        ablation = "无扩展动作消融" if "no_expand" in name else "正式"
        return f"{ablation} {match.group(1).upper()} 训练：种子 {match.group(2)}、{match.group(3)} 步的验证日志。"
    if name == "dqn_no_expand_smoke_seed42_log.csv":
        return "无扩展动作 DQN 的短程冒烟训练日志。"
    if name == "dqn_pilot_seed42_log.csv":
        return "DQN 约 5000 步试运行的验证日志。"
    if name == "ppo_smoke_seed42_log.csv":
        return "PPO 接入后的短程冒烟训练日志。"
    raise ValueError(f"README 缺少文件说明：{relative.as_posix()}")


def section_key(path: Path) -> str:
    """Group each result by topic and each answer run by its run ID."""
    parts = path.relative_to(RESULTS_DIR).parts
    if parts[0] == "answering":
        return "/".join(parts[:3] if parts[1] == "runs" else parts[:2])
    return parts[0]


def run_summary(run_dir: Path) -> str:
    """Format a one-line comparison from one run manifest and score table."""
    with (run_dir / "run_manifest.json").open(encoding="utf-8") as file:
        manifest = json.load(file)
    summary_path = run_dir / f"answer_{manifest['split']}_summary.csv"
    if not summary_path.is_file():
        return f"模型：`{manifest['provider']}/{manifest['model']}`；尚未评分。"
    with summary_path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    overall = next((row for row in rows if row["question_type"] == "all"), None)
    if overall is None:
        return f"模型：`{manifest['provider']}/{manifest['model']}`；尚无整体评分。"
    em = f"{float(overall['answer_em']):.3f}" if overall["answer_em"] else "待完成"
    f1 = f"{float(overall['answer_f1']):.3f}" if overall["answer_f1"] else "待完成"
    return (
        f"模型：`{manifest['provider']}/{manifest['model']}`；"
        f"完成 {overall['completed_questions']}/{overall['expected_questions']} 题；"
        f"EM {em}，F1 {f1}；"
        f"输入 {overall['total_input_tokens']}、输出 {overall['total_output_tokens']} token。"
    )


def main() -> None:
    """Write a clickable inventory and fail if any file lacks a description."""
    files = sorted(
        path for path in RESULTS_DIR.rglob("*")
        if path.is_file() and path.name != "README.md"
    )
    groups: dict[str, list[Path]] = {}
    for path in files:
        describe(path)
        groups.setdefault(section_key(path), []).append(path)
    order = [
        "bm25", "dense", "evidence", "environment", "dqn", "ppo",
        "analysis", "retrieval_test", "answering/prompt", "answering/preflight", "answering/analysis",
        *sorted(key for key in groups if key.startswith("answering/runs/")),
    ]
    lines = [
        "# 结果文件说明", "",
        "本目录按任务组织结果。`train`、`val`、`test` 分别是固定的 4000/500/500 题划分。",
        "`analysis/cost_sweep_val.csv` 中的成本是强化学习的文档/token 惩罚，不是 API 美元费用。",
        "旧日程文档若写有 `results/tables/`，请以本清单中的新路径为准。",
        "已填写的人工核查表和课程过程资料见 [manual/](../manual/README.md)。",
        "`answering/preflight/` 是未调用测试题的预览或占位表；实际模型回答在 `answering/runs/`。",
        "每次回答运行使用独立 `run_id`，缓存 JSON 一题一个；运行后可用",
        "`.venv/Scripts/python.exe -B scripts/maintenance/build_results_readme.py` 更新本清单。", "",
    ]
    for key in order:
        if key not in groups:
            continue
        title = SECTION_TITLES.get(key, f"回答运行：{key.split('/')[-1]}")
        lines.extend([f"## {title}", ""])
        if key.startswith("answering/runs/"):
            lines.extend([run_summary(RESULTS_DIR / key), ""])
        lines.extend(["| 文件 | 内容 |", "| --- | --- |"])
        for path in groups[key]:
            relative = path.relative_to(RESULTS_DIR).as_posix()
            lines.append(f"| [{relative}](./{relative}) | {describe(path)} |")
        lines.append("")
    output = RESULTS_DIR / "README.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Documented {len(files)} result files in {output}")


if __name__ == "__main__":
    main()
