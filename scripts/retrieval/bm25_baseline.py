"""用BM25对每个问题的候选段落进行排序，并评估固定的Top-k。

可从任意工作目录运行：
python scripts/retrieval/bm25_baseline.py --split val

排名缓存中不包含答案或支撑事实标签，因此它可以用作后续强化学习环境的输入。
"""

from __future__ import annotations
import argparse
import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from configs.file_path import DATA_DIR, SPLIT_FILES, result_path

TOKEN_PATTERN = re.compile(r"\b\w+\b", flags=re.UNICODE)

# 字母转小写，再用预编译正则切出所有"词"
def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.casefold())

# 抽取候选段落
def get_paragraphs(record: dict) -> list[tuple[str, str]]:
    context = record["context"]
    if isinstance(context, dict):
        titles = context["title"]
        sentence_groups = context["sentences"]
        if len(titles) != len(sentence_groups):
            raise ValueError(f"Mismatched context lengths for {record.get('id')}")
        pairs = zip(titles, sentence_groups)
    else:
        pairs = context

    paragraphs = []
    for title, sentences in pairs:
        paragraphs.append((title, f"{title} {' '.join(sentences)}"))
    if not paragraphs:
        raise ValueError(f"No candidate paragraphs for {record.get('id')}")
    return paragraphs

# 提取金标准支撑文档标题
def get_gold_titles(record: dict) -> set[str]:
    facts = record["supporting_facts"]
    if isinstance(facts, dict):
        return set(facts["title"])
    return {title for title, _ in facts}

# BM25 打分
def bm25_scores(
    query: str, documents: list[str], k1: float = 1.5, b: float = 0.75
) -> list[float]:
    """Compute BM25 Okapi scores within one question's candidate pool."""
    # 预处理：分词、词频、长度
    tokenized    = [tokenize(document) for document in documents]   # 每篇文档的词列表
    term_counts  = [Counter(tokens) for tokens in tokenized]        # 每篇文档的词频 Counter，TF
    lengths      = [len(tokens) for tokens in tokenized]            # 每篇文档的长度
    n_docs       = len(documents)                                   # 文档数 N
    avg_length   = max(sum(lengths) / n_docs, 1.0)                  # 平均长度 avgdl（防 0）
    doc_frequency = Counter(term for counts in term_counts for term in counts) # DF（包含该词的文档数）

    # 计算分数
    scores = [0.0] * n_docs
    for term in dict.fromkeys(tokenize(query)):
        df = doc_frequency[term]
        if df == 0:     # 该词不在任何候选文档里，贡献为 0
            continue
        idf = math.log1p((n_docs - df + 0.5) / (df + 0.5))
        for index, counts in enumerate(term_counts):
            frequency = counts[term]
            if frequency == 0:
                continue
            length_factor = k1 * (1 - b + b * lengths[index] / avg_length)
            scores[index] += idf * frequency * (k1 + 1) / (
                frequency + length_factor
            )
    return scores

# 评估函数
# 遍历所有问题，对每个问题用 BM25 排序候选段落，计算固定 Top-k 的检索指标，返回排序缓存和指标表两份结果。
def evaluate(records: list[dict], ks: list[int]) -> tuple[list[dict], list[dict]]:
    # records（问题列表）、ks（要评估的 k 值，如 [1,3,5]）
    rankings = []
    totals = {
        k: {"recall": 0.0, "complete": 0, "selected_docs": 0} for k in ks
    }

    for record in records:
        paragraphs = get_paragraphs(record)
        titles = [title for title, _ in paragraphs]
        scores = bm25_scores(record["question"], [text for _, text in paragraphs])
        ranked_indices = sorted(range(len(paragraphs)), key=lambda i: (-scores[i], i))
        gold_titles = get_gold_titles(record)
        if not gold_titles:
            raise ValueError(f"No supporting documents for {record.get('id')}")

        # 写入 ranking 缓存（刻意无标签）
        # 这里只存排序和分数，不存 gold_titles。因为这份缓存是后续强化学习环境的输入，如果混入答案/支撑事实，RL 智能体可能"偷看"标签导致评估失真（标签泄漏）。
        rankings.append(
            {
                "id": record.get("id", record.get("_id")),
                "n_candidates": len(paragraphs),
                "ranked_indices": ranked_indices,
                "scores_by_index": scores,
            }
        )

        # 计算指标
        for k in ks:
            selected_indices = ranked_indices[:k] # 取 Top-k
            selected_titles = {titles[i] for i in selected_indices} # 映射到标题集合
            totals[k]["recall"] += len(selected_titles & gold_titles) / len(gold_titles)    # 每个问题的 recall 比例之和
            totals[k]["complete"] += gold_titles.issubset(selected_titles)  # 全命中的问题数之和，完全覆盖则计数 +1（严格命中）
            totals[k]["selected_docs"] += len(selected_indices) # 选中的文档数之和

    n_questions = len(records) # 问题数
    metrics = [
        {
            "k": k,
            "questions": n_questions,
            "mean_support_recall": totals[k]["recall"] / n_questions,   # 平均召回率
            "complete_hit_rate": totals[k]["complete"] / n_questions,   # 完全命中率
            "mean_selected_docs": totals[k]["selected_docs"] / n_questions, # 平均实际选中文档数
        }
        for k in ks
    ]
    return rankings, metrics


def main() -> None:
    # 命令行参数解析
    parser = argparse.ArgumentParser(description=__doc__) # 创建一个参数解析器对象
    parser.add_argument("--split", choices=SPLIT_FILES, default="val") # 定义一个可选参数 --split，只能从SPLIT_FILES集合里选，不传时默认用 "val"
    parser.add_argument("--ks", nargs="+", type=int, default=[1, 3, 5]) # 定义 --ks，用来接收多个整数（评估时用到的 k 值列表），不传时默认 [1, 3, 5]
    args = parser.parse_args() # 真正解析 sys.argv（命令行参数），返回一个 Namespace 对象
    ks = sorted(set(args.ks))
    if any(k < 1 for k in ks):
        parser.error("all k values must be positive")

    # 输入
    input_path = DATA_DIR / SPLIT_FILES[args.split]
    if not input_path.is_file():
        parser.error(f"split file not found: {input_path}")
    with input_path.open(encoding="utf-8") as file:
        records = json.load(file)
    if not records:
        parser.error(f"split file is empty: {input_path}")

    # 写 ranking 缓存
    rankings, metrics = evaluate(records, ks)
    ranking_path = DATA_DIR / f"bm25_rankings_{args.split}.json"
    ranking_path.parent.mkdir(parents=True, exist_ok=True)
    with ranking_path.open("w", encoding="utf-8") as file:
        json.dump(rankings, file, ensure_ascii=False, indent=2)

    # 写指标表
    metrics_path = result_path(f"bm25_baseline_{args.split}.csv")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)

    # 打印汇总
    print(f"Input: {input_path} ({len(records)} questions)")
    print("k  support_recall  complete_hit  mean_docs")
    for row in metrics:
        print(
            f"{row['k']:<2} {row['mean_support_recall']:.4f}"
            f"          {row['complete_hit_rate']:.4f}"
            f"        {row['mean_selected_docs']:.3f}"
        )
    print(f"Rankings: {ranking_path}")
    print(f"Metrics:  {metrics_path}")


if __name__ == "__main__":
    main()
