"""编码HotpotQA候选、缓存嵌入，并评估稠密Top-k。

从项目根目录运行：
python scripts/retrieval/dense_baseline.py --split val

排名JSON和嵌入NPZ不包含任何答案或支持标签。
"""
# 会对问题和候选段落做向量编码、缓存向量、按余弦相似度排序，并输出 Top-1/3/5 指标。
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from configs.file_path import DATA_DIR, MODEL_CACHE_DIR, SPLIT_FILES, result_path

DEFAULT_MODEL = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"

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

    paragraphs = [
        (title, f"{title} {' '.join(sentences)}")
        for title, sentences in pairs
    ]
    if not paragraphs:
        raise ValueError(f"No candidate paragraphs for {record.get('id')}")
    return paragraphs

# 提取真正能够支持回答问题的文档标题，作为检索评价的标准答案（Ground Truth）
def get_gold_titles(record: dict) -> set[str]:
    facts = record["supporting_facts"]
    if isinstance(facts, dict):
        return set(facts["title"])
    return {title for title, _ in facts}

# 在get_paragraphs基础上，进行数据预处理
def prepare_inputs(records: list[dict]) -> tuple[list[str], list[str], np.ndarray, list[str]]:
    questions = []  # 保存所有问题
    documents = []  # 保存所有候选文档的文本
    offsets = [0]   # 记录每个问题对应的文档索引范围
    ids = []        # 保存每个问题的唯一标识符
    for record in records:
        record_id = record.get("id", record.get("_id"))
        if record_id is None:
            raise ValueError("A question is missing its id")
        paragraphs = get_paragraphs(record)  # 结构(title, text)
        ids.append(record_id)
        questions.append(record["question"])
        documents.extend(text for _, text in paragraphs)
        offsets.append(len(documents))  # 记录文档偏移量
    return questions, documents, np.asarray(offsets, dtype=np.int64), ids

# 生成唯一数字指纹（Fingerprint），用于判断之前保存的缓存是否仍然有效
def input_fingerprint(
    questions: list[str], documents: list[str], offsets: np.ndarray, ids: list[str]
) -> str:
        # 创建哈希对象
    digest = hashlib.sha256()
    for index in range(len(questions)):

        # 获取当前问题的信息
        record_id = ids[index]
        question = questions[index]
        # 获取文档的起始和结束位置
        start = offsets[index]
        end = offsets[index + 1]
        # 获取当前问题对应的候选文档
        candidate_docs = documents[start:end]
        # 构建嵌套列表
        item = [record_id, question, candidate_docs]
        # 转换为JSON字符串
        json_text = json.dumps(
            item,
            ensure_ascii=False,
            separators=(",", ":")
        )
        # 转换为字节数据
        byte_data = json_text.encode("utf-8")
        # 更新哈希状态
        digest.update(byte_data)

    # 返回最终指纹
    return digest.hexdigest()

# 加载缓存
def load_cache(
    path: Path,
    model_name: str,
    fingerprint: str,
    offsets: np.ndarray,
    ids: list[str],
) -> tuple[np.ndarray, np.ndarray] | None:
    if not path.is_file(): # 判断缓存文件是否存在
        return None
    try:
        with np.load(path, allow_pickle=False) as data: # 读取缓存
            if str(data["model_name"]) != model_name:           # 模型不同
                return None 
            if str(data["input_fingerprint"]) != fingerprint:   # 缓存无效
                return None
            if data["ids"].tolist() != ids:                     # 问题 id 不同
                return None
            if not np.array_equal(data["offsets"], offsets):    # 检查 offsets
                return None
            # 检查全部通过，读取 Embedding 矩阵
            questions = data["question_embeddings"]
            documents = data["document_embeddings"]
            if (
                questions.ndim != 2                         # 矩阵维度
                or documents.ndim != 2                      # 文档向量维度
                or questions.shape[0] != len(ids)           
                or documents.shape[0] != offsets[-1]
                or questions.shape[1] != documents.shape[1]
            ):                                                  # 检查矩阵形状
                return None
            return questions, documents # 返回有效缓存
    except (OSError, KeyError, ValueError, EOFError, BadZipFile):   # 异常处理
        return None

# 模型加载、文本向量化和缓存保存
def encode_and_cache(
    questions: list[str],
    documents: list[str],
    offsets: np.ndarray,
    ids: list[str],
    model_name: str,
    fingerprint: str,
    cache_path: Path,
    batch_size: int,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    # 配置模型缓存目录
    MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)  # 创建模型缓存目录   
    os.environ.setdefault("HF_HOME", str(MODEL_CACHE_DIR))  # 设置环境变量，配置 Hugging Face 的本地数据及缓存目录
    os.environ.setdefault("HF_XET_CACHE", str(MODEL_CACHE_DIR / "xet")) # 配置 Hugging Face Xet 文件传输机制的缓存目录
    # 导入 SentenceTransformer
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        # 判断 Python 版本
        version_hint = (
            "sentence-transformers==3.4.1" if sys.version_info < (3, 10)
            else "sentence-transformers"
        )
        raise SystemExit(
            f"Missing sentence-transformers. Install with: python -m pip install {version_hint}"
        ) from exc
    # 加载 Embedding 模型
    model = SentenceTransformer(
        model_name,
        cache_folder=str(MODEL_CACHE_DIR),
        device=None if device == "auto" else device,
    )
    # 配置编码器以及编码参数
    query_encoder = getattr(model, "encode_query", model.encode)        # 配置问题编码器
    document_encoder = getattr(model, "encode_document", model.encode)  # 配置文档编码器
    # 设置编码参数
    encode_options = {
        "batch_size": batch_size,           # 批次大小
        "convert_to_numpy": True,           # 要求模型返回 NumPy 数组
        "normalize_embeddings": True,       # 对每个 Embedding 向量进行 L2 归一化
        "show_progress_bar": True,          # 在编码过程中显示进度条
    } 
    # 计算 Embedding
    print(f"Encoding {len(questions)} questions with {model_name}...")
    question_embeddings = np.asarray(
        query_encoder(questions, **encode_options), dtype=np.float32
    )
    print(f"Encoding {len(documents)} candidate paragraphs...")
    document_embeddings = np.asarray(
        document_encoder(documents, **encode_options), dtype=np.float32
    )
    # 检查向量矩阵
    if (
        question_embeddings.ndim != 2
        or document_embeddings.ndim != 2
        or question_embeddings.shape[1] != document_embeddings.shape[1]
    ):
        raise ValueError("Encoder returned incompatible embedding shapes")
    # 创建缓存文件路径
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = cache_path.with_name(f"{cache_path.stem}.{os.getpid()}.tmp.npz") # 写入临时缓存
    # 保存 Embedding 缓存
    try:
        np.savez_compressed(
            temp_path,
            model_name=np.asarray(model_name),
            input_fingerprint=np.asarray(fingerprint),
            ids=np.asarray(ids, dtype=np.str_),
            offsets=offsets,
            question_embeddings=question_embeddings,
            document_embeddings=document_embeddings,
        )
        temp_path.replace(cache_path)   # 临时缓存文件替换正式缓存文件
    finally:
        temp_path.unlink(missing_ok=True) # 清理临时文件
    print(f"Embeddings cached at {cache_path}") 
    return question_embeddings, document_embeddings

# 检索排序与性能评估
def evaluate(
    records: list[dict],
    offsets: np.ndarray,
    question_embeddings: np.ndarray,
    document_embeddings: np.ndarray,
    ks: list[int],
) -> tuple[list[dict], list[dict]]:
    rankings = []   # 保存每个问题的详细检索排序结果。
    totals = {
        k: {"recall": 0.0, "complete": 0, "selected_docs": 0} for k in ks
    }
    # 遍历问答样本
    for row, record in enumerate(records):
        # 提取候选文档
        start, end = int(offsets[row]), int(offsets[row + 1])
        # 计算问题与文档的余弦相似度
        # @ 表示矩阵乘法
        scores = (document_embeddings[start:end] @ question_embeddings[row]).tolist()
        # 根据相似度进行排序
        ranked_indices = sorted(range(end - start), key=lambda i: (-scores[i], i))
        # 获取候选文档标题与标准答案
        titles = [title for title, _ in get_paragraphs(record)]
        gold_titles = get_gold_titles(record)
        if not gold_titles:
            raise ValueError(f"No supporting documents for {record.get('id')}")

        # 保存排序结果
        rankings.append(
            {
                "id": record.get("id", record.get("_id")),
                "n_candidates": len(titles),
                "ranked_indices": ranked_indices,
                "scores_by_index": scores,
            }
        )
        # 评价——计算不同 K 值下的检索效果
        for k in ks:
            selected_indices = ranked_indices[:k]   # 选取 Top-K 文档
            selected_titles = {titles[i] for i in selected_indices} # 将文档索引转换为文档标题
            totals[k]["recall"] += len(selected_titles & gold_titles) / len(gold_titles)# 计算 Support Recall（支持文档召回率）
            totals[k]["complete"] += gold_titles.issubset(selected_titles)              # 计算 Complete Hit（完整命中）
            totals[k]["selected_docs"] += len(selected_indices)                         # 统计实际选取的文档数量

    n_questions = len(records)
    # 计算整个数据集的平均指标
    metrics = [
        {
            "k": k,
            "questions": n_questions,
            "mean_support_recall": totals[k]["recall"] / n_questions,
            "complete_hit_rate": totals[k]["complete"] / n_questions,
            "mean_selected_docs": totals[k]["selected_docs"] / n_questions,
        }
        for k in ks
    ]
    return rankings, metrics


def main() -> None:
    # 解析命令行参数
    parser = argparse.ArgumentParser(description=__doc__)               
    parser.add_argument("--split", choices=SPLIT_FILES, default="val")  # 数据集划分
    parser.add_argument("--model", default=DEFAULT_MODEL)               # Embedding 模型
    parser.add_argument("--batch-size", type=int, default=64)           # Batch Size
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")  # 计算设备
    parser.add_argument("--ks", nargs="+", type=int, default=[1, 3, 5]) # Top-K
    parser.add_argument("--force", action="store_true", help="re-encode despite cache") # 强制重新编码
    args = parser.parse_args()  # 将命令行传入的参数解析为一个 Namespace 对象
    ks = sorted(set(args.ks))
    if args.batch_size < 1 or any(k < 1 for k in ks):
        parser.error("batch size and all k values must be positive")
    
    # 读取数据集
    input_path = DATA_DIR / SPLIT_FILES[args.split]
    if not input_path.is_file():
        parser.error(f"split file not found: {input_path}")
    with input_path.open(encoding="utf-8") as file:
        records = json.load(file)
    if not records:
        parser.error(f"split file is empty: {input_path}")

    # 数据预处理和生成指纹
    questions, documents, offsets, ids = prepare_inputs(records)
    fingerprint = input_fingerprint(questions, documents, offsets, ids)
    # 检查缓存，决定是否重新计算 Embedding
    cache_path = DATA_DIR / f"dense_embeddings_{args.split}.npz"
    # 判断是否强制重新计算
    embeddings = None if args.force else load_cache(
        cache_path, args.model, fingerprint, offsets, ids
    )
    if embeddings is None:  # 缓存无效时重新计算
        embeddings = encode_and_cache(
            questions, documents, offsets, ids, args.model, fingerprint,
            cache_path, args.batch_size, args.device,
        )
    else:
        print(f"Using cached embeddings: {cache_path}")
    question_embeddings, document_embeddings = embeddings

    # 检索效果评价
    rankings, metrics = evaluate(
        records, offsets, question_embeddings, document_embeddings, ks
    )
    # 保存详细检索结果 JSON
    ranking_path = DATA_DIR / f"dense_rankings_{args.split}.json"
    with ranking_path.open("w", encoding="utf-8") as file:
        json.dump(rankings, file, ensure_ascii=False, indent=2)
    # 保存评价指标 CSV
    metrics_path = result_path(f"dense_baseline_{args.split}.csv")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    
    # 在终端打印实验结果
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
    # 数据读取 → 数据预处理 → 缓存管理 → 模型推理 → 相似度计算 → 文档排序 → 性能评价 → 结果保存
