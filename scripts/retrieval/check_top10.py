import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from configs.file_path import DATA_DIR

FILE_PATH = DATA_DIR / "bm25_rankings_val.json"

def check_top_k(file_path, num_questions=10, top_k=5):
    if not os.path.exists(file_path):
        print("找不到文件:", file_path)
        return

    print("正在读取整个 JSON 文件，请稍候...")
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            # 一次性加载整个 JSON 文件
            data = json.load(f)
    except Exception as e:
        print("读取或解析 JSON 文件失败！错误信息:", str(e))
        return

    # 判断数据的顶层结构
    if isinstance(data, dict):
        # 如果是一个字典，尝试找到包含数据的列表（常见键名）
        if "data" in data:
            data = data["data"]
        elif "results" in data:
            data = data["results"]
        else:
            print("文件是一个字典，但没有找到 'data' 或 'results' 键。")
            print("字典包含的键有:", list(data.keys())[:10])
            return
    elif not isinstance(data, list):
        print("无法识别的 JSON 结构，既不是列表也不是字典。")
        return

    print("成功加载数据，共包含", len(data), "条记录。正在核对前", num_questions, "题...\n")

    for i, row in enumerate(data[:num_questions]):
        qid = row.get("id", "未知ID")
        n_candidates = row.get("n_candidates", 0)
        ranked_indices = row.get("ranked_indices", [])
        scores_by_index = row.get("scores_by_index", [])
        
        print("--------------------------------------------------")
        print("题目序号:", i+1)
        print("QID:", qid)
        print("总候选数:", n_candidates)
        
        if not ranked_indices:
            print("未找到排序结果！")
            continue

        for rank, original_idx in enumerate(ranked_indices[:top_k], 1):
            # 获取分数，并处理索引越界的情况
            if original_idx < len(scores_by_index):
                score = scores_by_index[original_idx]
                score_str = f"{score:.4f}" if isinstance(score, (int, float)) else str(score)
            else:
                score_str = "索引越界"
                
            print("  Top", rank)
            print("  原段落索引:", original_idx)
            print("  分数:", score_str)
        print("")

if __name__ == "__main__":
    check_top_k(FILE_PATH, num_questions=10, top_k=5)
