import json
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from configs.file_path import DATA_DIR, MANUAL_DIR, SPLIT_FILES

def sample_hotpotqa(input_file, output_csv):
    """固定抽样 20 题供人工核对，并在重跑时保留已有审核结论。"""
    print(f"正在加载数据: {input_file} ...")
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"总数据量: {len(data)} 条")

    # 设置固定随机种子
    random.seed(42)

    # 按候选文档数量分类
    normal_pool = []
    sparse_pool = []
    
    for item in data:
        # 适配你的数据格式：context 是一个字典，里面包含 title 列表
        context_dict = item.get("context", {})
        candidate_titles = context_dict.get("title", [])
        num_candidates = len(candidate_titles)
        
        if num_candidates < 10:
            sparse_pool.append(item)
        else:
            normal_pool.append(item)
            
    print(f"候选数 >= 10 的题目: {len(normal_pool)} 条")
    print(f"候选数 < 10 的题目: {len(sparse_pool)} 条")

    # 抽取 18 道普通题，2 道候选少于 10 的题
    sample_size_normal = min(18, len(normal_pool))
    sampled_normal = random.sample(normal_pool, sample_size_normal)
    
    sample_size_sparse = min(2, len(sparse_pool))
    sampled_sparse = random.sample(sparse_pool, sample_size_sparse)
    
    # 如果稀疏池不够2题，用普通题补齐到20题
    if len(sampled_sparse) < 2 and len(normal_pool) > sample_size_normal:
        extra_size = min(2 - len(sampled_sparse), len(normal_pool) - sample_size_normal)
        extra = random.sample(normal_pool, extra_size)
        sampled_sparse.extend(extra)

    sampled_data = sampled_normal + sampled_sparse
    random.shuffle(sampled_data) # 打乱顺序

    print(f"成功抽取 {len(sampled_data)} 道题目，开始解析...")

    # 准备导出数据
    rows = []
    
    for idx, item in enumerate(sampled_data):
        question = item.get("question", "")
        answer = item.get("answer", "")
        
        # 提取所有候选标题
        context_dict = item.get("context", {})
        candidate_titles = context_dict.get("title", [])
        candidate_sentences = context_dict.get("sentences", [])
        
        # 提取支持事实（适配你的平行列表格式）
        sf_dict = item.get("supporting_facts", {})
        sf_titles = sf_dict.get("title", [])
        sf_sent_ids = sf_dict.get("sent_id", [])
        
        # 将标题和句子索引 zip 起来，并去重，只保留前两个
        unique_sf = []
        seen_titles = set()
        for title, sent_idx in zip(sf_titles, sf_sent_ids):
            if title not in seen_titles:
                unique_sf.append((title, sent_idx))
                seen_titles.add(title)
            if len(unique_sf) == 2:
                break
                
        # 解析支持文档与支持句
        sf_texts = []
        title_in_candidates_list = []
        sentence_valid_list = []
        
        for title, sent_idx in unique_sf:
            # 1. 检查标题是否在候选中
            is_in_candidates = title in candidate_titles
            title_in_candidates_list.append("是" if is_in_candidates else "否")
            
            # 2. 检查句子编号是否有效，并提取对应句子
            sentence_text = "[无效: 候选文档中未找到该标题]"
            is_valid = False
            
            if is_in_candidates:
                # 找到对应的文档索引
                doc_idx = candidate_titles.index(title)
                sentences_list = candidate_sentences[doc_idx]
                
                # 检查句子索引是否越界
                if 0 <= sent_idx < len(sentences_list):
                    sentence_text = sentences_list[sent_idx]
                    is_valid = True
                else:
                    sentence_text = f"[无效: 句子索引 {sent_idx} 越界，该文档共 {len(sentences_list)} 句]"
            
            sentence_valid_list.append("是" if is_valid else "否")
            sf_texts.append(f"文档【{title}】 句{sent_idx}: {sentence_text}")
            
        # 格式化输出字段
        sf_detail = " | ".join(sf_texts) if sf_texts else "无支持事实标注"
        
        row = {
            "序号": idx + 1,
            "问题": question,
            "答案": answer,
            "候选数量": len(candidate_titles),
            "全部候选标题": ", ".join(candidate_titles),
            "两篇支持文档及支持句": sf_detail,
            
            # 留给人工打标的空列
            "审查1: 标题是否在候选中": " / ".join(title_in_candidates_list) if title_in_candidates_list else "无",
            "审查2: 句子编号是否有效": " / ".join(sentence_valid_list) if sentence_valid_list else "无",
            "审查3: 证据能否支持答案(人工填)": "" 
        }
        rows.append(row)

    # 导出为 CSV，使用 utf-8-sig 防止 Excel 打开中文乱码
    df = pd.DataFrame(rows)
    output_path = Path(output_csv)
    manual_column = "审查3: 证据能否支持答案(人工填)"
    if output_path.is_file():
        # 早期审核表使用 GBK；按问题文本对齐旧结论，避免重新生成时覆盖手填内容。
        previous = None
        for encoding in ("utf-8-sig", "gbk"):
            try:
                previous = pd.read_csv(output_path, encoding=encoding, dtype=str, keep_default_na=False)
                break
            except UnicodeDecodeError:
                continue
        if previous is not None and "问题" in previous.columns and manual_column in previous.columns:
            review_map = previous.drop_duplicates("问题", keep="last").set_index("问题")[manual_column]
            df[manual_column] = df["问题"].map(review_map).fillna("")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False, encoding='utf-8-sig')
    print(f"数据已成功导出至: {output_csv}")
    print("请用 Excel 打开，重点检查 '审查3' 并核对前两项自动检查结果。")

if __name__ == "__main__":
    INPUT_JSON = DATA_DIR / SPLIT_FILES["train"]
    OUTPUT_CSV = MANUAL_DIR / "reviews" / "hotpotqa_audit_sample_20.csv"
    
    try:
        sample_hotpotqa(INPUT_JSON, OUTPUT_CSV)
    except FileNotFoundError:
        print(f"错误: 找不到文件 {INPUT_JSON}。请确保路径正确。")
