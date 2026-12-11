import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from configs.file_path import DATA_DIR, RAW_DATA_DIR, SPLIT_FILES
# 数据集划分
# 路径与参数配置
RAW_TRAIN_PATH = RAW_DATA_DIR / "hotpot_train_v1.1.json"
RAW_DEV_PATH = RAW_DATA_DIR / "hotpot_dev_distractor_v1.json"

# 新的划分参数
SEED = 42
TRAIN_SIZE = 4000
VAL_SIZE = 500
TEST_SIZE = 500


def main():
    # 自动创建文件夹
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("正在读取原始数据 (文件较大，请稍候)...")
    official_train = []
    with open(RAW_TRAIN_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip(): # 跳过空行
                official_train.append(json.loads(line))

    official_dev = []
    with open(RAW_DEV_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                official_dev.append(json.loads(line))

    # 固定随机种子并抽样 (4000/500/500)
    random.seed(SEED)
    print(f"开始抽样 (Random Seed = {SEED})...")

    # (1) 从 Train 中打乱，抽 4500 条 (4000 训练 + 500 验证)
    random.shuffle(official_train)
    train_split = official_train[:TRAIN_SIZE]
    val_split = official_train[TRAIN_SIZE:TRAIN_SIZE + VAL_SIZE]

    # (2) 从 Dev 中打乱，抽 500 条做最终测试
    random.shuffle(official_dev)
    test_split = official_dev[:TEST_SIZE]

    # 4. 保存结果
    proc_train_path = DATA_DIR / SPLIT_FILES["train"]
    proc_val_path = DATA_DIR / SPLIT_FILES["val"]
    proc_test_path = DATA_DIR / SPLIT_FILES["test"]

    print("正在保存划分后的数据...")
    with open(proc_train_path, 'w', encoding='utf-8') as f:
        json.dump(train_split, f, ensure_ascii=False, indent=2)

    with open(proc_val_path, 'w', encoding='utf-8') as f:
        json.dump(val_split, f, ensure_ascii=False, indent=2)

    with open(proc_test_path, 'w', encoding='utf-8') as f:
        json.dump(test_split, f, ensure_ascii=False, indent=2)

    # 打印确认与简单分布检查
    print("数据处理完成")
    print(f" - 训练集 (Train): {len(train_split)} 条 -> {proc_train_path}")
    print(f" - 验证集 (Val):   {len(val_split)} 条 -> {proc_val_path}")
    print(f" - 测试集 (Test):  {len(test_split)} 条 -> {proc_test_path}")

    # 简单检查一下答案类型的分布 (观察 yes/no 的比例，方便后续评估)
    def check_distribution(data, name):
        types = {}
        for item in data:
            ans = item['answer'].lower()
            if ans == 'yes':
                types['yes'] = types.get('yes', 0) + 1
            elif ans == 'no':
                types['no'] = types.get('no', 0) + 1
            else:
                types['span'] = types.get('span', 0) + 1
        print(f"[{name}] 答案分布: {types}")

    print("\n=== 答案类型分布检查 ===")
    check_distribution(train_split, "Train")
    check_distribution(val_split, "Val")
    check_distribution(test_split, "Test")

if __name__ == "__main__":
    main()
