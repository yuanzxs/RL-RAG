import sys
from pathlib import Path
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from configs.file_path import RAW_DATA_DIR


def main():
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("正在通过 Hugging Face 下载 HotpotQA")
    dataset = load_dataset("hotpot_qa", "distractor")

    print("正在转换为 JSON Lines 并保存")
    dataset["train"].to_json(str(RAW_DATA_DIR / "hotpot_train_v1.1.json"))
    dataset["validation"].to_json(
        str(RAW_DATA_DIR / "hotpot_dev_distractor_v1.json")
    )
    print(f"下载并转换完成: {RAW_DATA_DIR}")


if __name__ == "__main__":
    main()
