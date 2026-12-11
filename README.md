# 多跳问答 RAG 强化学习项目

- [项目说明](PROJECT_BRIEF.md)

| 目录 | 用途 |
| --- | --- |
| `src/` | 数据、检索、环境、训练和评测模块 |
| `scripts/` | 按 `data/`、`retrieval/`、`environment/`、`training/`、`evaluation/`、`answering/`、`maintenance/` 分类的命令入口 |
| `configs/` | 数据划分、奖励和训练配置 |
| `data/raw/`、`data/processed/` | 原始数据与特征缓存 |
| `models/` | 训练检查点 |
| [`results/`](results/README.md) | 按 BM25、dense、训练、分析和回答运行分类的结果；逐文件说明见目录 README |
| [`manual/`](manual/README.md) | 课程规划、过程记录、截图和已填写的人工审核表 |
| `test/` | 过程测试 |

数据与模型可能较大，`.gitignore` 默认不跟踪这些内容；配置和汇总结果应保存以便复现。

数据和工具说明：[HotpotQA 官方页面](https://hotpotqa.github.io/)、[Gymnasium 自定义环境](https://gymnasium.farama.org/introduction/create_custom_env/)、[Stable-Baselines3 DQN](https://stable-baselines3.readthedocs.io/en/master/modules/dqn.html)、[Stable-Baselines3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html)。
