# 2023111049 实验记录

本目录保存报告中两个真实训练实验的配置、划分清单、控制台输出和机器可读结果。

- `data_clean.yaml`：训练与验证配置。本课程修改版 Ultralytics 在训练中把 `data['test']` 当作验证集，因此这里的 `test` 指向分组验证清单 `manifests/val.txt`，不是最终测试图。
- `data_final_test.yaml`：仅用于训练结束后的最终测试，`test` 指向 `num1to6dataset/images/test`。
- `manifests/train.txt`、`val.txt`：3136 / 424 张图的绝对路径清单；划分前已按 SHA-256 排除全部测试图副本，真实照片按拍摄时间戳整组划分。
- `split_summary.json`：划分统计与规则。
- `logs/`：真实训练控制台输出（ANSI 控制符已清理，保留启动、每轮验证摘要与最终结果）。
- `results.json`：两模型最终测试官方指标、逐类指标、混淆矩阵、固定阈值预测统计。

原始运行产物位于仓库的 `runs/train/baseline_scratch`、`runs/train/improved_pretrained`、`runs/test` 与 `runs/analysis`。精选的最终模型/曲线另见 `runs/train/YOLOv5`。

`../scripts/train_experiment.py` 是唯一改动训练流程的入口；两模型只在 `--model` 初始化来源上不同。详细分析、限制与结论以仓库根目录 `report.md` 为准。
