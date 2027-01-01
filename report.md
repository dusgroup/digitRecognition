# 单数字图片识别项目报告

- 学号：2023110845
- 姓名：杨腾
- 日期：2027年1月1日
- 课程/项目：数字 1–6 目标检测

## 1. 项目简介

- 任务描述：识别货架图片中数字 1–6 的类别与位置（YOLOv5 目标检测）。类别识别对应本次实践中的“离散变量识别”，中心坐标与边界框尺寸对应“连续变量识别”。
- 数据来源：`num1to6dataset`（`images/{train,test}`、`labels/{train,test}`，640×480 JPEG，每张图通常包含 6 个数字）。
- 代码仓库：`digitRecognition`（基于 Ultralytics 8.3.202，训练入口为 `train.py`，使用仓库中的 `ultralytics/cfg/models/v5/yolov5.yaml`）。
- 本次工作流程：检查并修正标注 → 划分验证集 → 训练基线模型 → 在独立测试集上验证、统计类别与定位误差 → 调整数据增强策略训练改进模型 → 对比分析。
- 上游仓库：<https://github.com/dusgroup/digitRecognition>、<https://github.com/dusgroup/num1to6dataset>。

> 说明：两个仓库已克隆到本地，并已创建个人 Fork（ssshy1）；分支 `2023110845` 已推送到个人仓库，Pull Request 已创建。个人仓库、分支与 PR 地址见第 4 节。

## 2. 环境配置

- 硬件：Intel Core i5-12450H（8 核 12 线程）、15.7 GB 内存、NVIDIA GeForce RTX 4060 Laptop GPU（8 GB 显存）。
- 软件：
  - 操作系统：Windows 11 家庭中文版（10.0.22621）
  - Python：3.12.14
  - PyTorch：2.5.1+cu121
  - torchvision：0.20.1+cu121
  - CUDA：12.1（PyTorch 自带）
  - Ultralytics：8.3.202（使用本仓库源码，不额外安装 PyPI 版本）
  - 其它：opencv-python 5.1.0.95、numpy 2.3.5、pandas 3.0.1、matplotlib 3.11.2、PyYAML 6.0.5
  - 标注工具：labelImg 1.8.6（PyQt5 5.15.12）
- 依赖安装：

```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
# 标注阶段另装：pip install labelImg
```

仓库中已补充 `requirements.txt` 和 `requirements.md`，记录了本机验证过的版本。所有训练、验证命令均在仓库根目录 `digitRecognition/` 下执行。

## 3. 数据集与标注

### 3.1 数据结构与划分

```
num1to6dataset/
├── images/
│   ├── train/        3851 张
│   ├── val/          300 张（由原 train 按固定随机种子 2026 划出）
│   └── test/         591 张（其中 578 张有标注）
├── labels/
│   ├── train/        3851 个 txt，共 20506 个框
│   ├── val/          300 个 txt，共 1535 个框
│   └── test/         591 个 txt，其中有效 578 个，共 3468 个框
├── data.yaml         训练配置（test 键指向 val，见下）
├── data_test.yaml    最终测试配置（test 键指向 images/test）
└── data_test_unique.yaml  补充验证配置（38 张与训练集不重复的测试图）
```

一个重要的实现细节：本仓库的 `Trainer` 在每轮验证时固定使用 `data["test"]` 作为验证集（`trainer.py` 中 `self.test_loader = self.get_dataloader(self.data.get("test") ...)`），也就是说这个 fork 把 `test` 键当作训练期验证集使用。为了不把最终测试数据用于训练期选模，**训练时** `data.yaml` 中 `test: images/val`；**最终评价时** 改用 `data_test.yaml`，其中 `test: images/test`。这样训练日志里即使列名写作 `test/box_loss`，实际也是 300 张验证集上的结果，最终测试只使用一次。

### 3.2 标注格式

使用 labelImg 打开数据目录、预先设置 6 个类别（数字 1–6 对应类别编号 0–5）、切换到 YOLO 格式保存。每行一个目标：

```
<class_id> <x_center> <y_center> <width> <height>
```

| 字段 | 含义 | 示例（`photo_20250716_151425_001.txt` 第 1 行） |
| --- | --- | --- |
| class_id | 类别编号，0–5 分别表示数字 1–6 | `0` |
| x_center | 框中心 x 坐标 ÷ 图像宽度，范围 0–1 | `0.184375` → 118.0 px |
| y_center | 框中心 y 坐标 ÷ 图像高度，范围 0–1 | `0.539583` → 259.0 px |
| width | 框宽度 ÷ 图像宽度，范围 0–1 | `0.031250` → 20.0 px |
| height | 框高度 ÷ 图像高度，范围 0–1 | `0.050000` → 24.0 px |

![LabelImg 标注界面](report-pics/labelimg_annotation.png)

![典型标注结果](report-pics/annotation_gt_samples.png)

![标签文件内容](report-pics/annotation_label_file.png)

以上三张图分别对应标注工具界面、带标注框的典型图片和标签文件内容。截图中 labelImg 打开的是已经复核过的标注结果，类别列表按 1→6 排列，保存格式为 YOLO txt。

### 3.3 标注质量检查与修正

在训练前用脚本对 `labels/test` 做了完整性和准确性检查，发现两类上游数据问题：

1. **类别编号错误**：39 个测试标签文件出现 15–20 或 1–6 的类别编号，而 `data.yaml` 定义的是 0–5（`nc: 6`）。用错误编号训练/评估会让这些框被当作越界类别丢弃。
2. **Git 冲突标记残留**：其中 13 个文件直接包含 `<<<<<<< Updated upstream`、`=======`、`>>>>>>>` 等合并冲突标记，说明是一次 PR 合并后的历史遗留。

处理脚本为 `report-tools/fix_test_labels.py`：冲突文件保留 `Updated upstream` 一侧（主分支版本），类别 15–20 与 1–6 统一映射到 0–5，并校验坐标范围。修复后测试标签类别分布为 0:591、1:591、2:592、3:590、4:592、5:590，每类数量接近平衡。

![类别编号修正前后](report-pics/annotation_fix_classid.png)

![Git 冲突标记清理前后](report-pics/annotation_fix_conflict.png)

另外有 13 张测试图片在仓库中确实没有对应标签文件，这些图片不参与最终 mAP 评价；因此最终测试集实际使用 578 张图。修复后各类别样本量如下。

![数据集类别分布](report-pics/dataset_class_distribution.png)

### 3.4 训练集/测试集的重复与标签一致性（重要发现）

用 MD5 对图片做字节级比对后，发现：

- 591 张测试图中，**551 张与训练集图片完全相同**；在有标注的 578 张中为 540 张（93.4%）。
- 对这 551 张重复图片匹配训练/测试标签：**19 张存在类别不一致**，其中 13 张每张有 5 个类别错位，共造成 70 个“类别错识别”中的 65 个；重复图片全部框的类别一致率为 97.6%。
- 重复图片的 train/test 标注框差异更明显：匹配框的 IoU 均值为 0.796、中位数为 1.0，但 **17.3% 的框 IoU < 0.5，39.2% 的框 IoU < 0.75**。

这说明原始数据集中存在数据泄漏（训练集已经包含大量“测试”图片），并且同一张图在 train 与 test 中有两套不完全一致的标注版本。受此影响，测试集 mAP 会明显低于验证集，而且**不能把测试集的绝对 mAP 当作纯粹的泛化性能**。本报告如实保留并分析这一现象，没有用测试集参与训练期选模；改进模型与基线模型也在完全相同的测试标签下比较，因此二者的相对比较仍然有效。若要得到干净的泛化估计，应当先按图片哈希去重，再重新划分 train/val/test 并重新训练。

## 4. Git 及 GitHub 操作过程

### 4.1 实际执行的本地操作

在 `num1to6dataset` 中创建学号分支，提交了测试标签清洗、验证集划分和数据配置文件：

```bash
git checkout -b 2023110845
git add data.yaml data_test.yaml labels/test/*.txt labels/train/*.txt labels/val/*.txt images/train images/val
git commit -m "2023110845, 测试集标签清洗与验证集划分"
git log --oneline --decorate -2
git branch
```

![num1to6dataset Git 操作](report-pics/git_dataset.png)

在 `digitRecognition` 中同样创建学号分支，先提交脚本修改（`train.py` 增加 `--epochs/--imgsz/--batch/--workers/--fliplr/--close_mosaic` 等参数，`val.py` 和 `detect.py` 改为支持参数并修正默认路径，补充依赖说明），再提交报告、图片和训练结果。实际命令如下：

```bash
git branch 2023110845
git checkout 2023110845
git status
git add train.py val.py detect.py requirements.txt requirements.md
git commit -m "2023110845, 适配数据集路径并补充训练参数与依赖说明"
git log --oneline --decorate -3
```

![digitRecognition Git 操作](report-pics/git_code.png)

主分支同步操作的执行结果（在分支提交之后切回 `main` 并执行 `git pull`）：

![git pull 执行结果](report-pics/git_pull.png)

### 4.2 与 GitHub 远程仓库的对应关系

本作业要求的 GitHub 操作为：

```bash
git clone https://github.com/dusgroup/num1to6dataset
git clone https://github.com/dusgroup/digitRecognition
git branch 2023110845
git checkout 2023110845
git status
git add <修改的文件>
git commit -m "说明本次修改"
git push origin 2023110845
# 然后在 GitHub 页面发起 Pull Request，等待审核/合并
git checkout main
git branch -D 2023110845
git pull
```

本机已经实际完成 clone、分支创建、切换、`git add`、`git commit`、`git log`、`git branch`、`git pull` 等本地操作，并完成向个人 Fork 的 `git push` 和 Pull Request，截图见上。`git pull` 的结果显示本地 `main` 已与 `origin/main` 同步。远程仓库与 PR 地址如下：

- 个人 Fork 链接：
  - digitRecognition：<https://github.com/ssshy1/digitRecognition>
  - num1to6dataset：<https://github.com/ssshy1/num1to6dataset>
- 推送分支：`2023110845`（两个仓库均已推送）
- Pull Request：
  - digitRecognition：<https://github.com/dusgroup/digitRecognition/pull/3>
  - num1to6dataset：<https://github.com/dusgroup/num1to6dataset/pull/70>

![digitRecognition Pull Request](report-pics/github_pr_digit.png)

![num1to6dataset Pull Request](report-pics/github_pr_dataset.png)

### 4.3 关键命令作用说明

| 命令 | 作用 |
| --- | --- |
| `git clone` | 把远程仓库完整下载到本地，得到 `.git` 版本库和工作区 |
| `git branch 学号` / `git checkout 学号` | 创建并切换到个人工作分支，避免直接修改 `main` |
| `git status` | 查看工作区/暂存区相对上一次提交的变化 |
| `git add` | 把修改加入暂存区，准备进入下一次提交 |
| `git commit` | 把暂存区内容记录为一个带作者、时间和说明的版本 |
| `git push origin 学号` | 把本地分支上传到个人 Fork 仓库 |
| Pull Request | 请求把个人分支合并到老师仓库，包含代码审核与合并过程 |
| `git pull` | 把远程 `main` 的最新修改同步到本地 |
| `git branch -D 学号` | 合并完成后删除本地临时分支 |

## 5. 训练设置

基线实验使用仓库原有的 YOLOv5s 结构（2,504,114 参数、7.1 GFLOPs），从随机初始化开始训练。数据使用 `data.yaml`（train 3851 张、val 300 张）。改进实验只调整数据增强策略，其余训练条件保持一致：

| 配置项 | 基线 | 改进 |
| --- | --- | --- |
| 脚本 | `python train.py` | `python train.py` |
| epochs | 40 | 40 |
| imgsz | 640 | 640 |
| batch | 32 | 32 |
| optimizer | SGD，lr0=0.01 | SGD，lr0=0.01 |
| workers / device | 8 / GPU 0 | 8 / GPU 0 |
| mosaic | 1.0 | 1.0 |
| fliplr | 0.5 | **0.0** |
| close_mosaic | 0 | **10** |
| 其它增强 | 默认（HSV、平移、缩放等） | 默认 |
| 结果目录 | `runs/train/YOLOv5/baseline` | `runs/train/YOLOv5/improved` |

改进思路：数字 1–6 中多个数字在水平翻转后语义会改变（例如 2、3、5、6 翻转后不再是原来的数字），基线默认 `fliplr=0.5` 相当于把一部分图片变成“镜像数字但仍然标注成原数字”的噪声样本；另外 `close_mosaic=0` 表示所有轮次都使用 Mosaic，最后阶段模型没有机会在真实图像分布上收敛。因此改进实验关闭水平翻转，并在最后 10 轮关闭 Mosaic。该改动不改变模型结构和参数量，只改变训练数据增强策略。

## 6. 训练过程与日志

两次训练均在本机 RTX 4060 Laptop GPU 上完成，每个 epoch 约 35 秒，40 个 epoch 约 25 分钟。训练曲线保存在各自目录的 `results.png`，训练日志保存在 `results.csv` 和 `args.yaml`。

![改进模型训练过程图](report-pics/train_results_improved.png)

![验证集混淆矩阵（改进模型）](report-pics/val_confusion_matrix_improved.png)

训练结束时的验证集指标（300 张 val，`data.yaml` 中 `test` 键指向 val）：

| 模型 | Precision | Recall | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- |
| 基线 | 0.9968 | 0.9974 | 0.9943 | 0.5786 |
| 改进 | 0.9982 | 0.9987 | 0.9946 | 0.5834 |

验证集 mAP50 已达到 0.994 左右，说明类别和位置在“同分布”验证集上基本识别正确；mAP50-95 明显低于 mAP50，说明真正困难的是高 IoU 阈值下的**边界框定位精度**，而不是数字类别本身。这一点与第 7 节的中心坐标误差分析相呼应。

训练日志文件位置：

- `runs/train/YOLOv5/baseline/results.csv`、`args.yaml`、`results.png`、`confusion_matrix.png`、`confusion_matrix_normalized.png`、`BoxPR_curve.png`、`BoxF1_curve.png`、`weights/best.pt`、`weights/last.pt`
- `runs/train/YOLOv5/improved/` 下同名文件

## 7. 测试与验证

### 7.1 测试集指标

最终测试使用 `data_test.yaml`（`test: images/test`），共 578 张有标注图片、3468 个标注框；推理输入尺寸与训练一致为 640。测试命令：

```bash
python val.py --weights runs/train/YOLOv5/baseline/weights/best.pt \
  --data ../num1to6dataset/data_test.yaml --name test_baseline --batch 4 --imgsz 640
python val.py --weights runs/train/YOLOv5/improved/weights/best.pt \
  --data ../num1to6dataset/data_test.yaml --name test_improved --batch 4 --imgsz 640
```

| 模型 | Precision | Recall | F1 | mAP50 | mAP75 | mAP50-95 |
| --- | --- | --- | --- | --- | --- | --- |
| 基线 | 0.8067 | 0.8250 | 0.8157 | 0.7692 | 0.3947 | 0.3960 |
| 改进 | 0.8101 | 0.8284 | 0.8191 | 0.7744 | 0.3967 | 0.3974 |

改进模型的 Precision/Recall/F1/mAP50/mAP50-95 均有小幅提高：mAP50 提高 0.0052（约 0.7%），mAP50-95 提高 0.0014（约 0.4%）。变化幅度不大，说明增强策略的收益有限；第 7.2 节会结合标注一致性和测试集重复问题分析原因。

改进模型的分模型结果：

| 类别（数字） | Precision | Recall | F1 | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- | --- |
| 1（huoxiang1） | 0.7461 | 0.7630 | 0.7545 | 0.6917 | 0.3619 |
| 2（huoxiang2） | 0.8221 | 0.8408 | 0.8314 | 0.7763 | 0.3933 |
| 3（huoxiang3） | 0.7985 | 0.8152 | 0.8068 | 0.7696 | 0.3929 |
| 4（huoxiang4） | 0.8510 | 0.8718 | 0.8612 | 0.8392 | 0.4485 |
| 5（huoxiang5） | 0.8391 | 0.8566 | 0.8478 | 0.8062 | 0.3912 |
| 6（huoxiang6） | 0.8035 | 0.8232 | 0.8133 | 0.7633 | 0.3965 |
| 全部平均 | 0.8101 | 0.8284 | 0.8191 | 0.7744 | 0.3974 |

数字 4 的 mAP50 最高（0.8392），数字 1 最低（0.6917）。基线对应数字 1 的 mAP50 为 0.6977，改进后反而略降；改进提升主要体现在数字 4（0.8087→0.8392）和数字 2（0.7693→0.7763），说明该增强策略对不同数字并不是均匀有效的。

### 7.2 混淆矩阵与错误类型

测试集混淆矩阵（基线/改进）如下：

![测试集混淆矩阵（基线）](report-pics/test_confusion_matrix_baseline.png)

![测试集混淆矩阵（改进）](report-pics/test_confusion_matrix_improved.png)

测试集 PR 曲线和 F1 曲线：

![测试集 PR 曲线（改进）](report-pics/test_PR_curve_improved.png)

![测试集 F1 曲线（改进）](report-pics/test_F1_curve_improved.png)

在置信度阈值 0.25 下，用 `report-tools/evaluate_model.py` 对 578 张测试图逐框匹配（同类别、IoU≥0.5 记为正确；无同类匹配但存在 IoU≥0.5 的其它类别预测记为类别错误；没有 IoU≥0.5 的预测记为漏检）：

| 模型 | 正确 | 类别错识别 | 漏检 | 误检（FP） | 测试框总数 |
| --- | --- | --- | --- | --- | --- |
| 基线 | 2862 | 70 | 536 | 606 | 3468 |
| 改进 | 2881 | 71 | 516 | 587 | 3468 |

类别错识别 70 个中有 **65 个集中在 13 张与训练集重复、且 train/test 类别标签循环错位的图片上**（每张 5 个错位，对应 1→2、2→3、3→4、4→5、5→1 的标签差异）。这说明测试标签与训练标签的版本不一致对混淆矩阵影响很大，不能把这 70 个错识别全部归因于模型类别识别能力。漏检 536 个也与重复图像中约 17% 的框 IoU<0.5 的标注差异相吻合：模型预测框通常与 train 标注更一致，与 test 的另一套标注匹配不上。

### 7.3 中心坐标与边界框误差

对正确匹配上的目标计算预测框与人工标注框的中心距离、IoU 和宽高误差。结果如下（conf=0.25，像素单位）：

| 指标 | 基线 | 改进 |
| --- | --- | --- |
| 匹配目标数 | 2862 | 2881 |
| 中心误差均值 / px | 1.461 | 1.481 |
| 中心误差中位数 / px | 1.215 | 1.224 |
| 中心误差 P90 / px | 2.865 | 2.905 |
| 中心误差最大值 / px | 6.617 | 6.956 |
| 匹配框 IoU 均值 | 0.7564 | 0.7555 |
| 匹配框 IoU 中位数 | 0.7815 | 0.7798 |
| 宽误差均值 / px | -2.138 | -2.228 |
| 高误差均值 / px | -0.045 | +0.114 |

![中心坐标误差分布（改进模型）](report-pics/center_error_hist_improved.png)

几个结论：

- 数字中心坐标的平均误差约为 1.2–1.5 px（图像为 640×480），中位数约 1.2 px，P90 约 2.9 px；相对于约 20–30 px 的数字框尺寸，定位误差已经较小，但高 IoU 阈值下仍会明显拉低 mAP50-95。
- 宽误差均值约为 -2 px，说明模型预测框整体比人工标注框窄；高误差接近 0，说明高度方向基本准确。这个偏差与 test/train 两套标注框本身的差异有关（重复图片中约 17% 的框 IoU<0.5）。
- 改进模型的中心误差和 IoU 指标略差于基线，但召回率提高、漏检减少。改进主要改善了“有没有检测到”，对“框得准不准”没有明显帮助；结合验证集 mAP50-95 的小幅提高，可以认为增强策略对定位精度的收益很小。

### 7.4 典型识别结果

改进模型在测试集上的典型结果如下（绿色框为人工标注，橙色/红色为预测框及类别、置信度）：

![识别正确示例](report-pics/example_correct.png)

![类别识别错误示例](report-pics/example_misclassified.png)

![漏检示例](report-pics/example_missed.png)

![定位不准确示例](report-pics/example_localization.png)

实际推理效果（`python detect.py --weights runs/train/YOLOv5/improved/weights/best.pt --source ../num1to6dataset/images/test --imgsz 640 --conf 0.25 --name detect_improved`）：

![测试集检测结果 1](report-pics/detect_result_1.jpg)

![测试集检测结果 2](report-pics/detect_result_2.jpg)

### 7.5 独立测试子集补充验证

由于 578 张测试图中 540 张与训练集重复，另做了一个补充验证：仅取 **38 张与训练集不重复、且有标注的测试图（228 个框）**，使用 `data_test_unique.yaml` 评价：

| 模型 | Precision | Recall | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- |
| 基线 | 0.8347 | 0.8377 | 0.8248 | 0.4261 |
| 改进 | 0.8485 | 0.8509 | 0.8503 | 0.4223 |

改进模型在这一子集上的 mAP50 提高约 2.5 个百分点，但 mAP50-95 略降；由于只有 38 张图，这一结果波动较大，只能作为参考。它至少说明：把数据泄漏和标注版本差异排除后，模型的 mAP50 在 0.82–0.85 左右，mAP50-95 在 0.42 左右；相比验证集的 0.58，仍存在明显的跨图像泛化差距。

## 8. 推理与可视化

- 推理脚本：`detect.py`，默认权重为 `runs/train/YOLOv5/improved/weights/best.pt`，默认数据源为 `../num1to6dataset/images/test`。
- 命令：`python detect.py --imgsz 640 --conf 0.25 --name detect_improved`
- 推理结果保存在 `runs/detect/detect_improved/`，包含 591 张带检测框的图片；本报告的 `report-pics/detect_result_1.jpg`、`detect_result_2.jpg` 是其中两张。
- 模型大小：5.0 MB；参数量：2,504,114；GFLOPs：7.1。
- `val.py` 在 batch=4、imgsz=640 条件下测得改进模型的平均处理速度为 preprocess 0.158 ms、inference 2.079 ms、postprocess 0.885 ms/张，合计约 320 FPS（预处理+推理+后处理）；基线同条件为约 296 FPS。该数值受运行波动影响，两个模型结构和参数量相同，不能据此认为改进改变了模型速度。

## 9. 识别性能改善方法及实验结果

### 9.1 改善思路

基线在验证集上 mAP50=0.9943，但 mAP50-95=0.5786，且中心误差约 1.46 px，说明：

1. 类别与召回已接近饱和，继续堆叠模型容量收益有限；
2. 主要瓶颈是定位精度和跨标注版本的鲁棒性；
3. 训练配置中存在与任务语义不符的增强：`fliplr=0.5` 会把数字镜像，对于 2、3、5、6 等数字，镜像后已经不是原来的类别；`close_mosaic=0` 让 Mosaic 一直持续到训练结束，最后模型没有在真实图像分布上做调整。

因此选择“**调整数据增强策略**”作为改善方法：关闭水平翻转（`fliplr=0.0`），并在最后 10 个 epoch 关闭 Mosaic（`close_mosaic=10`）。其他数据、模型、优化器、学习率、batch、epochs、输入尺寸保持一致。

### 9.2 修改过程

修改集中在 `train.py` 和 `ultralytics/cfg/default.yaml`：

```python
# train.py 中增加的参数并通过 model.train(...) 传入
parser.add_argument('--fliplr', type=float, default=0.5)
parser.add_argument('--close_mosaic', type=int, default=0)
...
model.train(..., fliplr=args.fliplr, close_mosaic=args.close_mosaic, ...)
```

基线运行命令：

```bash
python train.py --epochs 40 --imgsz 640 --batch 32 --workers 8 --name YOLOv5_baseline
```

改进运行命令：

```bash
python train.py --epochs 40 --imgsz 640 --batch 32 --workers 8 \
  --fliplr 0.0 --close_mosaic 10 --name YOLOv5_improved
```

两次训练均保存完整的 `results.csv`、`args.yaml`、`results.png`、`confusion_matrix*.png` 和权重文件，训练曲线对比见下图。

![基线/改进训练曲线对比](report-pics/training_curves_compare.png)

### 9.3 改进前后定量对比

相同测试集、相同测试标签、相同输入尺寸（640）和相同评价脚本下：

| 指标 | 基线 | 改进 | 变化 |
| --- | --- | --- | --- |
| 验证集 mAP50 | 0.9943 | 0.9946 | +0.0003 |
| 验证集 mAP50-95 | 0.5786 | 0.5834 | +0.0048 |
| 测试集 mAP50 | 0.7692 | 0.7744 | +0.0052 |
| 测试集 mAP50-95 | 0.3960 | 0.3974 | +0.0014 |
| 测试集 Recall（conf 0.25） | 0.8250 | 0.8284 | +0.0034 |
| 测试集漏检框数 | 536 | 516 | -20 |
| 测试集中心误差均值 / px | 1.461 | 1.481 | +0.020 |
| 测试集匹配框 IoU 均值 | 0.7564 | 0.7555 | -0.0009 |
| 38 张独立测试子集 mAP50 | 0.8248 | 0.8503 | +0.0255 |
| 38 张独立测试子集 mAP50-95 | 0.4261 | 0.4223 | -0.0038 |

![中心误差对比](report-pics/center_error_compare.png)

### 9.4 结果分析

改进后的整体指标有提高，但幅度较小，且并不一致：

- **验证集**：mAP50-95 提高 0.0048，mAP50 基本不变；说明关闭水平翻转和末期关闭 Mosaic 对高 IoU 定位有一点帮助，但验证集 mAP50 已经接近 0.994，可供提升的空间本身很小。
- **测试集**：mAP50 提高 0.0052，漏检减少 20 个，说明改进主要提升召回；但中心误差、IoU 均值反而略差，mAP50-95 提升很小。
- **独立子集**：38 张图的 mAP50 提升 2.5 个百分点，但 mAP50-95 略降；样本量小，波动大，不能据此下强结论。
- **可能原因**：
  1. 训练轮数只有 40，模型还未充分收敛到最佳定位精度；
  2. 测试标签与训练标签的版本差异（17.3% 的重复框 IoU<0.5）是测试 mAP 下降和定位误差被放大的主要因素；
  3. 训练集/测试集大量重复导致测试结果混入了“记忆”和“标注版本差异”的影响，干扰了改进方法的效果判断；
  4. `fliplr` 对数字语义确实有帮助，但本次只试了一种增强组合，没有做单项消融，无法量化关闭 `fliplr` 与关闭 Mosaic 各自的贡献。
- **后续更值得尝试的方向**：提高输入分辨率（如 800/960 后重新训练，数字只有约 20–30 px，高分辨率对小目标定位更直接有效）、按图片哈希去重后重新划分数据集、增加训练轮数或使用预训练权重、清理测试标注版本冲突、对数字采用不改变语义的增强（平移、缩放、亮度/对比度）而不是水平翻转。

## 10. 模型与文件

- 最终模型权重：`runs/train/YOLOv5/improved/weights/best.pt`（约 5.0 MB）；基线权重：`runs/train/YOLOv5/baseline/weights/best.pt`。
- 训练产物：每个运行目录下包含 `weights/best.pt`、`weights/last.pt`、`results.csv`、`results.png`、`args.yaml`、`confusion_matrix.png`、`confusion_matrix_normalized.png`、`BoxPR_curve.png`、`BoxF1_curve.png`、`BoxP_curve.png`、`BoxR_curve.png`。
- 推理产物：`runs/detect/detect_improved/` 下 591 张检测图片。
- 评价产物：`runs/test/test_baseline/`、`runs/test/test_improved/`、`runs/test/unique_baseline/`、`runs/test/unique_improved/` 各自包含 `paper_data.txt`、混淆矩阵、PR/F1 曲线等。
- 报告图片：`report-pics/`。
- 支持脚本：`report-tools/`（标注修复、重复标签检查、详细误差评估、训练曲线对比、终端截图生成等）。
- 依赖文件：`requirements.txt`、`requirements.md`。

## 11. 结论与改进

1. 完成了数字 1–6 的数据检查/修正、训练、验证、推理和误差分析。YOLOv5s 从零训练 40 轮后，验证集 mAP50 达到 0.994，说明在干净的同分布标注上，类别识别与召回已经很高；但 mAP50-95 只有 0.579，中心误差约 1.2–1.5 px，定位精度仍是主要瓶颈。
2. 改进实验通过关闭水平翻转、最后 10 轮关闭 Mosaic 调整增强策略，验证集 mAP50-95 从 0.5786 提升到 0.5834，测试集 mAP50 从 0.7692 提升到 0.7744，漏检减少 20 个；但中心误差略增，整体改善幅度有限，说明数据增强的收益受限于当前训练轮数、标注版本差异和数据重复问题。
3. 本次最有价值的发现是数据集层面的：测试集与训练集存在大量重复，且同一张图在 train/test 中存在两套不完全一致的标注；测试标签的 39 个文件还存在类别编号越界和 Git 冲突标记。这些数据问题会显著影响 mAP、混淆矩阵和定位误差解读，必须在评价前检查和修正。
4. 通过本次实践理解了 Precision、Recall、mAP50、mAP50-95、IoU 和中心坐标误差之间的关系：mAP50 高不代表位置准确，mAP50-95 和中心误差才能更直接反映定位性能；测试集指标也必须结合标注质量来解释。
5. 后续若继续优化，建议先按图像哈希去重并统一标注版本，再重新划分数据集；然后尝试更高输入分辨率、更充分的训练轮数和预训练权重，并在同一干净测试集上做严格的消融对比。
6. AI 在本实践中主要用于环境配置排查、脚本编写、指标解析和报告整理；所有命令、结果和结论均由本人核对，实验数据来自实际训练日志。

---

**附：GitHub 提交记录**

- 个人 Fork：<https://github.com/ssshy1/digitRecognition>、<https://github.com/ssshy1/num1to6dataset>
- 远程分支：两个仓库的 `2023110845` 分支
- Pull Request：<https://github.com/dusgroup/digitRecognition/pull/3>、<https://github.com/dusgroup/num1to6dataset/pull/70>
- 若需要真正的泛化性能，建议先处理第 3.4 节发现的数据重复问题，再重新划分数据集、训练和报告。
