# Running Up That Hill — 70113 Generative AI

[English / 原项目说明](README.md)

本仓库用于 **70113 Generative AI（生成式人工智能）** 课程的学习与实验，fork 自 [harrygcoppock/RunningUpThatHill](https://github.com/harrygcoppock/RunningUpThatHill)。中文说明整理了项目目标、代码结构和运行方法；课程提交规则以上游仓库为准。

## 这个项目要做什么？

从零训练一个小型语言模型，在 **一张 NVIDIA L4、5 分钟训练时间** 的限制下，尽可能降低模型的 **bits per byte（bpb，每字节位数）**。

bpb 衡量模型预测文本所需的平均信息量，越低越好。它按原始文本的字节数归一化，因此可以比较不同分词器的结果。训练日志里的 `loss` 是每个 token 的交叉熵，不能直接当作 bpb。

起始代码是一个简化的 GPT，参考了 [nanoGPT](https://github.com/karpathy/nanoGPT)：

- 4 层 Transformer，4 个注意力头，隐藏维度为 256。
- 上下文长度为 256 个 token，采用字节级分词器。
- 使用 FP32、手写因果自注意力、可学习的位置嵌入。
- 使用 AdamW，学习率保持不变。

上游 README 报告的起始基线约为 **340 万参数、13.4 MB、2.121 bpb**，测量设备是 L4；这不是本机实测结果。

## 代码结构与阅读顺序

建议先理解输入如何变成 token，再看模型如何预测下一个 token，最后阅读训练与评分流程。

| 文件 | 作用 | 课程实验能否修改 |
| --- | --- | --- |
| `tokenizer.py` | 把原始字节编码为 token，并无损还原；默认有 256 个字节 token 和 1 个 BOS token | 可以 |
| `model.py` | GPT 的配置、因果注意力、前馈网络，以及模型保存和加载 | 可以 |
| `train.py` | 读取训练数据、采样序列、计算 loss、更新参数，并在时间预算结束后保存模型 | 可以 |
| `eval.py` | 检查模型大小、分词器无损性、因果性和批次独立性，并计算验证集 bpb | **不可以** |
| `prepare.py` | 下载固定的 FineWeb 数据切片，生成训练集和验证集 | **不可以** |
| `requirements.txt` | 本地运行所需的 Python 依赖 | 不属于允许提交的三个文件 |
| `scoring/`、`.github/` | 上游自动检查、沙箱评分和排行榜发布流程 | 不属于允许提交的三个文件 |

运行时产生的 `data/`（数据）、`out/`（模型和分词器文件）已在原项目的 `.gitignore` 中排除，不需要提交。

## 本地运行

以下命令在仓库根目录执行。初始化仓库与准备数据、训练是不同步骤；只有执行相应命令才会下载数据或开始训练。

### 1. 准备 Python 环境

如果已经有可用环境，可以直接检查依赖；也可以创建独立环境。Windows PowerShell 示例：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

依赖包括 `numpy`、`torch`、`huggingface_hub` 和 `pyarrow`。原项目没有锁定本地依赖版本；上游规则指定评分镜像使用 **PyTorch 2.8**，正式对比时应留意环境差异。

检查 PyTorch 是否能使用 NVIDIA GPU：

```powershell
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

电脑有 NVIDIA 显卡，并不代表当前安装的 PyTorch 支持 CUDA。如果输出为 `False`，需要根据 [PyTorch 官方安装说明](https://pytorch.org/get-started/locally/) 选择适合的 GPU 版本。`train.py` 会自动选择 CUDA、MPS 或 CPU。

### 2. 准备数据

```powershell
python prepare.py
```

脚本下载 FineWeb 的一个约 **2 GB 的 Parquet 分片**，随后写出约 **2 MB 验证文本**和默认约 **500 MB 训练文本**。下载文件由 Hugging Face 缓存管理，生成的文本位于 `data/`。

第一次只是熟悉流程时，可以减少生成的训练文本：

```powershell
python prepare.py 10
```

这里的 `10` 表示约 10 MB 训练文本；**仍需下载同一个完整分片**。这个设置适合检查流程，正式基线请使用默认数据量。准备好默认数据后，不必为了缩短训练而重新生成小数据集。

### 3. 先做一次短训练，再跑基线

对于显存较小的设备或 CPU，可以先用较小的 batch 和较短的训练时间熟悉过程：

```powershell
python train.py time_budget=10 batch_size=4
python eval.py 16000000
```

`time_budget=10` 只限制训练循环的时间预算；读取数据、初始化模型、保存和评分另需时间，单个训练步骤也可能超过剩余预算。这是流程检查，不是正式的 5 分钟成绩。

准备进行默认基线训练时：

```powershell
python train.py
python eval.py 16000000
```

默认训练预算为 300 秒，模型保存在 `out/model.pt`。`eval.py` 的参数 `16000000` 用于启用 16 MB 大小限制检查；最终输出的 `val bpb` 越低越好。

重复训练会覆盖默认的 `out/model.pt`。比较实验时，先把已有成绩记下来，并把需要保留的产物备份到 `out/` 之外，避免备份也计入评分大小。

本机可以用来学习和比较改动，但不同硬件上的结果不能直接等同于官方 L4 成绩。比较前后效果时，应保持设备、训练数据、时间预算和随机种子一致。

## 课程规则

以下内容整理自上游 README：

1. 每个 PR 只做一个改动，并向全班解释改动的原因和效果。
2. 官方会在参考 L4 上重新运行 `train.py`，从零训练 5 分钟；提交的是代码，不是模型权重。
3. 训练只能读取 `data/train.txt`，不能使用预训练权重或其他数据。
4. 可以更换分词器，但必须无损：`decode(encode(text)) == text`。分词器所需文件放在 `out/` 中，并计入大小限制。
5. **`model.py` + `tokenizer.py` + `out/` 内全部文件合计不能超过 16,000,000 字节。**
6. 新纪录必须比当前纪录至少降低 **0.02 bpb**；差距更小的结果会使用第二个随机种子复测。
7. 评分环境没有网络，只能使用评分镜像中已有的依赖；上游指定 PyTorch 2.8。
8. 保留 `train.py` 的 `step ... | loss ... | ...s` 日志格式，供评分流程绘制训练曲线。
9. 向上游提交的 PR **只能修改 `model.py`、`tokenizer.py` 和／或 `train.py`**，触及其他文件会被自动检查拒绝。

本 fork 中的中文文档用于个人学习，不应包含在课程实验 PR 中。个人 fork 不会自动获得教师仓库的云端评分配置；官方评分需要向上游提交 PR，并由维护者添加 `score` 标签批准。

## 个人 fork 与实验分支

本地远程仓库的用途：

- `origin`：个人 fork，`https://github.com/VincentLucifer/RunningUpThatHill.git`。
- `upstream`：原作者及课程仓库，`https://github.com/harrygcoppock/RunningUpThatHill.git`。

个人 `main` 包含本中文说明。以后准备课程实验时，**从最新的 `upstream/main` 新建分支**，这样实验 PR 不会带入个人文档：

```powershell
git fetch upstream
git switch -c experiment/my-first-change upstream/main
```

在新分支中只做一个小改动，记录基线与改动后的结果，然后检查将提交给上游的文件列表：

```powershell
git diff --name-only upstream/main...HEAD
git status --short
```

第一条命令只显示已经提交的差异，第二条用于发现尚未提交的改动。提交完成后，第一条命令的输出应只包含允许修改的三个 Python 文件。

将实验分支推送到个人 fork：

```powershell
git push -u origin experiment/my-first-change
```

随后向 `harrygcoppock/RunningUpThatHill` 的 `main` 发起 PR，按原仓库模板填写改动、动机、机器配置和本地对比结果。结束实验、回到个人文档分支时，使用 `git switch main`。

## 第一次学习的建议

先跑通基线并读懂 `tokenizer.py → model.py → train.py → eval.py`。之后每次只尝试一个概念，例如注意力实现、数值精度或学习率策略，观察它如何影响训练速度、训练步数和验证集 bpb，再决定下一步。
