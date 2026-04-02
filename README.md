# Driver Distraction Detection with CLIP

基于 CLIP 视觉语言模型的分心驾驶检测系统，实现从零样本推理到动态提示学习的完整技术路线。

## 项目概述

本项目实现了以下三个核心模型：

1. **CLIP Zero-Shot**: 使用预训练 CLIP 模型进行零样本分类
2. **CoOp**: 上下文优化提示学习（Context Optimization）
3. **CoCoOp**: 条件上下文优化提示学习（Conditional Context Optimization）

## 项目结构

```
DriverDistractionCLIP/
├── configs/               # 配置文件
│   └── default.yaml      # 默认配置
├── data/                  # 数据处理模块
│   ├── dataset.py        # 数据集类
│   └── transforms.py     # 数据增强
├── models/               # 模型定义
│   ├── clip_zero_shot.py # CLIP 零样本
│   ├── coop.py           # CoOp 模型
│   └── cocoop.py         # CoCoOp 模型
├── engine/               # 训练引擎
│   ├── trainer.py        # 训练循环
│   └── evaluator.py      # 评估函数
├── utils/                # 工具函数
│   ├── logger.py         # 日志
│   └── metrics.py        # 评估指标
├── scripts/              # 执行脚本
│   ├── download_dataset.py    # 数据集下载
│   ├── run_clip_baseline.py  # CLIP 基线评估
│   ├── train_coop.py          # CoOp 训练
│   └── train_cocoop.py        # CoCoOp 训练
├── outputs/              # 输出目录
│   ├── checkpoints/      # 模型检查点
│   └── logs/             # 训练日志
└── requirements.txt      # 依赖包
```

## 环境配置

### 1. 创建 Python 环境

```bash
# 使用 conda (推荐)
conda create -n driver_clip python=3.9
conda activate driver_clip

# 或使用 venv
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或
venv\Scripts\activate  # Windows
```

### 2. 安装依赖

```bash
# 安装 PyTorch (根据你的 CUDA 版本选择)
# CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 或 CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 或 CPU 版本
pip install torch torchvision

# 安装其他依赖
pip install -r requirements.txt
```

### 3. 配置 Weights & Biases

```bash
# 安装 wandb (已包含在 requirements.txt 中)
pip install wandb

# 登录 wandb
wandb login
# 在浏览器中打开显示的链接，复制 API Key 并粘贴
```

如果不想使用 wandb，可以在 `configs/default.yaml` 中设置 `wandb.enabled: false`。

## 数据集准备

### 方法 1: 自动下载（推荐）

```bash
# 1. 安装 Kaggle API
pip install kaggle

# 2. 配置 Kaggle 凭证
# 访问 https://www.kaggle.com/account
# 点击 "Create New API Token"
# 将下载的 kaggle.json 放到:
#   - Linux/Mac: ~/.kaggle/kaggle.json
#   - Windows: C:\Users\<username>\.kaggle\kaggle.json

# Linux/Mac 需要设置权限
chmod 600 ~/.kaggle/kaggle.json

# 3. 运行下载脚本
python scripts/download_dataset.py
```

### 方法 2: 手动下载

1. 访问 [State Farm Distracted Driver Detection](https://www.kaggle.com/c/state-farm-distracted-driver-detection/data)
2. 下载数据集
3. 解压到 `datasets/state_farm/` 目录
4. 运行脚本创建训练/验证集划分：

```bash
python scripts/download_dataset.py
```

### 数据集结构

下载并处理后，数据集结构如下：

```
datasets/state_farm/
├── train/
│   ├── c0/  # 安全驾驶
│   ├── c1/  # 右手打字
│   ├── c2/  # 右手打电话
│   ├── c3/  # 左手打字
│   ├── c4/  # 左手打电话
│   ├── c5/  # 调收音机
│   ├── c6/  # 喝饮料
│   ├── c7/  # 拿后面的东西
│   ├── c8/  # 整理头发和化妆
│   └── c9/  # 和其他乘客说话
└── val/
    ├── c0/
    ├── c1/
    ...
    └── c9/
```

## 使用方法

### 1. CLIP 零样本基线

评估预训练 CLIP 模型的零样本性能：

```bash
python scripts/run_clip_baseline.py
```

这将测试多个提示模板并报告最佳结果。

### 2. 训练 CoOp

训练 CoOp 模型（静态提示学习）：

```bash
python scripts/train_coop.py
```

可以在 `configs/default.yaml` 中调整超参数：
- `coop.n_ctx`: 上下文向量长度（默认 4）
- `coop.learning_rate`: 学习率（默认 0.002）
- `coop.epochs`: 训练轮数（默认 100）
- `coop.batch_size`: 批次大小（默认 32）

### 3. 训练 CoCoOp

训练 CoCoOp 模型（动态提示学习）：

```bash
python scripts/train_cocoop.py
```

可以在 `configs/default.yaml` 中调整超参数：
- `cocoop.n_ctx`: 上下文向量长度（默认 4）
- `cocoop.meta_net_hidden_dim`: Meta-Net 隐藏层维度（默认 128）
- `cocoop.learning_rate`: 学习率（默认 0.001）
- `cocoop.epochs`: 训练轮数（默认 100）
- `cocoop.batch_size`: 批次大小（默认 32）

## 配置说明

主要配置文件：`configs/default.yaml`

### 数据配置

```yaml
data:
  root_dir: "./datasets/state_farm"  # 数据集根目录
  num_classes: 10                     # 类别数
  samples_per_class:
    train: 50   # 每类训练样本数 (-1 表示使用全部)
    val: 20     # 每类验证样本数 (-1 表示使用全部)
```

### CLIP 配置

```yaml
clip:
  model_name: "ViT-B/32"  # 可选: "RN50", "RN101", "ViT-B/32", "ViT-B/16"
  device: "cuda"           # "cuda" 或 "cpu"
```

### 提示模板配置

```yaml
prompt:
  templates:
    - "a photo of a driver {}"
    - "driver behavior: {}"
    - "distracted driving: {}"
  template_idx: 0  # 使用哪个模板
```

### WandB 配置

```yaml
wandb:
  enabled: true                              # 是否启用 wandb
  project: "driver-distraction-detection"    # 项目名称
  entity: null                               # 你的 wandb 用户名/团队
```

## 实验结果

### 预期性能

| 方法 | 准确率 | 训练时间 | 可学习参数 |
|------|--------|----------|-----------|
| CLIP 零样本 | ~45-55% | 0 | 0 |
| CoOp (ctx=4) | ~70-80% | ~10 min | ~2K |
| CoOp (ctx=16) | ~75-85% | ~15 min | ~8K |
| CoCoOp (ctx=4) | ~80-90% | ~20 min | ~10K |

*注：实际性能取决于数据集大小、训练配置和硬件*

### 查看实验结果

1. **WandB Dashboard**: 访问 https://wandb.ai 查看实时训练曲线
2. **本地日志**: 查看 `outputs/logs/` 目录
3. **模型检查点**: 保存在 `outputs/checkpoints/` 目录

## 快速开始示例

### 小数据集快速实验

如果想快速验证流程，可以使用小数据集：

1. 修改 `configs/default.yaml`：

```yaml
data:
  samples_per_class:
    train: 50   # 每类 50 张
    val: 20     # 每类 20 张

coop:
  epochs: 50    # 减少训练轮数
  batch_size: 32

cocoop:
  epochs: 50
  batch_size: 32
```

2. 运行实验：

```bash
# CLIP 基线 (~2 分钟)
python scripts/run_clip_baseline.py

# CoOp 训练 (~5 分钟)
python scripts/train_coop.py

# CoCoOp 训练 (~10 分钟)
python scripts/train_cocoop.py
```

### 完整数据集训练

使用完整数据集：

1. 修改 `configs/default.yaml`：

```yaml
data:
  samples_per_class:
    train: -1   # 使用全部数据
    val: -1

coop:
  epochs: 100
  batch_size: 32

cocoop:
  epochs: 100
  batch_size: 32
```

2. 运行训练（需要更长时间）

## 常见问题

### 1. CUDA 内存不足

如果遇到 CUDA OOM 错误，尝试：
- 减小批次大小：修改 `batch_size` 为 16 或 8
- 使用更小的 CLIP 模型：改用 `RN50` 而不是 `ViT-B/32`
- 减少 workers：设置 `num_workers: 0`

### 2. WandB 登录问题

如果无法登录 wandb：
- 在配置中禁用：`wandb.enabled: false`
- 或使用离线模式：`wandb offline`

### 3. 数据集下载失败

如果 Kaggle API 下载失败：
- 检查 kaggle.json 是否正确配置
- 手动下载数据集并解压到指定目录
- 运行 `python scripts/download_dataset.py` 创建划分

### 4. 导入错误

如果遇到模块导入错误：
- 确保在项目根目录运行脚本
- 或设置 PYTHONPATH：`export PYTHONPATH=$PYTHONPATH:$(pwd)`

## 技术细节

### CoOp 原理

CoOp 将手工设计的提示替换为可学习的上下文向量：

```
原始提示: "a photo of a driver [CLASS]"
CoOp 提示: [V1] [V2] [V3] [V4] [CLASS]
```

其中 `[V1]`, `[V2]`, `[V3]`, `[V4]` 是可学习的向量。

### CoCoOp 原理

CoCoOp 在 CoOp 基础上引入条件机制，使上下文向量依赖于输入图像：

```
CoOp:   Vi (静态)
CoCoOp: Vi(x) = Vi + π(x)
```

其中 `π(x)` 由 Meta-Net 根据图像特征生成。

### 关键创新点

1. **轻量级微调**: 只优化少量上下文向量（~2K-10K 参数）
2. **保留预训练知识**: CLIP 编码器完全冻结
3. **动态适应**: CoCoOp 根据输入动态调整提示
4. **泛化能力**: 在新类别上表现优于传统微调

## 引用

如果使用本项目，请引用以下论文：

```bibtex
@inproceedings{zhou2022coop,
  title={Learning to Prompt for Vision-Language Models},
  author={Zhou, Kaiyang and Yang, Jingkang and Loy, Chen Change and Liu, Ziwei},
  booktitle={IJCV},
  year={2022}
}

@inproceedings{zhou2022cocoop,
  title={Conditional Prompt Learning for Vision-Language Models},
  author={Zhou, Kaiyang and Yang, Jingkang and Loy, Chen Change and Liu, Ziwei},
  booktitle={CVPR},
  year={2022}
}
```

## 许可证

本项目仅供学习和研究使用。

## 联系方式

如有问题，请提交 Issue 或联系项目维护者。
