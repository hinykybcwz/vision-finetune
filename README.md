# 视觉模型微调实验（Oxford-IIIT Pet）

37 类宠物细粒度分类的四组微调实验：从零训练、线性探测、全量微调、LoRA。完整分析与结论见 [`report.md`](report.md)。

## 目录结构

```
vision-finetune/
├── report.md            # 实验报告（主交付物）
├── report_data.md       # 实验数据汇总 + 错分清单
├── EXECUTION_PLAN.md    # Kaggle 三天冲刺操作手册
├── requirements.txt     # 依赖清单
├── run_experiment.py    # 统一入口：train / eval / curves
├── configs/             # v1–v4 四组实验配置（YAML）
│   ├── v1.yaml  v2.yaml  v3.yaml  v4.yaml
├── src/                 # 核心代码
│   ├── data.py          # 数据读取、划分、增强、timm 归一化
│   ├── models.py        # 模型构建、LoRA 注入
│   ├── train.py         # 训练循环：AMP、梯度累积、断点续训
│   ├── evaluate.py      # top-1/5、macro-F1、混淆矩阵、猫狗判错率
│   ├── visualize.py     # 训练曲线、Grad-CAM / 注意力图
│   └── predict.py       # top-3 推理 + LoRA merge_and_unload 演示
├── scripts/
│   ├── make_splits.py       # 分层划分（seed=42，从脚本位置推导路径）
│   ├── eda.py               # 数据探索与类别拼图
│   ├── v2_linear_probe.py   # 冻结特征 + sklearn，CLS vs mean
│   └── kaggle_check.py      # Kaggle 路径自检
├── splits/              # train.csv / val.csv / test.csv / summary.json
└── outputs/             # 各实验结果：metrics*.json、曲线、混淆矩阵、CAM 图
    └── eda/             # 类别统计、拼图、易混淆品种
```

数据集 Oxford-IIIT Pet 不入库，用 `scripts/` 里的脚本或 Kaggle 官方数据集获取。

## 环境

Python 3.10+，PyTorch 2.x，另需 `timm peft scikit-learn PyYAML matplotlib pandas tqdm`。

```bash
pip install -r requirements.txt
```

## 复现命令

```bash
# 1. 生成划分（可选，仓库已附带 splits/）
python scripts/make_splits.py            # seed=42，分层 10% 验证集

# 2. 训练（本地设 PET_DATA_ROOT 指向数据集根目录；Kaggle 见 EXECUTION_PLAN.md）
python run_experiment.py train --config configs/v1.yaml --out outputs/v1
python run_experiment.py train --config configs/v3.yaml --out outputs/v3
python run_experiment.py train --config configs/v4.yaml --out outputs/v4_r8 --lora-r 8

# LoRA r 消融
python run_experiment.py train --config configs/v4.yaml --out outputs/v4_r4 --lora-r 4 --epochs 3
python run_experiment.py train --config configs/v4.yaml --out outputs/v4_r16 --lora-r 16 --epochs 3

# V2 线性探测（冻结特征 + sklearn，无需 GPU）
python scripts/v2_linear_probe.py --pooling cls --out outputs/v2_probe
python scripts/v2_linear_probe.py --pooling mean --out outputs/v2_probe

# 3. 评估（测试集）
python run_experiment.py eval --config configs/v1.yaml \
    --ckpt outputs/v1/checkpoint_best.pth --out outputs/v1 --split test
```

## 主要结果

| 模型 | test top-1 | test top-5 | macro-F1 | 可训练参数 |
|---|---|---|---|---|
| V1 ResNet-18 从零 | 44.02% | 82.09% | 43.43% | 11.20M |
| V2 线性探测（CLS） | 92.50% | — | 92.42% | 仅线性头 |
| V3 ViT-S/16 全量微调 | 91.99% | 99.10% | 91.86% | 21.68M |
| **V4 LoRA r=8** | **93.65%** | **99.48%** | **93.54%** | **0.16M（0.74%）** |

三个核心结论：预训练贡献 +47.97 个点；冻结主干的线性探测不逊于全量微调；LoRA 用 0.74% 参数超过全量微调 1.66 点。单种子、缩减轮数等实验妥协已在 `report.md` 第 1.3 节如实声明。
