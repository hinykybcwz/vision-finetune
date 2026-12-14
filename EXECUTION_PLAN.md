# 三天极限执行手册（Kaggle 免费 T4，零成本）

目标：3 天内跑通 V1–V4 完整链路并提交报告。
策略：代码已全部生成，你只需「上传 → 敲命令 → 下载结果 → 写报告」。

## 阅读前必知：三处与任务说明的偏差

本方案为了 3 天完成做了以下妥协，**必须在报告中如实写明**，否则属于学术不诚信：

1. V1 从 100 epoch 降到 40 epoch，单种子。
2. V2/V3/V4 单种子；V4 的 r=4/r=16 只跑 3 epoch 看趋势，完整对比只有 r=8。
3. 主干从 ViT-B/16 降为 ViT-S/16（任务说明附录允许的低显存替代）。

这些妥协要在报告里解释原因（无独显 + 免费算力时长限制），**不要隐瞒，也不要写成完成了 3 种子**。

## Day 1（6–8 小时）：代码落地 + Kaggle 跑通

### 上午（本地，1 小时）

1. 确认项目目录结构：
   ```
   vision-finetune/
     configs/        v1.yaml v2.yaml v3.yaml v4.yaml
     src/            data.py models.py train.py evaluate.py visualize.py predict.py
     scripts/        make_splits.py eda.py v2_linear_probe.py kaggle_check.py
     splits/         train.csv val.csv test.csv summary.json
     run_experiment.py
     requirements.txt
     EXECUTION_PLAN.md
   ```

2. 把 **整个 `vision-finetune` 文件夹**（含 splits，不含 data 和 outputs）压缩为 `vision-finetune.zip`。
   数据不上传，用 Kaggle 官方数据集。

### 下午（Kaggle，4–6 小时）

1. 注册 Kaggle，在 Account 页面完成**手机号验证**（不验证无法开 GPU）。
2. 新建 Notebook：New → Notebook → 右侧 Settings → Accelerator 选 **T4 GPU**。
3. 第一个 cell 安装依赖并解压代码：
   ```python
   !pip install -q timm peft pytorch-grad-cam pyyaml scikit-learn
   !unzip -o /kaggle/input/your-uploaded-dataset/vision-finetune.zip -d /kaggle/working/
   %cd /kaggle/working/vision-finetune
   ```
   注：`your-uploaded-dataset` 换成你上传 zip 后 Kaggle 显示的数据集 slug。
4. 添加官方数据集：右侧 Add Data → 搜索 "Oxford IIIT Pet"，选带 `images/` 目录的那个（常见 slug: `oxford-iiit-pet`）。
5. 环境自检 cell（**必须跑，路径错了后面全废**）：
   ```python
   !python scripts/kaggle_check.py
   ```
   看到 `READY` 才能继续。若报 MISSING，检查 `Add Data` 的数据集路径，或手动指定：
   ```python
   import sys, os
   os.environ["PET_DATA_ROOT"] = "/kaggle/input/实际路径"
   ```
6. 冒烟测试（epoch=1，确认不 OOM、不报错）：
   ```python
   !python run_experiment.py train --config configs/v1.yaml --out outputs/smoke_v1 --epochs 1
   !python run_experiment.py train --config configs/v3.yaml --out outputs/smoke_v3 --epochs 1
   ```
   两个都跑通，Day 1 结束。

### 关键设置（务必保留）

- Notebook 里所有训练命令都要**每轮存 checkpoint**，代码已实现，无需改动。
- 每跑完一个实验立刻下载 `metrics.json` 和 `checkpoint_best.pth` 到本地备份。
- Kaggle 会话空闲会释放，但 `checkpoint_last.pth` 支持续训：
  ```python
  !python run_experiment.py train --config configs/v3.yaml --out outputs/v3 --resume outputs/v3/checkpoint_last.pth
  ```



## Day 2（全天挂机）：四组实验收割

按顺序在同一个 Notebook 里跑（每个 cell 跑完再跑下一个）。

### 1. V1 ResNet-18（约 1.5 小时）
```python
!python run_experiment.py train --config configs/v1.yaml --out outputs/v1
```

### 2. V2 线性探测（约 20 分钟，本地 CPU 也能跑）
Kaggle 上跑（带 GPU 抽特征更快）：
```python
!python scripts/v2_linear_probe.py --pooling cls --out outputs/v2_probe
!python scripts/v2_linear_probe.py --pooling mean --out outputs/v2_probe
```
产出 `metrics_cls.json` / `metrics_mean.json`，对应任务要求的 CLS vs patch 平均池化对比。

### 3. V3 全量微调（约 1.5 小时）
```python
!python run_experiment.py train --config configs/v3.yaml --out outputs/v3
```
若 OOM：把 `configs/v3.yaml` 里 `batch_size` 改成 16、`accumulation_steps` 改成 4，有效 batch 仍是 64。

### 4. V4 LoRA（约 2 小时）
```python
!python run_experiment.py train --config configs/v4.yaml --out outputs/v4_r8 --lora-r 8
!python run_experiment.py train --config configs/v4.yaml --out outputs/v4_r4 --lora-r 4 --epochs 3
!python run_experiment.py train --config configs/v4.yaml --out outputs/v4_r16 --lora-r 16 --epochs 3
```

### 5. 收割（每天结束前做一次）
下载到本地 `outputs/` 对应目录：
- `checkpoint_best.pth`、`metrics.json`（每组都有）
- V4 的 `adapter/` 文件夹（merge_and_unload 演示要用）
- V2 的 `metrics_cls.json`、`metrics_mean.json`、特征缓存 `.npz`（可选，较大）

下载方法：Notebook 左侧文件浏览器右键 Download，或打 zip：
```python
!zip -r /kaggle/working/results.zip outputs -x '*.npz'
```
然后从文件浏览器下载 `results.zip`。



## Day 3（6 小时）：本地后处理 + 报告

### 上午（2 小时）：曲线 + Grad-CAM

1. 把下载的 `results.zip` 解压到本地项目目录，确保 `outputs/v1` 等路径存在。
2. 生成四组曲线：
   ```bash
   python run_experiment.py curves --metrics outputs/v1/metrics.json --out outputs/v1
   python run_experiment.py curves --metrics outputs/v3/metrics.json --out outputs/v3
   python run_experiment.py curves --metrics outputs/v4_r8/metrics.json --out outputs/v4_r8
   ```
3. 测试集评估（**只在最后跑一次**，用 test split）：
   ```bash
   python run_experiment.py eval --config configs/v1.yaml --ckpt outputs/v1/checkpoint_best.pth --out outputs/v1 --split test
   python run_experiment.py eval --config configs/v3.yaml --ckpt outputs/v3/checkpoint_best.pth --out outputs/v3 --split test
   python run_experiment.py eval --config configs/v4.yaml --ckpt outputs/v4_r8/checkpoint_best.pth --out outputs/v4_r8 --split test
   ```
   每组产出 `metrics_eval.json`（top1/top5/macro-F1/猫狗判错率/混淆矩阵）和 `wrong_predictions.json`。
4. Grad-CAM（V1 ResNet）与注意力图（V3 ViT）：
   ```bash
   python -c "from src.visualize import grad_cam; import yaml; grad_cam(yaml.safe_load(open('configs/v1.yaml',encoding='utf-8')),'outputs/v1/checkpoint_best.pth','test',None,'splits','outputs/v1/cam',10)"
   ```

### 下午（2 小时）：错分分析 + predict.py

1. 打开 `outputs/v1/wrong_predictions.json`，挑 20 张错图，对照 `class_counts.csv` 和 `confusing_pairs.md` 归纳错误类型（相似品种、遮挡、多只同框、标注可疑）。
2. 验证 predict.py（含 LoRA 合并）：
   ```bash
   python src/predict.py --config configs/v4.yaml --ckpt outputs/v4_r8/checkpoint_best.pth --input 单张图片路径 --splits-dir splits --merge-lora
   ```

### 晚上（2 小时）：写报告

填入报告的核心对比表（从各目录 `metrics_eval.json` 抄数字）：

| 模型 | top-1 | top-5 | macro-F1 | 可训练参数 | 峰值显存 | epochs/seeds |
|---|---|---|---|---|---|---|
| V1 ResNet-18 scratch | | | | 11.2M | | 40 / 1 |
| V2 ViT-S linear (CLS) | | | | 37+头 | | - / 1 |
| V2 ViT-S linear (mean) | | | | 37+头 | | - / 1 |
| V3 ViT-S full FT | | | | 22M | | 15 / 1 |
| V4 ViT-S LoRA r=8 | | | | ~0.1M | | 15 / 1 |

回答三个问题：
1. 预训练提升多少 → 对比 V1 与 V3 的 top-1。
2. 解冻主干值不值 → 对比 V2 与 V3。
3. LoRA 用多少参数和显存达到全量微调的多少精度 → 对比 V4 与 V3。

**报告必须写的限制说明（可直接引用）**：
> 受限于本地硬件（无独显）及免费算力时长，本次实验在 Kaggle 免费 T4（16GB）上完成。
> V1 训练 40 epoch（单种子），V2/V3/V4 训练 15 epoch（单种子），V4 的 r=4/r=16 仅跑 3 epoch 作趋势参考。
> 模型主干依据任务说明附录降维至 ViT-S/16，并使用 AMP 混合精度与梯度检查点。
> 因此本报告的数值不能与任务说明中 24GB 卡、3 种子、ViT-B/16 的验收线直接比较，仅作方法验证。

最后打包 Git 仓库（README、requirements.txt、configs、splits、scripts、src、outputs 中的指标与图，权重不入库）并推送。



## 避坑红线

1. **绝不本地训练 V1–V4**：i5-1135G7 跑一个 epoch 要数小时。本地只做评估、可视化、predict。
2. **Kaggle 路径**：`splits/*.csv` 里的 `image_path` 是相对路径，前面必须接官方数据集的 `images/` 所在目录；Day 1 的 `kaggle_check.py` 就是查这个。
3. **随时保存**：代码每 epoch 存 `checkpoint_last.pth`，断线后 `--resume` 续训；每天下载一次结果到本地。
4. **不要死磕 3 种子**：时间不够就单种子 + 如实说明，先保证完整链路跑通。
5. **测试集只评估一次**：调参和早停只用 val；Day 3 才用 test。
6. **V4 合并推理**：`--merge-lora` 会调用 `merge_and_unload()`，演示时确认 adapter 文件夹已下载到本地对应输出目录。
