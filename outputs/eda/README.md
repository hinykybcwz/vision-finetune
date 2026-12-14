# 阶段 1：数据探索结果

由 `scripts/eda.py` 生成，随机种子 42。结果可直接写进 `report.md` 的「数据划分与统计」部分。

## 文件

| 文件 | 说明 |
|---|---|
| `image_stats.csv` | 7,349 张有标注图片的逐图统计：宽高、长宽比、图像模式、格式、文件大小 |
| `class_counts.csv` | 37 类的 train / val / test 数量 |
| `summary.json` | 汇总统计、分布直方图、数据质量问题清单 |
| `grid_all_classes.png` | 37 类 × 每类 4 张的总览拼图（仅从训练集抽样） |
| `grids/per_class/` | 37 个单独的 2×2 类别拼图 |
| `confusing_pairs.md` | 易混淆品种候选（平均颜色距离 + 经验列表） |

## 关键结论

- **完整性**：7,349 张图片全部成功解码，损坏图片 0 张；`train.csv` 3,312 / `val.csv` 368 / `test.csv` 3,669，无重叠，37 类全覆盖。
- **尺寸**：宽 114–3264（均值 437，中位数 500），高 103–2606（均值 391，中位数 375）。P10–P90 宽度 300–500、高度 290–500。
- **长宽比**：0.42–2.56，均值 1.17，中位数 1.33；分布集中在 1.25–1.5（2,811 张）和 ≥1.5（1,570 张），另有 1,268 张 <0.75，说明竖图也不少。固定输入 224 时会被拉伸/裁剪，需在报告中说明。
- **格式与模式**：7,345 张 JPEG、4 张 PNG；7,346 张 RGB、3 张 RGBA。非 RGB 文件为 `Abyssinian_5.jpg`、`Egyptian_Mau_14.jpg`、`Egyptian_Mau_186.jpg`，它们实际是 PNG（RGBA）。数据管道里统一用 `Image.open(...).convert("RGB")` 即可消除影响，不要按扩展名过滤或改名。
- **易混淆品种**：`confusing_pairs.md` 中的平均颜色距离只是廉价代理，训练完成后必须用真实混淆矩阵替换。

## 重新生成

脚本只用 Pillow 和标准库，兼容 Python 3.7：

```bash
/e/anacnonda9999/python.exe scripts/eda.py
```

Windows 原生路径写法：

```powershell
& "E:\anacnonda9999\python.exe" "E:\HuaweiMoveData\Users\48602\Desktop\研一课程\机器学习与深度学习\视觉微调\vision-finetune\scripts\eda.py"
```
