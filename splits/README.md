# 数据划分文件

由 `../scripts/make_splits.py` 生成，随机种子固定为 **42**，从 trainval 中按类别分层抽取 **10%** 作为验证集。

| 文件 | 行数 | 说明 |
|---|---|---|
| `train.csv` | 3,312 | 训练集 |
| `val.csv` | 368 | 验证集，调参与早停只用这个 |
| `test.csv` | 3,669 | 测试集，只在最后评估一次 |
| `summary.json` | — | 种子、比例、每类数量等复现信息 |

校验结果：三个划分无重叠，合计 7,349 张，覆盖全部 37 类，且每张图片文件都存在。

## 列说明

| 列名 | 含义 |
|---|---|
| `image_id` | 图片基础名，不含扩展名 |
| `image_path` | 相对数据集根目录的路径，如 `images/Abyssinian_100.jpg` |
| `label` | 类别 ID，1–37 |
| `class_name` | 类别名，如 `Abyssinian` |
| `species` | 物种：1=猫，2=狗 |
| `breed_id` | 品种 ID |
| `split` | `train` / `val` / `test` |

数据集根目录：`E:\HuaweiMoveData\Users\48602\Desktop\研一课程\机器学习与深度学习\视觉微调\data\oxford-iiit-pet`。

## 读取示例

```python
import pandas as pd
from pathlib import Path

DATA_ROOT = Path(r"E:\HuaweiMoveData\Users\48602\Desktop\研一课程\机器学习与深度学习\视觉微调\data\oxford-iiit-pet")
SPLIT_DIR = Path(r"E:\HuaweiMoveData\Users\48602\Desktop\研一课程\机器学习与深度学习\视觉微调\vision-finetune\splits")

train = pd.read_csv(SPLIT_DIR / "train.csv")
val = pd.read_csv(SPLIT_DIR / "val.csv")
test = pd.read_csv(SPLIT_DIR / "test.csv")

image = DATA_ROOT / train.iloc[0]["image_path"]  # Path 对象可直接打开
```

注意：`torchvision.datasets.OxfordIIITPet(split="test")` 会把标签屏蔽成 -1；这里 `test.csv` 的 `label` 来自本地 `annotations/test.txt`，可用于最终测试评估。

## 重新生成

```bash
python scripts/make_splits.py
python scripts/make_splits.py --seed 2024 --val-frac 0.2
```

脚本只用标准库，不依赖 torch 或 pandas。重复运行同一组参数会得到完全一致的文件。
