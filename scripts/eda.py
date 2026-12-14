#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 1 EDA for Oxford-IIIT Pet: statistics, data-quality checks, sample grids.

Requires Pillow (available in conda base python 3.7). Does not require torch/pandas.

Outputs in outputs/eda/:
    image_stats.csv       per-image size / mode / format / aspect ratio
    class_counts.csv      train/val/test counts per class
    summary.json          distribution summary and quality issues
    grid_all_classes.png  overview contact sheet (37 classes x 4 samples)
    grids/per_class/*.png one 2x2 grid per class
    confusing_pairs.md    candidate confusing pairs (mean-color proxy + curated)
"""
from __future__ import print_function

import csv
import json
import math
import os
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageStat

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT.parent / "data" / "oxford-iiit-pet"
SPLIT_DIR = PROJECT_ROOT / "splits"
OUT_DIR = PROJECT_ROOT / "outputs" / "eda"
SEED = 42

CELL_W, CELL_H, LABEL_H = 160, 120, 26
OVERVIEW_COLS = 5
BLOCK_W, BLOCK_H = CELL_W * 2 + 10, CELL_H * 2 + LABEL_H + 10


def read_split(name):
    rows = []
    with (SPLIT_DIR / name).open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append(row)
    return rows


def percentile(values, p):
    ordered = sorted(values)
    if not ordered:
        return None
    index = (len(ordered) - 1) * p
    low = int(index)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def make_thumb(path, width, height):
    with Image.open(path) as image:
        rgb = image.convert("RGB")
    rgb.thumbnail((width, height), Image.LANCZOS)
    canvas = Image.new("RGB", (width, height), "white")
    canvas.paste(rgb, ((width - rgb.width) // 2, (height - rgb.height) // 2))
    return canvas


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "grids" / "per_class").mkdir(parents=True, exist_ok=True)

    records = read_split("train.csv") + read_split("val.csv") + read_split("test.csv")
    print("records:", len(records))

    image_rows = []
    corrupt = []
    color_sums = defaultdict(lambda: [0.0, 0.0, 0.0, 0])

    for record in records:
        path = DATA_ROOT / record["image_path"]
        try:
            with Image.open(str(path)) as image:
                image.load()
                width, height = image.size
                mode = image.mode
                image_format = image.format
                small = image.convert("RGB").resize((16, 16))
                mean_rgb = ImageStat.Stat(small).mean
        except Exception as exc:  # noqa: BLE001 - any decode failure is a data issue
            corrupt.append(
                {
                    "image_id": record["image_id"],
                    "image_path": record["image_path"],
                    "error": str(exc),
                }
            )
            continue

        label = int(record["label"])
        accumulator = color_sums[label]
        accumulator[0] += mean_rgb[0]
        accumulator[1] += mean_rgb[1]
        accumulator[2] += mean_rgb[2]
        accumulator[3] += 1

        image_rows.append(
            {
                "image_id": record["image_id"],
                "image_path": record["image_path"],
                "split": record["split"],
                "label": label,
                "class_name": record["class_name"],
                "width": width,
                "height": height,
                "aspect_ratio": round(width / float(height), 4),
                "mode": mode,
                "format": image_format,
                "is_rgb": "1" if mode == "RGB" else "0",
                "file_size_bytes": path.stat().st_size,
            }
        )

    with (OUT_DIR / "image_stats.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = [
            "image_id", "image_path", "split", "label", "class_name", "width",
            "height", "aspect_ratio", "mode", "format", "is_rgb", "file_size_bytes",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(image_rows)

    # Class counts, keyed by class id so ordering is stable.
    class_counts = {}
    for record in records:
        label = int(record["label"])
        entry = class_counts.setdefault(
            label,
            {
                "label": label,
                "class_name": record["class_name"],
                "train": 0,
                "val": 0,
                "test": 0,
                "total": 0,
            },
        )
        entry[record["split"]] += 1
        entry["total"] += 1
    with (OUT_DIR / "class_counts.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = ["label", "class_name", "train", "val", "test", "total"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for label in sorted(class_counts):
            writer.writerow(class_counts[label])

    widths = [row["width"] for row in image_rows]
    heights = [row["height"] for row in image_rows]
    ratios = [row["aspect_ratio"] for row in image_rows]
    aspect_bins = Counter()
    for ratio in ratios:
        if ratio < 0.75:
            aspect_bins["<0.75"] += 1
        elif ratio < 1.0:
            aspect_bins["0.75-1.0"] += 1
        elif ratio < 1.25:
            aspect_bins["1.0-1.25"] += 1
        elif ratio < 1.5:
            aspect_bins["1.25-1.5"] += 1
        else:
            aspect_bins[">=1.5"] += 1

    def describe(values):
        return {
            "min": min(values),
            "max": max(values),
            "mean": round(statistics.mean(values), 2),
            "median": statistics.median(values),
            "p10": round(percentile(values, 0.10), 2),
            "p25": round(percentile(values, 0.25), 2),
            "p75": round(percentile(values, 0.75), 2),
            "p90": round(percentile(values, 0.90), 2),
        }

    non_rgb = [row for row in image_rows if row["is_rgb"] == "0"]
    non_jpeg = [row for row in image_rows if row["format"] != "JPEG"]
    summary = {
        "seed": SEED,
        "dataset_root": str(DATA_ROOT),
        "images_decoded": len(image_rows),
        "decode_failures": len(corrupt),
        "width": describe(widths),
        "height": describe(heights),
        "aspect_ratio": describe(ratios),
        "aspect_ratio_histogram": dict(sorted(aspect_bins.items())),
        "top_10_sizes": [
            {"size": "%dx%d" % size, "count": count}
            for size, count in Counter((row["width"], row["height"]) for row in image_rows).most_common(10)
        ],
        "format_counts": dict(Counter(row["format"] for row in image_rows)),
        "mode_counts": dict(Counter(row["mode"] for row in image_rows)),
        "non_rgb_count": len(non_rgb),
        "non_rgb_files": [row["image_path"] for row in non_rgb],
        "non_jpeg_count": len(non_jpeg),
        "non_jpeg_files": [row["image_path"] for row in non_jpeg],
        "corrupt_files": corrupt,
    }
    with (OUT_DIR / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    # Sample grids. Use only the training split so validation/test stay untouched.
    train_by_class = defaultdict(list)
    for row in image_rows:
        if row["split"] == "train":
            train_by_class[row["label"]].append(row)

    def sample_for(label):
        items = train_by_class[label]
        return random.Random(SEED + label).sample(items, min(4, len(items)))

    for label in sorted(class_counts):
        name = class_counts[label]["class_name"]
        canvas = Image.new("RGB", (CELL_W * 2, CELL_H * 2 + LABEL_H), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text(
            (6, 6),
            "%d: %s (train=%d)" % (label, name, class_counts[label]["train"]),
            fill="black",
        )
        for index, row in enumerate(sample_for(label)):
            thumb = make_thumb(DATA_ROOT / row["image_path"], CELL_W, CELL_H)
            x = (index % 2) * CELL_W
            y = LABEL_H + (index // 2) * CELL_H
            canvas.paste(thumb, (x, y))
        canvas.save(str(OUT_DIR / "grids" / "per_class" / ("%02d_%s.png" % (label, name))))

    labels = sorted(class_counts)
    overview_rows = int(math.ceil(len(labels) / float(OVERVIEW_COLS)))
    overview = Image.new("RGB", (OVERVIEW_COLS * BLOCK_W, overview_rows * BLOCK_H), "white")
    draw = ImageDraw.Draw(overview)
    for index, label in enumerate(labels):
        name = class_counts[label]["class_name"]
        block_x = (index % OVERVIEW_COLS) * BLOCK_W
        block_y = (index // OVERVIEW_COLS) * BLOCK_H
        draw.text((block_x + 6, block_y + 4), "%d: %s" % (label, name), fill="black")
        for cell_index, row in enumerate(sample_for(label)):
            thumb = make_thumb(DATA_ROOT / row["image_path"], CELL_W, CELL_H)
            x = block_x + (cell_index % 2) * CELL_W
            y = block_y + LABEL_H + (cell_index // 2) * CELL_H
            overview.paste(thumb, (x, y))
    overview.save(str(OUT_DIR / "grid_all_classes.png"))

    # Cheap visual-similarity proxy: distance between mean RGB vectors per class.
    centroids = {}
    for label, values in color_sums.items():
        count = values[3]
        centroids[label] = (values[0] / count, values[1] / count, values[2] / count)
    pairs = []
    for i, first in enumerate(labels):
        for second in labels[i + 1:]:
            a, b = centroids[first], centroids[second]
            distance = math.sqrt(sum((a[k] - b[k]) ** 2 for k in range(3)))
            pairs.append((distance, class_counts[first]["class_name"], class_counts[second]["class_name"]))
    pairs.sort()

    lines = [
        "# 易混淆品种候选",
        "",
        "## 说明",
        "",
        "下面第一部分是用「每类缩略图平均 RGB」距离算出的视觉相近候选，只是廉价代理指标，**不能替代真实混淆矩阵**。",
        "训练出模型后请用 `outputs/confusion_matrix` 更新这份列表，并把结果写进报告的错误分析。",
        "",
        "## 平均颜色最接近的 15 对",
        "",
        "| 类别 A | 类别 B | 平均 RGB 距离 |",
        "|---|---|---|",
    ]
    for distance, first, second in pairs[:15]:
        lines.append("| %s | %s | %.2f |" % (first, second, distance))
    lines.extend(
        [
            "",
            "## 需要注意的细粒度组合（基于品种外观经验）",
            "",
            "- american_pit_bull_terrier ↔ staffordshire_bull_terrier（同为短毛梗类，头部与体型接近）",
            "- english_cocker_spaniel ↔ english_setter（同为长耳猎犬，毛色相似）",
            "- British_Shorthair ↔ Russian_Blue / Persian（短毛猫，灰色系易混）",
            "- Birman ↔ Ragdoll（长毛猫，重点色相似）",
            "- Maine_Coon ↔ Persian（长毛猫，脸型与毛量接近）",
            "- Abyssinian ↔ Egyptian_Mau（短毛猫，斑点与身形接近）",
            "- pug ↔ shiba_inu（小型犬，面部褶皱与毛色在远距离易混）",
            "- chihuahua ↔ miniature_pinscher（小型短毛犬）",
            "",
            "本项目共 37 类：12 种猫 + 25 种狗；`species` 字段中 1=猫、2=狗。",
            "",
        ]
    )
    with (OUT_DIR / "confusing_pairs.md").open("w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))

    print("decoded:", len(image_rows), "corrupt:", len(corrupt))
    print("non_rgb:", len(non_rgb), "non_jpeg:", len(non_jpeg))
    print("output:", OUT_DIR)


if __name__ == "__main__":
    main()
