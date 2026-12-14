#!/usr/bin/env python3
"""Generate stratified train/val/test splits for Oxford-IIIT Pet.

Stdlib only, fixed seed, reproducible.

Outputs (in --output-dir):
    train.csv, val.csv, test.csv, summary.json

CSV columns:
    image_id, image_path, label, class_name, species, breed_id, split

`image_path` is relative to --dataset-root, e.g. images/Abyssinian_100.jpg.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

FIELDS = ["image_id", "image_path", "label", "class_name", "species", "breed_id", "split"]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_ROOT = PROJECT_ROOT.parent / "data" / "oxford-iiit-pet"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "splits"


def read_annotations(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            image_id, label, species, breed_id = parts[:4]
            records.append(
                {
                    "image_id": image_id,
                    "image_path": f"images/{image_id}.jpg",
                    "label": int(label),
                    "class_name": image_id.rsplit("_", 1)[0],
                    "species": int(species),
                    "breed_id": int(breed_id),
                }
            )
    return records


def stratified_split(records: list[dict], val_frac: float, seed: int):
    by_class = defaultdict(list)
    for record in records:
        by_class[record["label"]].append(record)

    target_val = int(round(len(records) * val_frac))
    quotas: dict[int, int] = {}
    remainders: dict[int, float] = {}
    for label in sorted(by_class):
        exact = len(by_class[label]) * val_frac
        quotas[label] = int(exact)
        remainders[label] = exact - int(exact)
        if quotas[label] == 0 and len(by_class[label]) > 1:
            quotas[label] = 1

    total = sum(quotas.values())
    if total > target_val:
        order = sorted(quotas, key=lambda label: (remainders[label], -len(by_class[label]), label))
        step = 0
        while total > target_val:
            label = order[step % len(order)]
            if quotas[label] > 1:
                quotas[label] -= 1
                total -= 1
            step += 1
            if step > 10000:
                raise RuntimeError("Unable to balance validation quotas")
    elif total < target_val:
        order = sorted(quotas, key=lambda label: (-remainders[label], -len(by_class[label]), label))
        step = 0
        while total < target_val:
            label = order[step % len(order)]
            if quotas[label] < len(by_class[label]):
                quotas[label] += 1
                total += 1
            step += 1
            if step > 10000:
                raise RuntimeError("Unable to balance validation quotas")

    rng = random.Random(seed)
    train, val = [], []
    for label in sorted(by_class):
        items = list(by_class[label])
        rng.shuffle(items)
        cut = quotas[label]
        val.extend(items[:cut])
        train.extend(items[cut:])
    rng.shuffle(train)
    rng.shuffle(val)

    for record in train:
        record["split"] = "train"
    for record in val:
        record["split"] = "val"
    return train, val, quotas


def write_csv(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)


def count_by_class(records: list[dict]) -> dict[str, int]:
    counts = defaultdict(int)
    for record in records:
        counts[record["class_name"]] += 1
    return dict(sorted(counts.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-frac", type=float, default=0.10)
    args = parser.parse_args()

    annotations = args.dataset_root / "annotations"
    trainval = read_annotations(annotations / "trainval.txt")
    test = read_annotations(annotations / "test.txt")

    missing = [
        record["image_path"]
        for record in trainval + test
        if not (args.dataset_root / record["image_path"]).is_file()
    ]
    if missing:
        raise SystemExit(f"Missing {len(missing)} image files, first few: {missing[:5]}")

    train, val, quotas = stratified_split(trainval, args.val_frac, args.seed)
    for record in test:
        record["split"] = "test"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "train.csv", train)
    write_csv(args.output_dir / "val.csv", val)
    write_csv(args.output_dir / "test.csv", test)

    summary = {
        "dataset": "Oxford-IIIT Pet",
        "dataset_root": str(args.dataset_root),
        "seed": args.seed,
        "val_frac": args.val_frac,
        "source": {
            "trainval": str(annotations / "trainval.txt"),
            "test": str(annotations / "test.txt"),
        },
        "counts": {"train": len(train), "val": len(val), "test": len(test)},
        "num_classes": len({record["label"] for record in trainval}),
        "val_quota_per_class": {str(k): v for k, v in sorted(quotas.items())},
        "train_per_class": count_by_class(train),
        "val_per_class": count_by_class(val),
        "test_per_class": count_by_class(test),
        "note": "image_path is relative to dataset_root; test labels come from annotations/test.txt and are for final evaluation only.",
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"seed={args.seed} val_frac={args.val_frac}")
    print(f"train={len(train)} val={len(val)} test={len(test)}")
    print(f"output={args.output_dir}")


if __name__ == "__main__":
    main()
