#!/usr/bin/env python3
"""Run this first inside a Kaggle notebook to verify paths before training."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import resolve_data_root  # noqa: E402

print("Kaggle input directories:")
for path in sorted(Path("/kaggle/input").iterdir()) if Path("/kaggle/input").exists() else []:
    print("  ", path)

try:
    root = resolve_data_root()
except FileNotFoundError as error:
    print("ERROR:", error)
    raise SystemExit(1)

print("Using data root:", root)
print("Images dir exists:", (root / "images").is_dir())
image_count = sum(1 for _ in (root / "images").glob("*.jpg"))
print("Image files:", image_count)

for name in ("train.csv", "val.csv", "test.csv"):
    path = ROOT / "splits" / name
    if not path.is_file():
        print("MISSING split file:", path)
        continue
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    sample = rows[0]["image_path"]
    exists = (root / sample).is_file()
    print("{}: {} rows, sample {} -> {}".format(name, len(rows), sample, "OK" if exists else "MISSING"))
print("READY" if image_count > 7000 else "CHECK DATASET")
