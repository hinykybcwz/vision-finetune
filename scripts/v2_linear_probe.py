#!/usr/bin/env python3
"""V2 fast path: cache frozen ViT features, then fit sklearn LogisticRegression.

This avoids backpropagation entirely. On CPU it usually finishes in minutes
once features are cached; the cache can be reused for CLS vs mean-pool ablation.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import PetDataset, build_transforms, resolve_data_root  # noqa: E402
from src.models import build_model  # noqa: E402
import timm  # noqa: E402


def cache_features(split, data_root, splits_dir, model_name, pooling, device, batch_size):
    splits_dir = Path(splits_dir)
    model = timm.create_model(model_name, pretrained=True, num_classes=0)
    model.eval().to(device)
    config = timm.data.resolve_data_config({}, model=model)
    transform = build_transforms(model, 224, train=False)
    dataset = PetDataset(splits_dir / (split + ".csv"), resolve_data_root(data_root), transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    features, labels = [], []
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            if hasattr(model, "forward_features"):
                tokens = model.forward_features(images)
            else:
                tokens = model.forward_features(images)
            if tokens.ndim == 3:
                pooled = tokens[:, 0] if pooling == "cls" else tokens[:, 1:].mean(dim=1)
            else:
                pooled = tokens
            features.append(pooled.float().cpu().numpy())
            labels.append(targets.numpy())
    return np.concatenate(features), np.concatenate(labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--splits-dir", default=str(ROOT / "splits"))
    parser.add_argument("--out", default=str(ROOT / "outputs" / "v2_probe"))
    parser.add_argument("--model", default="vit_small_patch16_224.augreg_in21k_ft_in1k")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default=None)
    parser.add_argument("--pooling", choices=["cls", "mean"], default="cls")
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache_path = out / ("features_" + args.pooling + ".npz")

    if cache_path.is_file():
        data = np.load(cache_path)
        train_x, train_y = data["train_x"], data["train_y"]
        val_x, val_y = data["val_x"], data["val_y"]
        test_x, test_y = data["test_x"], data["test_y"]
        print("Loaded cached features from " + str(cache_path))
    else:
        splits = {}
        for split in ("train", "val", "test"):
            splits[split] = cache_features(split, args.data_root, args.splits_dir,
                                           args.model, args.pooling, device, args.batch_size)
            print("cached {}: {}".format(split, splits[split][0].shape))
        train_x, train_y = splits["train"]
        val_x, val_y = splits["val"]
        test_x, test_y = splits["test"]
        np.savez_compressed(cache_path, train_x=train_x, train_y=train_y,
                            val_x=val_x, val_y=val_y, test_x=test_x, test_y=test_y)

    classifier = LogisticRegression(max_iter=2000, C=1.0)
    classifier.fit(train_x, train_y)
    val_pred = classifier.predict(val_x)
    test_pred = classifier.predict(test_x)
    result = {
        "experiment": "v2_linear_probe",
        "pooling": args.pooling,
        "model": args.model,
        "val_top1": float(accuracy_score(val_y, val_pred)),
        "test_top1": float(accuracy_score(test_y, test_pred)),
        "test_macro_f1": float(f1_score(test_y, test_pred, average="macro", zero_division=0)),
    }
    (out / ("metrics_" + args.pooling + ".json")).write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
