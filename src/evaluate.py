"""Evaluate a trained checkpoint: top-1/top-5, macro-F1, confusion matrix."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from src.data import PetDataset, build_label_names, build_transforms, resolve_data_root
from src.models import build_model


@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    logits_all, labels_all = [], []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        with torch.no_grad():
            outputs = model(images)
        logits_all.append(outputs.float().cpu().numpy())
        labels_all.append(labels.numpy())
    return np.concatenate(logits_all), np.concatenate(labels_all)


def evaluate_split(config, checkpoint_path, split, data_root, splits_dir,
                   output_dir, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits_dir = Path(splits_dir)
    root = resolve_data_root(data_root)
    names = build_label_names(splits_dir)
    num_classes = config.get("num_classes") or len(names)

    model = build_model(
        config["model"]["name"], num_classes=num_classes, pretrained=False,
        grad_checkpoint=config["model"].get("grad_checkpointing", False),
        lora=config.get("lora"),
    )
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    model.to(device)

    transform = build_transforms(model, int(config.get("img_size", 224)), train=False)
    dataset = PetDataset(splits_dir / (split + ".csv"), root, transform)
    loader = DataLoader(dataset, batch_size=int(config["batch_size"]), shuffle=False,
                        num_workers=0, pin_memory=False)

    logits, labels = collect_predictions(model, loader, device)
    predictions = np.argmax(logits, axis=1)
    top1 = float((predictions == labels).mean())
    top5 = float(np.mean([
        label in np.argsort(row)[-5:].tolist() for row, label in zip(logits, labels)
    ]))
    macro_f1 = float(f1_score(labels, predictions, average="macro", zero_division=0))
    cm = confusion_matrix(labels, predictions, labels=list(range(num_classes)))
    report = classification_report(
        labels, predictions, labels=list(range(num_classes)),
        target_names=[names.get(i, str(i)) for i in range(num_classes)],
        output_dict=True, zero_division=0,
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    class_names = [names.get(i, str(i)) for i in range(num_classes)]
    wrong = []
    for index, (true, pred) in enumerate(zip(labels, predictions)):
        if true != pred:
            wrong.append({
                "image_path": dataset.paths[index],
                "true_label": int(true),
                "true_class": class_names[int(true)],
                "pred_label": int(pred),
                "pred_class": class_names[int(pred)],
                "confidence": float(np.exp(logits[index]).max() / np.exp(logits[index]).sum()),
            })
    (Path(output_dir) / "wrong_predictions.json").write_text(
        json.dumps(wrong, ensure_ascii=False, indent=2), encoding="utf-8")

    per_class = {
        class_names[i]: {"accuracy": float(cm[i].sum() and cm[i, i] / cm[i].sum()),
                         "f1": float(report[class_names[i]]["f1-score"]),
                         "support": int(cm[i].sum())}
        for i in range(num_classes)
    }
    cat_counter = {"cat": [0, 0], "dog": [0, 0]}
    species = [row for row in dataset.rows]
    for index, (true, pred) in enumerate(zip(labels, predictions)):
        key = "cat" if species[index].get("species") == "1" else "dog"
        cat_counter[key][0] += 1
        cat_counter[key][1] += int(true != pred)

    result = {
        "experiment": config.get("name", "experiment"),
        "split": split,
        "checkpoint": str(checkpoint_path),
        "top1": top1, "top5": top5, "macro_f1": macro_f1,
        "num_samples": int(len(labels)),
        "cat_dog_error_rate": {
            key: {"samples": value[0], "errors": value[1],
                  "error_rate": value[1] / value[0] if value[0] else 0.0}
            for key, value in cat_counter.items()
        },
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
    }
    (out_dir / "metrics_eval.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figure, axes = plt.subplots(figsize=(10, 10))
        image = axes.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        axes.set_title("Confusion matrix - " + split)
        axes.set_xticks(np.arange(num_classes))
        axes.set_yticks(np.arange(num_classes))
        axes.set_xticklabels(class_names, rotation=90, fontsize=6)
        axes.set_yticklabels(class_names, fontsize=6)
        figure.colorbar(image, ax=axes)
        figure.tight_layout()
        figure.savefig(out_dir / "confusion_matrix.png", dpi=150)
        plt.close(figure)
    except ImportError:
        print("matplotlib unavailable, skipped confusion matrix figure")

    print("split={} top1={:.4f} top5={:.4f} macro_f1={:.4f}".format(
        split, top1, top5, macro_f1))
    return result
