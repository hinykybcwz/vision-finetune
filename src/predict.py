"""Inference CLI: predict top-3 classes for an image or a folder of images."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data import build_label_names, build_transforms
from src.models import build_model


def load_model(config, checkpoint_path, device, merge_lora=False):
    model = build_model(
        config["model"]["name"], num_classes=config.get("num_classes", 37),
        pretrained=False, lora=None,
    )
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if merge_lora and config.get("lora", {}).get("enabled", False):
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, checkpoint_path.replace("checkpoint_best.pth", "adapter"))
        model = model.merge_and_unload()
    else:
        model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model


def predict(model, transform, paths, names, device, top_k=3):
    results = []
    with torch.no_grad():
        for path in paths:
            with Image.open(path) as image:
                tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
            logits = model(tensor).float().cpu().numpy()[0]
            probabilities = np.exp(logits) / np.exp(logits).sum()
            indices = np.argsort(probabilities)[-top_k:][::-1]
            results.append({
                "path": str(path),
                "top3": [
                    {"class": names.get(int(index), str(index)),
                     "confidence": float(probabilities[index])}
                    for index in indices
                ],
            })
    return results


def main():
    parser = argparse.ArgumentParser(description="Top-3 pet breed prediction")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True, help="image file or folder")
    parser.add_argument("--splits-dir", required=True)
    parser.add_argument("--merge-lora", action="store_true")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    names = build_label_names(args.splits_dir)
    model = load_model(config, args.checkpoint, device, args.merge_lora)
    transform = build_transforms(model, int(config.get("img_size", 224)), train=False)

    source = Path(args.input)
    paths = [source] if source.is_file() else sorted(
        p for p in source.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    results = predict(model, transform, paths, names, device, args.top_k)
    for item in results:
        print(item["path"])
        for entry in item["top3"]:
            print("  {:20s} {:.3f}".format(entry["class"], entry["confidence"]))
    Path("predictions.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
