"""Training curves and Grad-CAM / attention visualization."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data import PetDataset, build_transforms, resolve_data_root
from src.models import build_model


class _SimpleGradCAM:
    """Minimal Grad-CAM via forward/backward hooks; no external dependencies."""

    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def __call__(self, input_tensor, class_idx=None):
        self.model.eval()
        self.model.zero_grad()
        output = self.model(input_tensor)
        if class_idx is None:
            class_idx = int(output.argmax(dim=1).item())
        output[:, class_idx].backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = cam.squeeze().cpu().numpy()
        return cam / (cam.max() + 1e-8)


def _overlay(rgb, cam):
    heat = plt.cm.jet(np.clip(cam, 0, 1))[..., :3]
    return 0.5 * rgb + 0.5 * heat


def plot_curves(metrics_path, output_dir):
    metrics = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    history = metrics["history"]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="val")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].legend()
    axes[1].plot(epochs, history["val_top1"], label="val top-1")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(output_dir / "curves.png", dpi=150)
    plt.close(figure)
    print("Saved curves to " + str(output_dir / "curves.png"))


def grad_cam(config, checkpoint_path, split, data_root, splits_dir,
             output_dir, num_images=10, device=None):
    """Grad-CAM for CNN models; attention-rollout style map for ViT models."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits_dir = Path(splits_dir)
    root = resolve_data_root(data_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(
        config["model"]["name"], num_classes=config.get("num_classes", 37),
        pretrained=False, lora=config.get("lora"),
    )
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    model.to(device)

    dataset = PetDataset(splits_dir / (split + ".csv"), root, None)
    transform = build_transforms(model, int(config.get("img_size", 224)), train=False)

    is_vit = "vit" in config["model"]["name"].lower()
    if not is_vit:
        target = model.layer4[-1] if hasattr(model, "layer4") else model.blocks[-1]
        cam = _SimpleGradCAM(model, target)

    from PIL import Image
    selected = np.linspace(0, len(dataset) - 1, num=min(num_images, len(dataset)), dtype=int)
    for number, index in enumerate(selected):
        path = root / dataset.paths[index]
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        tensor = transform(Image.fromarray((rgb * 255).astype(np.uint8))).unsqueeze(0)

        if is_vit:
            with torch.no_grad():
                features = model.forward_features(tensor.to(device))
            side = int(np.sqrt(features.shape[1] - 1))
            heat = torch.sigmoid(features[:, 1:, :].mean(dim=-1))
            heat = heat.reshape(1, 1, side, side)
        else:
            grayscale = cam(tensor.to(device))
            heat = torch.from_numpy(grayscale).unsqueeze(0).unsqueeze(0)

        resized = torch.nn.functional.interpolate(
            heat, size=(int(rgb.shape[0]), int(rgb.shape[1])), mode="bilinear",
            align_corners=False,
        ).squeeze().cpu().numpy()
        if not is_vit:
            rendered = _overlay(rgb, resized)
            Image.fromarray((rendered * 255).astype(np.uint8)).save(
                output_dir / "cam_{:02d}.png".format(number))
        else:
            figure, axes = plt.subplots(1, 2, figsize=(8, 4))
            axes[0].imshow(rgb)
            axes[0].set_title("original")
            axes[1].imshow(rgb)
            axes[1].imshow(resized, cmap="jet", alpha=0.5)
            axes[1].set_title("attention")
            for axis in axes:
                axis.axis("off")
            figure.tight_layout()
            figure.savefig(output_dir / "attn_{:02d}.png".format(number), dpi=120)
            plt.close(figure)

    print("Saved {} visualizations to {}".format(num_images, output_dir))
