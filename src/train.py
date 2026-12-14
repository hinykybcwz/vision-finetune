"""Training loop with AMP, gradient accumulation and resumable checkpoints."""
from __future__ import annotations

import json
import math
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data import PetDataset, build_label_names, build_transforms, resolve_data_root
from src.models import build_model, freeze_backbone, trainable_params


class NoopScaler:
    """CPU fallback so the same training code runs without CUDA."""

    def scale(self, loss):
        return loss

    def step(self, optimizer):
        optimizer.step()

    def update(self):
        pass

    def state_dict(self):
        return {}

    def load_state_dict(self, state):
        pass


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_amp(device):
    if device.type == "cuda":
        if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
            def ctx():
                return torch.amp.autocast(device_type="cuda", enabled=True)

            return ctx, torch.amp.GradScaler("cuda", enabled=True)
        def ctx():
            return torch.cuda.amp.autocast(enabled=True)

        return ctx, torch.cuda.amp.GradScaler(enabled=True)
    return nullcontext, NoopScaler()


def make_optimizer(model, optimizer_cfg):
    parameters = [p for p in model.parameters() if p.requires_grad]
    name = optimizer_cfg.get("name", "adamw").lower()
    lr = float(optimizer_cfg["lr"])
    weight_decay = float(optimizer_cfg.get("weight_decay", 0.0))
    if name == "sgd":
        return torch.optim.SGD(
            parameters, lr=lr, momentum=optimizer_cfg.get("momentum", 0.9),
            weight_decay=weight_decay, nesterov=True,
        )
    if name == "adamw":
        return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)
    raise ValueError("Unsupported optimizer: " + name)


def make_scheduler(optimizer, steps_per_epoch, total_epochs, scheduler_cfg):
    accum = int(scheduler_cfg.get("accumulation_steps", 1))
    total_steps = max(1, total_epochs * math.ceil(steps_per_epoch / accum))
    warmup = int(scheduler_cfg.get("warmup_epochs", 0) * steps_per_epoch / accum)

    def factor(step):
        if step < warmup:
            return float(step + 1) / max(1, warmup)
        progress = float(step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def train_one_epoch(model, loader, criterion, optimizer, scaler, scheduler,
                    device, accum, autocast_ctx):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss_sum, seen = 0.0, 0
    for index, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with autocast_ctx():
            outputs = model(images)
            loss = criterion(outputs, labels)
        scaler.scale(loss / accum).backward()
        if (index + 1) % accum == 0 or (index + 1) == len(loader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
        batch = labels.size(0)
        loss_sum += loss.item() * batch
        seen += batch
    return loss_sum / max(1, seen)


@torch.no_grad()
def validate(model, loader, device, autocast_ctx):
    model.eval()
    correct, seen, loss_sum = 0, 0, 0.0
    criterion = nn.CrossEntropyLoss()
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with autocast_ctx():
            outputs = model(images)
        loss_sum += criterion(outputs.float(), labels).item() * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        seen += labels.size(0)
    return loss_sum / max(1, seen), correct / max(1, seen)


def save_checkpoint(path, epoch, model, optimizer, scaler, history, config):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "history": history,
        "config": config,
    }
    torch.save(payload, path)
    if config.get("lora", {}).get("enabled", False) and hasattr(model, "save_pretrained"):
        model.save_pretrained(str(path.parent / "adapter"))


def run(args, config):
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    seed = args.seed if args.seed is not None else int(config.get("seed", 42))
    set_seed(seed)

    data_root = resolve_data_root(args.data_root)
    splits_dir = Path(args.splits_dir)
    label_names = build_label_names(splits_dir)
    num_classes = config.get("num_classes") or len(label_names)
    if not label_names:
        raise RuntimeError("No split CSV files found in " + str(splits_dir))

    model_cfg = config["model"]
    model = build_model(
        model_cfg["name"], num_classes=num_classes,
        pretrained=model_cfg.get("pretrained", True),
        grad_checkpoint=model_cfg.get("grad_checkpointing", False),
        lora=config.get("lora"),
    )
    if model_cfg.get("freeze_backbone", False):
        freeze_backbone(model)
    model.to(device)

    trainable, total = trainable_params(model)
    size = int(config.get("img_size", 224))
    train_tf = build_transforms(model, size, train=True,
                                use_randaug=config.get("randaug", True))
    eval_tf = build_transforms(model, size, train=False)

    train_set = PetDataset(splits_dir / "train.csv", data_root, train_tf)
    val_set = PetDataset(splits_dir / "val.csv", data_root, eval_tf)
    workers = int(config.get("num_workers", 2 if device.type == "cuda" else 0))
    batch = int(config["batch_size"])
    loader_args = dict(num_workers=workers, pin_memory=(device.type == "cuda"))
    train_loader = DataLoader(train_set, batch_size=batch, shuffle=True, **loader_args)
    val_loader = DataLoader(val_set, batch_size=batch, shuffle=False, **loader_args)

    optimizer = make_optimizer(model, config["optimizer"])
    epochs = args.epochs if args.epochs is not None else int(config["epochs"])
    scheduler = make_scheduler(optimizer, len(train_loader), epochs,
                               config.get("scheduler", {}))
    criterion = nn.CrossEntropyLoss(
        label_smoothing=float(config.get("label_smoothing", 0.0))
    )
    autocast_ctx, scaler = make_amp(device)
    accum = int(config.get("scheduler", {}).get("accumulation_steps", 1))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    history = {"train_loss": [], "val_loss": [], "val_top1": [], "lr": []}
    start_epoch = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint.get("scaler", {}))
        history = checkpoint.get("history", history)
        start_epoch = int(checkpoint["epoch"]) + 1
        print("Resumed from epoch {}".format(checkpoint["epoch"]))

    print("device={} model={} train={} val={} trainable={}/{:.2f}M accum={} amp={}".format(
        device.type, model_cfg["name"], len(train_set), len(val_set),
        trainable, total / 1e6, accum, device.type == "cuda"))

    best_top1 = max(history["val_top1"]) if history["val_top1"] else -1.0
    for epoch in range(start_epoch, epochs):
        started = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer,
                                     scaler, scheduler, device, accum, autocast_ctx)
        val_loss, val_top1 = validate(model, val_loader, device, autocast_ctx)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_top1"].append(val_top1)
        history["lr"].append(optimizer.param_groups[0]["lr"])
        save_checkpoint(out_dir / "checkpoint_last.pth", epoch, model,
                        optimizer, scaler, history, config)
        if val_top1 > best_top1:
            best_top1 = val_top1
            save_checkpoint(out_dir / "checkpoint_best.pth", epoch, model,
                            optimizer, scaler, history, config)
        metrics = {
            "experiment": config.get("name", "experiment"),
            "seed": seed,
            "model": model_cfg["name"],
            "epochs": epochs,
            "trainable_params": trainable,
            "total_params": total,
            "best_val_top1": best_top1,
            "history": history,
        }
        (out_dir / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        print("epoch {}/{} loss {:.4f} val_loss {:.4f} val_top1 {:.4f} {:.1f}s".format(
            epoch + 1, epochs, train_loss, val_loss, val_top1, time.time() - started))

    print("Done. Best val top-1: {:.4f}".format(best_top1))
    return out_dir
