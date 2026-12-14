"""Model builders for V1-V4 (timm + peft)."""
from __future__ import annotations

import timm


def build_model(name, num_classes=37, pretrained=True, grad_checkpoint=False, lora=None):
    """Create a timm model, optionally enabling gradient checkpointing and LoRA.

    ``modules_to_save=["head"]`` keeps the classifier trainable under peft;
    without it LoRA experiments would only update adapters and the head would
    stay at its random initialization.
    """
    model = timm.create_model(name, pretrained=pretrained, num_classes=num_classes)
    if grad_checkpoint and hasattr(model, "set_grad_checkpointing"):
        model.set_grad_checkpointing(True)

    if lora and lora.get("enabled", False):
        from peft import LoraConfig, get_peft_model

        config = LoraConfig(
            r=int(lora.get("r", 8)),
            lora_alpha=int(lora.get("alpha", 16)),
            lora_dropout=float(lora.get("dropout", 0.1)),
            target_modules=list(lora.get("target_modules", ["qkv"])),
            modules_to_save=["head"],
            bias="none",
        )
        model = get_peft_model(model, config)
    return model


def freeze_backbone(model):
    """Freeze everything except the classification head (linear probing, V2)."""
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    head = getattr(model, "head", None)
    if head is None and hasattr(model, "base_model"):
        base = model.base_model
        inner = getattr(base, "model", base)
        head = getattr(inner, "head", None)
    if head is None:
        raise RuntimeError("Could not find a 'head' module to keep trainable")
    for parameter in head.parameters():
        parameter.requires_grad_(True)
    return model


def trainable_params(model):
    """Return (trainable, total) parameter counts."""
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return trainable, total
