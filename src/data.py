"""Data loading, transforms and dataset-root resolving.

Works both locally and on Kaggle. Each row of a split CSV stores ``image_path``
relative to the dataset root (e.g. ``images/Abyssinian_100.jpg``), so the same
CSV files can be reused after moving or uploading the project.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

import timm
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T


def resolve_data_root(explicit=None):
    """Return the first dataset root that actually contains an images/ folder."""
    candidates = []
    if explicit:
        candidates.append(explicit)
    env = os.environ.get("PET_DATA_ROOT")
    if env:
        candidates.append(env)
    candidates.extend(
        [
            "/kaggle/input/oxford-iiit-pet",
            "/kaggle/input/oxford-iiit-pet/data/oxford-iiit-pet",
            str(Path(__file__).resolve().parents[2] / "data" / "oxford-iiit-pet"),
        ]
    )
    for item in candidates:
        if item and (Path(item) / "images").is_dir():
            return Path(item)
    raise FileNotFoundError(
        "Cannot locate the dataset root. Pass --data-root or set PET_DATA_ROOT. "
        "Checked: " + ", ".join(str(c) for c in candidates if c)
    )


def read_split(csv_path):
    """Return (relative paths, integer labels, raw rows) from a split CSV.

    The CSV stores the dataset's original 1-based class ids; the classifier
    expects 0-based targets, so labels are shifted down by one here.
    """
    with open(csv_path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    paths = [row["image_path"] for row in rows]
    labels = [int(row["label"]) - 1 for row in rows]
    return paths, labels, rows


def build_label_names(splits_dir):
    """Build a 0-based label-id -> class-name mapping from the split CSV files."""
    names = {}
    for filename in ("train.csv", "val.csv", "test.csv"):
        path = Path(splits_dir) / filename
        if not path.is_file():
            continue
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                names[int(row["label"]) - 1] = row["class_name"]
    return dict(sorted(names.items()))


class PetDataset(Dataset):
    """Oxford-IIIT Pet dataset backed by a split CSV.

    ``PIL.Image.open(...).convert("RGB")`` is intentional: ten files in the
    original archive carry a .jpg extension but are actually PNG or GIF.
    """

    def __init__(self, csv_path, data_root, transform=None):
        self.root = Path(data_root)
        self.paths, self.labels, self.rows = read_split(csv_path)
        self.transform = transform
        missing = [p for p in self.paths if not (self.root / p).is_file()]
        if missing:
            raise FileNotFoundError(
                "{} images missing under {}, e.g. {}".format(
                    len(missing), self.root, missing[:3]
                )
            )

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.root / self.paths[index]) as image:
            image = image.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, self.labels[index]


def build_transforms(model, img_size=224, train=True, use_randaug=True):
    """Use timm's resolved mean/std and input size instead of hard-coded values."""
    config = timm.data.resolve_data_config({}, model=model)
    mean, std = config["mean"], config["std"]
    if train:
        operations = [
            T.RandomResizedCrop(img_size, scale=(0.65, 1.0)),
            T.RandomHorizontalFlip(),
        ]
        if use_randaug:
            operations.append(T.RandAugment(num_ops=2, magnitude=9))
        operations.extend([T.ToTensor(), T.Normalize(mean, std)])
        return T.Compose(operations)
    return T.Compose(
        [
            T.Resize(img_size + 32),
            T.CenterCrop(img_size),
            T.ToTensor(),
            T.Normalize(mean, std),
        ]
    )
