"""
B1 Dataset — src/data/b1_dataset.py

Loads the middle keyframe image for each clip.
Returns (image_tensor, label) ready for ResNet-50 fine-tuning.

Key design decisions baked-in:
  • NO RandomHorizontalFlip  → l_xxx / r_xxx labels would swap sides
  • Resize(256) + RandomCrop(224) for train, CenterCrop(224) for val/test
  • ImageNet normalisation (standard for pretrained torchvision backbones)
"""

import json
import os
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T


# ─── ImageNet normalisation constants ─────────────────────────────────────────
_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD  = [0.229, 0.224, 0.225]


def get_transforms(split: str) -> T.Compose:
    """
    Returns the appropriate torchvision transform pipeline for each split.

    Args:
        split: one of 'train', 'val', 'test'

    Returns:
        T.Compose pipeline
    """
    if split == "train":
        return T.Compose([
            T.Resize(256),
            T.RandomCrop(224),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
            # ⛔ RandomHorizontalFlip intentionally OMITTED — l_ vs r_ label integrity
            T.ToTensor(),
            T.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ])
    else:  # val or test
        return T.Compose([
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ])


class B1Dataset(Dataset):
    """
    PyTorch Dataset for Baseline B1.

    Each sample = (keyframe_tensor [3, 224, 224], label [int])
    """

    def __init__(self, annotation_json: str, split: str):
        """
        Args:
            annotation_json: path to b1_train.json / b1_val.json / b1_test.json
            split:           'train', 'val', or 'test'  (controls augmentation)
        """
        assert split in ("train", "val", "test"), f"Invalid split: {split}"

        with open(annotation_json, "r") as f:
            self.records = json.load(f)

        self.split     = split
        self.transform = get_transforms(split)

    # ── Dataset interface ─────────────────────────────────────────────────────
    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]

        # Load keyframe as PIL RGB (handles JPEG decoding)
        img = Image.open(rec["keyframe_path"]).convert("RGB")
        img = self.transform(img)

        label = torch.tensor(rec["label"], dtype=torch.long)
        return img, label

    # ── Convenience ───────────────────────────────────────────────────────────
    def class_distribution(self) -> dict:
        """Returns {class_name: count} for this split."""
        from collections import Counter
        return dict(Counter(r["activity"] for r in self.records))


# ─── Factory: build DataLoader in one call ────────────────────────────────────
def build_dataloader(
    annotation_json : str,
    split           : str,
    batch_size      : int = 32,
    num_workers     : int = 4,
    pin_memory      : bool = True,
) -> DataLoader:
    """
    Creates a DataLoader for B1.

    Args:
        annotation_json : path to the JSON file for the desired split
        split           : 'train' | 'val' | 'test'
        batch_size      : samples per mini-batch
        num_workers     : parallel data-loading workers
        pin_memory      : set True when training on GPU

    Returns:
        torch.utils.data.DataLoader
    """
    dataset = B1Dataset(annotation_json, split)
    shuffle = (split == "train")

    loader = DataLoader(
        dataset,
        batch_size  = batch_size,
        shuffle     = shuffle,
        num_workers = num_workers,
        pin_memory  = pin_memory,
        drop_last   = (split == "train"),   # keeps batch sizes uniform during training
    )
    return loader


# ─── Quick smoke-test ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    ann_root = "data/annotations"
    for split in ["train", "val", "test"]:
        json_path = os.path.join(ann_root, f"b1_{split}.json")
        loader    = build_dataloader(json_path, split, batch_size=8, num_workers=0)

        imgs, labels = next(iter(loader))
        print(f"[{split:>5}]  imgs: {tuple(imgs.shape)}  "
              f"labels: {labels.tolist()}  "
              f"img range: [{imgs.min():.2f}, {imgs.max():.2f}]")

    print("\n✅ B1Dataset smoke-test passed!")
