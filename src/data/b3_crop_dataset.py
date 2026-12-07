"""
B3 Crop Dataset — src/data/b3_crop_dataset.py

Dataset for training the 9-class atomic action classifier on player crops (B3 Part A).
Loads pre-cached 224x224 crops directly from disk for maximum GPU throughput.
"""

import os
import json
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD  = [0.229, 0.224, 0.225]


def get_crop_transforms(split: str) -> T.Compose:
    """
    Returns data augmentations for player crops.
    Note: RandomHorizontalFlip is safe for individual actor actions!
    A player spiking or setting remains a spiking/setting actor when flipped.
    """
    if split == "train":
        return T.Compose([
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(degrees=10),
            T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2),
            T.ToTensor(),
            T.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ])
    else:
        return T.Compose([
            T.ToTensor(),
            T.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ])


class B3CropDataset(Dataset):
    """
    Loads pre-extracted 224x224 player crops and their atomic action labels (0..8).
    """

    def __init__(self, json_path: str, split: str = "train"):
        assert split in ("train", "val", "test"), f"Invalid split: {split}"
        with open(json_path, "r") as f:
            self.records = json.load(f)

        self.split = split
        self.transform = get_crop_transforms(split)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        img_path = rec["crop_path"]

        # If cached file exists, load directly
        img = Image.open(img_path).convert("RGB")
        tensor = self.transform(img)
        label = torch.tensor(rec["action_id"], dtype=torch.long)

        return tensor, label


def build_crop_dataloader(
    json_path: str,
    split: str,
    batch_size: int = 64,
    num_workers: int = 4,
    pin_memory: bool = True
) -> DataLoader:
    dataset = B3CropDataset(json_path, split)
    shuffle = (split == "train")

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=(split == "train")
    )


if __name__ == "__main__":
    loader = build_crop_dataloader("data/annotations/b3_crops_cached_train.json", "train", batch_size=8, num_workers=0)
    imgs, labels = next(iter(loader))
    print(f"B3CropDataset smoke-test:")
    print(f"  imgs shape  : {imgs.shape}")
    print(f"  labels      : {labels.tolist()}")
    print("✅ Smoke test passed!")
