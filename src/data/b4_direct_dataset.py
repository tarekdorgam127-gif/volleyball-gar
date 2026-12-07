"""
B4 Direct Dataset — src/data/b4_direct_dataset.py

Dataset and DataLoader utilities for Baseline B4 Implementation #2 (Direct Network).
Loads raw frame sequences directly on-the-fly from disk.
"""

import json
import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


CLASS_NAMES = [
    "r_set", "r_spike", "r-pass", "r_winpoint",
    "l_set",  "l-spike", "l-pass",  "l_winpoint",
]


def numeric_jpgs(folder: Path) -> List[Path]:
    """Returns sorted numeric jpg files from folder."""
    files = [p for p in folder.glob("*.jpg") if p.stem.isdigit()]
    return sorted(files, key=lambda p: int(p.stem))


def sample_paths(folder: Path, num_frames: int = 10) -> List[Path]:
    """Uniformly samples num_frames paths from the clip folder."""
    files = numeric_jpgs(folder)
    if len(files) < num_frames:
        raise RuntimeError(
            f"{folder} has only {len(files)} numeric JPG frames; "
            f"at least {num_frames} required."
        )
    indices = np.linspace(0, len(files) - 1, num_frames).round().astype(int)
    return [files[i] for i in indices]


class B4DirectDataset(Dataset):
    """
    Dataset that loads raw frame sequences for each clip.

    Args:
        annotation_path: path to b1_*.json annotation file
        project_root   : base directory of the repository
        num_frames     : number of frames to sample per clip
        transform      : image torchvision transform
    """

    def __init__(
        self,
        annotation_path: str,
        project_root: str,
        num_frames: int = 10,
        transform=None,
    ):
        self.project_root = Path(project_root)
        self.num_frames = num_frames
        self.transform = transform

        with open(annotation_path, "r", encoding="utf-8") as f:
            self.records = json.load(f)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        record = self.records[idx]
        folder = (self.project_root / record["keyframe_path"]).parent
        paths = sample_paths(folder, num_frames=self.num_frames)

        frames = []
        for path in paths:
            with Image.open(path) as img:
                img_rgb = img.convert("RGB")
                if self.transform is not None:
                    frames.append(self.transform(img_rgb))
                else:
                    frames.append(transforms.ToTensor()(img_rgb))

        # Stack into tensor: (T, 3, H, W)
        frames_tensor = torch.stack(frames)
        label = int(record["label"])
        clip_id = str(record["clip_id"])
        return frames_tensor, label, clip_id


def collate_video_clips(batch):
    """
    Collates a list of (frames, label, clip_id) tuples into batched tensors.
    Returns:
        frames: (B, T, 3, H, W)
        labels: (B,)
        clip_ids: list of str
    """
    frames = torch.stack([item[0] for item in batch])
    labels = torch.tensor([item[1] for item in batch], dtype=torch.long)
    clip_ids = [item[2] for item in batch]
    return frames, labels, clip_ids


def get_direct_transforms(is_train: bool = False):
    """
    Standard ImageNet transforms.
    NOTE: RandomHorizontalFlip is NOT used because left vs right teams
    determine class labels (l_set vs r_set).
    """
    if is_train:
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])
    else:
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])
