import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# Allow running as: python scripts/extract_b4_features.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.b1_classifier import B1Classifier


SPLITS = ("train", "val", "test")
NUM_FRAMES = 10
CLASS_NAMES = [
    "r_set", "r_spike", "r-pass", "r_winpoint",
    "l_set", "l-spike", "l-pass", "l_winpoint",
]


def numeric_jpgs(folder: Path):
    files = [p for p in folder.glob("*.jpg") if p.stem.isdigit()]
    return sorted(files, key=lambda p: int(p.stem))


def sample_paths(folder: Path, num_frames: int = NUM_FRAMES):
    files = numeric_jpgs(folder)
    if len(files) < num_frames:
        raise RuntimeError(
            f"{folder} has only {len(files)} numeric JPG frames; "
            f"at least {num_frames} are required."
        )
    # Uniformly sample across the available frames, including both endpoints.
    indices = np.linspace(0, len(files) - 1, num_frames).round().astype(int)
    return [files[i] for i in indices]


class ClipFrames(Dataset):
    def __init__(self, annotation_path: Path, transform):
        with annotation_path.open("r", encoding="utf-8") as f:
            self.records = json.load(f)
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        folder = (PROJECT_ROOT / record["keyframe_path"]).parent
        paths = sample_paths(folder)
        frames = []
        for path in paths:
            with Image.open(path) as image:
                frames.append(self.transform(image.convert("RGB")))
        # [T, C, H, W]
        return torch.stack(frames), int(record["label"]), str(record["clip_id"])


def collate_clips(batch):
    frames = torch.stack([item[0] for item in batch])  # [B,T,C,H,W]
    labels = torch.tensor([item[1] for item in batch], dtype=torch.long)
    clip_ids = [item[2] for item in batch]
    return frames, labels, clip_ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/b1_resnet50_best.pth")
    parser.add_argument("--annotations", default="data/annotations")
    parser.add_argument("--output", default="data/features/b4")
    parser.add_argument("--batch-clips", type=int, default=4,
                        help="Number of clips per batch; 4 clips = 40 images.")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = PROJECT_ROOT / args.checkpoint
    output_dir = PROJECT_ROOT / args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model_state", ckpt)
    model = B1Classifier(num_classes=8, pretrained=False)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            "Checkpoint/model mismatch.\n"
            f"Missing keys: {missing[:10]}\nUnexpected keys: {unexpected[:10]}"
        )
    model.to(device).eval()

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    print(f"Device: {device}")
    print(f"B1 checkpoint: {checkpoint_path}")
    print(f"Checkpoint epoch: {ckpt.get('epoch')}; val_acc: {ckpt.get('val_acc')}")
    print(f"Saving features under: {output_dir}")

    for split in SPLITS:
        annotation_path = PROJECT_ROOT / args.annotations / f"b1_{split}.json"
        dataset = ClipFrames(annotation_path, transform)
        loader = DataLoader(
            dataset,
            batch_size=args.batch_clips,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=collate_clips,
        )

        all_features, all_labels, all_ids = [], [], []
        with torch.inference_mode():
            for batch_idx, (frames, labels, clip_ids) in enumerate(loader, start=1):
                b, t, c, h, w = frames.shape
                frames = frames.reshape(b * t, c, h, w).to(device, non_blocking=True)
                # B1Classifier.extract_features returns [N, 2048].
                features = model.extract_features(frames)
                if features.ndim != 2 or features.shape[1] != 2048:
                    raise RuntimeError(
                        f"Expected [N,2048] B1 features, got {tuple(features.shape)}. "
                        "Check src/models/b1_classifier.py."
                    )
                features = features.reshape(b, t, 2048).to(torch.float16).cpu()
                all_features.append(features)
                all_labels.append(labels)
                all_ids.extend(clip_ids)

                if batch_idx % 25 == 0 or batch_idx == len(loader):
                    print(f"[{split}] batch {batch_idx}/{len(loader)}")

        output_path = output_dir / f"b4_{split}.pt"
        payload = {
            "features": torch.cat(all_features, dim=0),  # float16 [N,10,2048]
            "labels": torch.cat(all_labels, dim=0),
            "clip_ids": all_ids,
            "class_names": CLASS_NAMES,
            "num_frames": NUM_FRAMES,
            "feature_dim": 2048,
            "b1_checkpoint": str(args.checkpoint),
        }
        torch.save(payload, output_path)
        print(
            f"Saved {output_path}: features={tuple(payload['features'].shape)}, "
            f"labels={tuple(payload['labels'].shape)}, dtype={payload['features'].dtype}"
        )


if __name__ == "__main__":
    main()
