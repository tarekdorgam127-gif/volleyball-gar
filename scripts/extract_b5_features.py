"""
Extract B5 Player Tracklet Features (Extended T=16 Window) — scripts/extract_b5_features.py

Baseline B5 / B8 — Temporal Modeling on Player Crops.
Extracts 2048-dim ResNet-50 features and 9-dim atomic action probabilities
for every tracked player across 16 temporal frames using B3PersonClassifier.
Uses exact resolution normalization (1920x1080 vs 1280x720) and high GPU batching.

Outputs:
  data/features/b5/b5_train.pt
  data/features/b5/b5_val.pt
  data/features/b5/b5_test.pt
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import List, Dict

import cv2
import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.b3_person_classifier import B3PersonClassifier

NUM_FRAMES = 16   # 16 frames per tracklet
RES_1080P_VIDS = {"2", "37", "38", "39", "40", "41", "44", "45"}


def load_b3_person_model(checkpoint_path: str, device: torch.device) -> B3PersonClassifier:
    """Loads trained B3 Person Classifier from checkpoint."""
    model = B3PersonClassifier(num_actions=9, pretrained=False).to(device)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model_state", ckpt)
    model.load_state_dict(state, strict=False)
    model.eval()
    print(f"  Loaded B3 Person Classifier from {checkpoint_path}")
    return model


def letterbox_crop_rgb(crop, target_size=(224, 224), pad_color=(124, 116, 104)):
    """Pads and resizes crop maintaining aspect ratio to target_size (RGB)."""
    h, w = crop.shape[:2]
    if h == 0 or w == 0:
        return np.full((target_size[1], target_size[0], 3), pad_color, dtype=np.uint8)

    scale = min(target_size[0] / w, target_size[1] / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))

    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
    padded = np.full((target_size[1], target_size[0], 3), pad_color, dtype=np.uint8)

    dx = (target_size[0] - nw) // 2
    dy = (target_size[1] - nh) // 2
    padded[dy:dy + nh, dx:dx + nw] = resized
    return padded


def process_split_features(
    split: str,
    model: B3PersonClassifier,
    device: torch.device,
    output_dir: Path,
):
    ann_path = PROJECT_ROOT / f"data/annotations/b5_tracklets_{split}.json"
    out_file = output_dir / f"b5_{split}.pt"

    with open(ann_path, "r", encoding="utf-8") as f:
        clips = json.load(f)

    print(f"\n[Extracting B5/B8 Features: {split.upper()} (T={NUM_FRAMES})] {len(clips):,} clips ...")
    t0 = time.time()

    # ImageNet normalization tensors
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    extracted_clips = []

    for i, clip in enumerate(clips, 1):
        vid = str(clip["video_id"])
        cid = str(clip["clip_id"])
        label = clip["label"]
        players = clip["players"]
        num_players = len(players)

        # Resolution check
        if vid in RES_1080P_VIDS:
            img_w, img_h = 1920.0, 1080.0
        else:
            img_w, img_h = 1280.0, 720.0

        # 1. Load the 16 frames into memory
        frames = {}
        for fid in clip["target_frames"]:
            fpath = PROJECT_ROOT / f"data/raw/volleyball/videos/{vid}/{cid}/{fid}.jpg"
            img = cv2.imread(str(fpath))
            if img is not None:
                frames[fid] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            else:
                frames[fid] = np.zeros((int(img_h), int(img_w), 3), dtype=np.uint8)

        # 2. Extract letterboxed crops for all players across all 16 frames
        crops_list = []
        spatial_boxes = []
        key_cxs = []

        for p in players:
            key_cxs.append(p["key_cx"])
            p_boxes = []
            for fid, box in zip(clip["target_frames"], p["bboxes"]):
                img = frames[fid]
                x1, y1, x2, y2 = box
                crop = img[y1:y2, x1:x2]
                padded_crop = letterbox_crop_rgb(crop, target_size=(224, 224))
                crops_list.append(torch.from_numpy(padded_crop).permute(2, 0, 1).float() / 255.0)

                # Normalized spatial coordinates [cx, cy, w, h] in [0, 1]
                cw = (x2 - x1) / img_w
                ch = (y2 - y1) / img_h
                ccx = (x1 + x2) / (2.0 * img_w)
                ccy = (y1 + y2) / (2.0 * img_h)
                p_boxes.append([ccx, ccy, cw, ch])
            spatial_boxes.append(p_boxes)

        # Total crops for this clip = num_players * 16
        crops_tensor = torch.stack(crops_list).to(device)  # (N*16, 3, 224, 224)
        crops_normed = (crops_tensor - mean) / std

        # 3. High-throughput GPU Forward pass
        with torch.inference_mode():
            feats_batches = []
            logits_batches = []
            sub_bs = 192  # Optimized for 6GB VRAM
            for b_idx in range(0, len(crops_normed), sub_bs):
                sub_crops = crops_normed[b_idx:b_idx + sub_bs]
                sub_feats = model.extract_features(sub_crops)
                sub_logits = model.head(sub_feats)
                feats_batches.append(sub_feats.cpu())
                logits_batches.append(sub_logits.cpu())

            feats = torch.cat(feats_batches, dim=0)    # (num_players * 16, 2048)
            logits = torch.cat(logits_batches, dim=0)  # (num_players * 16, 9)
            probs = F.softmax(logits, dim=-1)          # (num_players * 16, 9)

        # Reshape to (num_players, 16, dim) and convert to float16
        clip_feats = feats.view(num_players, NUM_FRAMES, 2048).to(torch.float16)
        clip_probs = probs.view(num_players, NUM_FRAMES, 9).to(torch.float16)
        clip_boxes = torch.tensor(spatial_boxes, dtype=torch.float16)  # (num_players, 16, 4)
        clip_cxs = torch.tensor(key_cxs, dtype=torch.float16)          # (num_players,)

        extracted_clips.append({
            "clip_id"     : cid,
            "video_id"    : vid,
            "label"       : label,
            "activity"    : clip["activity"],
            "num_players" : num_players,
            "features"    : clip_feats,      # [K, 16, 2048]
            "action_probs": clip_probs,      # [K, 16, 9]
            "bboxes"      : clip_boxes,      # [K, 16, 4]
            "key_cxs"     : clip_cxs,        # [K]
        })

        if i % 100 == 0 or i == len(clips):
            elapsed = time.time() - t0
            rate = i / elapsed
            rem = (len(clips) - i) / rate if rate > 0 else 0
            print(f"  [{split.upper()}] {i:4d}/{len(clips)} clips ({i/len(clips)*100:5.1f}%) | "
                  f"Rate: {rate:4.1f} clips/s | Elapsed: {elapsed/60:4.1f}m | ETA: {rem/60:4.1f}m")

    # Save to disk
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "split": split,
        "num_frames": NUM_FRAMES,
        "num_clips": len(extracted_clips),
        "clips": extracted_clips,
    }
    torch.save(payload, out_file)
    print(f"  Saved {split.upper()} features -> {out_file} ({out_file.stat().st_size / 1e6:.1f} MB)")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 70)
    print("  Baseline B5 / B8: Extended T=16 Player Tracklet Feature Extraction")
    print(f"  Device: {device}")
    print("=" * 70)

    b3_ckpt = PROJECT_ROOT / "checkpoints/b3_person_action_best.pth"
    if not b3_ckpt.exists():
        raise FileNotFoundError(f"Missing B3 Person Classifier checkpoint: {b3_ckpt}")

    model = load_b3_person_model(str(b3_ckpt), device)
    out_dir = PROJECT_ROOT / "data/features/b5"

    # Process all splits
    for split in ["val", "test", "train"]:
        process_split_features(split, model, device, out_dir)

    print("\n✅ All B5/B8 T=16 features extracted successfully!")


if __name__ == "__main__":
    main()
