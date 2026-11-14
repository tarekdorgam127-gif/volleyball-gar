"""
Extract and cache player crops for Baseline B3 (Enhanced).

Key Improvements:
1. Aspect-ratio preserving padding (Letterboxing with neutral ImageNet gray background)
   so player bodies are not stretched or distorted horizontally.
2. Normalizes player bounding box coordinates [cx, cy, w, h] to [0, 1] relative to (1280, 720).
"""

import os
import json
import time
import cv2
import numpy as np


def letterbox_crop(crop, target_size=(224, 224), pad_color=(124, 116, 104)):
    """
    Pads and resizes crop maintaining aspect ratio to target_size.
    pad_color is ImageNet mean in BGR (approx 124, 116, 104).
    """
    h, w = crop.shape[:2]
    if h == 0 or w == 0:
        return np.full((target_size[1], target_size[0], 3), pad_color, dtype=np.uint8)

    scale = min(target_size[0] / w, target_size[1] / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))

    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
    padded = np.full((target_size[1], target_size[0], 3), pad_color, dtype=np.uint8)

    dx = (target_size[0] - nw) // 2
    dy = (target_size[1] - nh) // 2
    padded[dy:dy + nh, dx:dx + nw] = resized
    return padded


def extract_crops_for_split(split, in_clips_json, out_crops_dir, out_crops_json, out_clips_json):
    os.makedirs(out_crops_dir, exist_ok=True)
    
    with open(in_clips_json, "r") as f:
        clips = json.load(f)

    all_crop_records = []
    updated_clips = []

    t0 = time.time()
    total_crops = 0

    for clip in clips:
        v_id = clip["video_id"]
        c_id = clip["clip_id"]
        keyframe_path = clip["keyframe_path"]

        img = cv2.imread(keyframe_path)
        if img is None:
            continue
        h, w = img.shape[:2]  # typically 720, 1280

        updated_players = []
        for p in clip["players"]:
            p_id = p["player_id"]
            bx, by, bw, bh = p["bbox"]

            # Normalized coordinates [cx, cy, w, h] relative to image dimensions
            norm_cx = (bx + bw / 2.0) / float(w)
            norm_cy = (by + bh / 2.0) / float(h)
            norm_w  = bw / float(w)
            norm_h  = bh / float(h)
            norm_bbox = [round(norm_cx, 5), round(norm_cy, 5), round(norm_w, 5), round(norm_h, 5)]

            # 10% context margin
            mx = int(bw * 0.10)
            my = int(bh * 0.10)
            x1 = max(0, bx - mx)
            y1 = max(0, by - my)
            x2 = min(w, bx + bw + mx)
            y2 = min(h, by + bh + my)

            crop = img[y1:y2, x1:x2]
            processed_crop = letterbox_crop(crop, target_size=(224, 224))

            crop_filename = f"{v_id}_{c_id}_p{p_id}.jpg"
            crop_path = os.path.join(out_crops_dir, crop_filename)
            cv2.imwrite(crop_path, processed_crop, [cv2.IMWRITE_JPEG_QUALITY, 95])

            crop_entry = {
                "video_id": v_id,
                "clip_id": c_id,
                "player_id": p_id,
                "crop_path": crop_path,
                "bbox": [bx, by, bw, bh],
                "norm_bbox": norm_bbox,
                "action": p["action"],
                "action_id": p["action_id"],
                "activity": clip["activity"],
                "activity_id": clip["activity_id"]
            }
            all_crop_records.append(crop_entry)

            p_copy = dict(p)
            p_copy["crop_path"] = crop_path
            p_copy["norm_bbox"] = norm_bbox
            updated_players.append(p_copy)
            total_crops += 1

        clip_copy = dict(clip)
        clip_copy["players"] = updated_players
        updated_clips.append(clip_copy)

    with open(out_crops_json, "w") as f:
        json.dump(all_crop_records, f, indent=2)

    with open(out_clips_json, "w") as f:
        json.dump(updated_clips, f, indent=2)

    elapsed = time.time() - t0
    print(f"[{split.upper()}] Extracted {total_crops:,} crops from {len(clips):,} clips in {elapsed:.1f}s ({total_crops/elapsed:.1f} crops/sec)")


def main():
    print("=" * 65)
    print("  Pre-extracting Player Crops (Aspect-Ratio Preserved + Norm BBox) ")
    print("=" * 65)

    base_processed = "data/processed/player_crops"
    ann_dir = "data/annotations"

    for split in ["train", "val", "test"]:
        in_clips = os.path.join(ann_dir, f"b3_clips_{split}.json")
        out_crops_dir = os.path.join(base_processed, split)
        out_crops_json = os.path.join(ann_dir, f"b3_crops_cached_{split}.json")
        out_clips_json = os.path.join(ann_dir, f"b3_clips_cached_{split}.json")

        print(f"\nProcessing {split} split...")
        extract_crops_for_split(split, in_clips, out_crops_dir, out_crops_json, out_clips_json)

    print("\n✅ All player crops pre-extracted with letterboxing & normalized bbox cached successfully!")


if __name__ == "__main__":
    main()
