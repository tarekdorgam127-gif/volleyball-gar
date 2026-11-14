"""
Prepare B3 Annotation Metadata.

Generates:
1. data/annotations/action_mapping.json:
   - Fixed mapping of the 9 atomic actions to integers 0..8
   - Precomputed class weights (inverse frequency and smooth inverse sqrt) to combat the 68.7% 'standing' bias.
2. data/annotations/b3_crops_{train,val,test}.json:
   - List of all player crops: keyframe image path, bbox [x, y, w, h], action label, clip_id, video_id.
3. data/annotations/b3_clips_{train,val,test}.json:
   - Clip-level metadata containing all player bboxes for each clip (used in Part B & C for pooling).
"""

import os
import json
import numpy as np
from collections import Counter

TRAIN_VIDEOS = {1, 3, 6, 7, 10, 13, 15, 16, 18, 22, 23,
                31, 32, 36, 38, 39, 40, 41, 42, 48, 50, 52, 53, 54}
VAL_VIDEOS   = {0, 2, 8, 12, 17, 19, 24, 26, 27, 28, 30, 33, 46, 49, 51}
TEST_VIDEOS  = {4, 5, 9, 11, 14, 20, 21, 25, 29, 34, 35, 37, 43, 44, 45, 47}

ACTIONS_ORDER = [
    "standing",  # 0
    "moving",    # 1
    "waiting",   # 2
    "blocking",  # 3
    "digging",   # 4
    "setting",   # 5
    "falling",   # 6
    "spiking",   # 7
    "jumping",   # 8
]
ACTION_TO_ID = {act: idx for idx, act in enumerate(ACTIONS_ORDER)}
ID_TO_ACTION = {idx: act for idx, act in enumerate(ACTIONS_ORDER)}

ACTIVITY_TO_ID = {
    "r_set": 0, "r_spike": 1, "r-pass": 2, "r_winpoint": 3,
    "l_set": 4, "l-spike": 5, "l-pass": 6, "l_winpoint": 7
}


def parse_dataset(data_root="data/raw/volleyball"):
    videos_dir = os.path.join(data_root, "videos")
    
    crops_by_split = {"train": [], "val": [], "test": []}
    clips_by_split = {"train": [], "val": [], "test": []}
    action_counts_train = Counter()

    for v_id in range(55):
        ann_path = os.path.join(videos_dir, str(v_id), "annotations.txt")
        if not os.path.exists(ann_path):
            continue

        if v_id in TRAIN_VIDEOS:
            split = "train"
        elif v_id in VAL_VIDEOS:
            split = "val"
        elif v_id in TEST_VIDEOS:
            split = "test"
        else:
            continue

        with open(ann_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue

                frame_name = parts[0]
                activity_name = parts[1]
                clip_id = frame_name.replace(".jpg", "")
                keyframe_path = os.path.join(videos_dir, str(v_id), clip_id, frame_name)

                if activity_name not in ACTIVITY_TO_ID:
                    continue

                activity_id = ACTIVITY_TO_ID[activity_name]
                num_players = (len(parts) - 2) // 5

                clip_players = []
                for p_idx in range(num_players):
                    base = 2 + p_idx * 5
                    x = int(parts[base])
                    y = int(parts[base + 1])
                    w = int(parts[base + 2])
                    h = int(parts[base + 3])
                    act_name = parts[base + 4]

                    if act_name not in ACTION_TO_ID:
                        continue

                    act_id = ACTION_TO_ID[act_name]

                    crop_record = {
                        "video_id": v_id,
                        "clip_id": clip_id,
                        "player_id": p_idx,
                        "keyframe_path": keyframe_path,
                        "bbox": [x, y, w, h],
                        "action": act_name,
                        "action_id": act_id,
                        "activity": activity_name,
                        "activity_id": activity_id
                    }
                    crops_by_split[split].append(crop_record)
                    clip_players.append({
                        "player_id": p_idx,
                        "bbox": [x, y, w, h],
                        "action": act_name,
                        "action_id": act_id
                    })

                    if split == "train":
                        action_counts_train[act_name] += 1

                clips_by_split[split].append({
                    "video_id": v_id,
                    "clip_id": clip_id,
                    "keyframe_path": keyframe_path,
                    "activity": activity_name,
                    "activity_id": activity_id,
                    "num_players": len(clip_players),
                    "players": clip_players
                })

    return crops_by_split, clips_by_split, action_counts_train


def compute_class_weights(train_counts, num_classes=9):
    """
    Compute class weights to balance the severe 68.7% standing imbalance.
    We compute:
    1. standard inverse frequency: N / (K * count_c)
    2. smooth inverse sqrt frequency: 1 / sqrt(count_c), normalized
    """
    total = sum(train_counts.values())
    raw_weights = []
    sqrt_weights = []

    for idx in range(num_classes):
        act = ID_TO_ACTION[idx]
        count = train_counts.get(act, 1)
        raw_w = total / (num_classes * count)
        sqrt_w = 1.0 / np.sqrt(count)
        raw_weights.append(raw_w)
        sqrt_weights.append(sqrt_w)

    # Normalize sqrt weights so average weight is 1.0
    sqrt_weights = [w / np.mean(sqrt_weights) for w in sqrt_weights]

    return {
        "raw_inverse_frequency": [round(float(w), 4) for w in raw_weights],
        "smooth_inverse_sqrt": [round(float(w), 4) for w in sqrt_weights]
    }


def main():
    out_dir = "data/annotations"
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 60)
    print("  Preparing Baseline B3 Annotations (Player Crops & Clips) ")
    print("=" * 60)

    crops_by_split, clips_by_split, action_counts = parse_dataset()

    # 1. Compute and save action mapping & weights
    weights = compute_class_weights(action_counts)
    action_mapping = {
        "action_to_id": ACTION_TO_ID,
        "id_to_action": {str(k): v for k, v in ID_TO_ACTION.items()},
        "num_classes": len(ACTION_TO_ID),
        "train_action_counts": dict(action_counts),
        "class_weights": weights
    }
    with open(os.path.join(out_dir, "action_mapping.json"), "w") as f:
        json.dump(action_mapping, f, indent=2)

    print("\n[1/3] Action Mapping & Weights saved to action_mapping.json:")
    for idx, act in enumerate(ACTIONS_ORDER):
        cnt = action_counts[act]
        w_sqrt = weights["smooth_inverse_sqrt"][idx]
        print(f"  [{idx}] {act:<10}: {cnt:>5} samples (smooth weight: {w_sqrt:.2f})")

    # 2. Save Crops JSONs
    print("\n[2/3] Saving Crops datasets (for Part A - Action Classifier)...")
    for split in ["train", "val", "test"]:
        crops = crops_by_split[split]
        path = os.path.join(out_dir, f"b3_crops_{split}.json")
        with open(path, "w") as f:
            json.dump(crops, f, indent=2)
        print(f"  - {split:<5}: {len(crops):>6} player crops saved → {path}")

    # 3. Save Clips JSONs
    print("\n[3/3] Saving Clips datasets (for Part B & C - Max-Pooling & GAR)...")
    for split in ["train", "val", "test"]:
        clips = clips_by_split[split]
        path = os.path.join(out_dir, f"b3_clips_{split}.json")
        with open(path, "w") as f:
            json.dump(clips, f, indent=2)
        print(f"  - {split:<5}: {len(clips):>6} clips saved → {path}")

    print("\n✅ All B3 annotations prepared successfully!")


if __name__ == "__main__":
    main()
