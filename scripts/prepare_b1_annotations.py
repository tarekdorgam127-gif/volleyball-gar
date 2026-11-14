"""
Step 1: Generate B1 annotation JSON files.

Reads all 55 video annotation.txt files once and outputs:
  - data/annotations/class_mapping.json   → fixed class-to-index dict (used by ALL baselines)
  - data/annotations/b1_train.json        → 2152 clips (keyframe path + label index)
  - data/annotations/b1_val.json          → 1341 clips
  - data/annotations/b1_test.json         → 1337 clips

B1 uses only the middle keyframe image → predicts one of 8 Group Activities.
No bounding boxes needed here.
"""

import os
import json

# ─── Dataset split (standard benchmark, do NOT change) ────────────────────────
TRAIN_VIDEOS = {1, 3, 6, 7, 10, 13, 15, 16, 18, 22, 23,
                31, 32, 36, 38, 39, 40, 41, 42, 48, 50, 52, 53, 54}
VAL_VIDEOS   = {0, 2, 8, 12, 17, 19, 24, 26, 27, 28, 30, 33, 46, 49, 51}
TEST_VIDEOS  = {4, 5, 9, 11, 14, 20, 21, 25, 29, 34, 35, 37, 43, 44, 45, 47}

# ─── Fixed class mapping (used by ALL baselines B1→B8) ────────────────────────
# NOTE: never shuffle these indices — they must stay identical across experiments
ACTIVITY_TO_ID = {
    "r_set"     : 0,
    "r_spike"   : 1,
    "r-pass"    : 2,
    "r_winpoint": 3,
    "l_set"     : 4,
    "l-spike"   : 5,
    "l-pass"    : 6,
    "l_winpoint": 7,
}
ID_TO_ACTIVITY = {v: k for k, v in ACTIVITY_TO_ID.items()}


def parse_annotations(data_root="data/raw/volleyball"):
    """Parse all annotations.txt files and return list of clip records."""
    videos_dir = os.path.join(data_root, "videos")
    records = {"train": [], "val": [], "test": []}

    for v_id in range(55):
        ann_path = os.path.join(videos_dir, str(v_id), "annotations.txt")
        if not os.path.exists(ann_path):
            print(f"  [WARN] Missing annotations for video {v_id}")
            continue

        # Determine split
        if v_id in TRAIN_VIDEOS:
            split = "train"
        elif v_id in VAL_VIDEOS:
            split = "val"
        elif v_id in TEST_VIDEOS:
            split = "test"
        else:
            print(f"  [WARN] Video {v_id} not assigned to any split — skipping")
            continue

        with open(ann_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue

                keyframe_filename = parts[0]          # e.g. "13286.jpg"
                activity_label    = parts[1]          # e.g. "r_spike"
                clip_id           = keyframe_filename.replace(".jpg", "")

                # Absolute path to the keyframe image on disk
                keyframe_path = os.path.join(
                    videos_dir, str(v_id), clip_id, keyframe_filename
                )

                if activity_label not in ACTIVITY_TO_ID:
                    print(f"  [WARN] Unknown activity '{activity_label}' in video {v_id} — skipping")
                    continue

                records[split].append({
                    "video_id"        : v_id,
                    "clip_id"         : clip_id,
                    "keyframe_path"   : keyframe_path,
                    "activity"        : activity_label,
                    "label"           : ACTIVITY_TO_ID[activity_label],
                })

    return records


def main():
    out_dir = "data/annotations"
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 55)
    print("  Preparing B1 Annotation Files")
    print("=" * 55)

    # 1. Save fixed class mapping (shared across ALL baselines)
    mapping = {
        "activity_to_id": ACTIVITY_TO_ID,
        "id_to_activity": {str(k): v for k, v in ID_TO_ACTIVITY.items()},
        "num_classes"   : len(ACTIVITY_TO_ID),
    }
    mapping_path = os.path.join(out_dir, "class_mapping.json")
    with open(mapping_path, "w") as f:
        json.dump(mapping, f, indent=2)
    print(f"\n[1/2] Saved class mapping → {mapping_path}")
    for name, idx in ACTIVITY_TO_ID.items():
        print(f"      {idx}: {name}")

    # 2. Parse all annotation files
    print("\n[2/2] Parsing annotation files across 55 videos ...")
    records = parse_annotations()

    # 3. Validate keyframe paths and save JSON files
    stats = {}
    for split in ["train", "val", "test"]:
        clips = records[split]

        # Verify every keyframe image actually exists on disk
        missing = [c for c in clips if not os.path.exists(c["keyframe_path"])]
        if missing:
            print(f"  [WARN] {len(missing)} missing keyframe images in {split} split")

        # Count per-class distribution for this split
        from collections import Counter
        dist = Counter(c["activity"] for c in clips)

        out_path = os.path.join(out_dir, f"b1_{split}.json")
        with open(out_path, "w") as f:
            json.dump(clips, f, indent=2)

        stats[split] = {"num_clips": len(clips), "distribution": dict(dist)}
        print(f"\n  [{split.upper()}] → {out_path}")
        print(f"    Total clips : {len(clips)}")
        print(f"    Missing imgs: {len(missing)}")
        print(f"    Distribution:")
        for activity, count in sorted(dist.items(), key=lambda x: -x[1]):
            label_id = ACTIVITY_TO_ID[activity]
            pct = count / len(clips) * 100
            print(f"      [{label_id}] {activity:<12} : {count:>4} clips  ({pct:.1f}%)")

    # 4. Save combined stats summary
    summary_path = os.path.join(out_dir, "b1_stats.json")
    with open(summary_path, "w") as f:
        json.dump(stats, f, indent=2)

    total = sum(s["num_clips"] for s in stats.values())
    print(f"\n Done! Total annotated clips: {total}")
    print(f"   train={stats['train']['num_clips']} | "
          f"val={stats['val']['num_clips']} | "
          f"test={stats['test']['num_clips']}")
    print(f"\n   Files saved in: {os.path.abspath(out_dir)}/")


if __name__ == "__main__":
    main()
