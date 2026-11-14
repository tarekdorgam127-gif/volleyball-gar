"""
Prepare B5 Tracklets Annotations (T=16 Frames Extended Window)
scripts/prepare_b5_tracklets.py

Parses volleyball tracking files to extract multi-frame player tracklets.
Temporal window: 16 frames centered around keyframe: [K-8 .. K+7]
Properly normalizes bounding boxes according to actual image resolution (1920x1080 vs 1280x720).
"""

import json
import os
import sys
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

ACTION_MAP_PATH = PROJECT_ROOT / "data/annotations/action_mapping.json"
with open(ACTION_MAP_PATH, "r") as f:
    ACTION_TO_ID = json.load(f)

NUM_FRAMES = 16  # Extended temporal window: 8 before keyframe, keyframe, 7 after
RES_1080P_VIDS = {"2", "37", "38", "39", "40", "41", "44", "45"}


def parse_tracking_file(tracking_path: Path, img_w: float, img_h: float):
    frame_data = defaultdict(dict)
    with open(tracking_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 10:
                continue
            player_id = int(parts[0])
            xmin = max(0, int(parts[1]))
            ymin = max(0, int(parts[2]))
            xmax = min(int(img_w), int(parts[3]))
            ymax = min(int(img_h), int(parts[4]))
            frame_id = int(parts[5])
            action = parts[9].lower()

            frame_data[frame_id][player_id] = {
                "bbox": [xmin, ymin, xmax, ymax],
                "action": action,
            }
    return frame_data


def process_split(split_name: str):
    b1_ann_path = PROJECT_ROOT / f"data/annotations/b1_{split_name}.json"
    with open(b1_ann_path, "r", encoding="utf-8") as f:
        clips = json.load(f)

    b5_records = []
    total_tracklets = 0

    for clip in clips:
        vid = str(clip["video_id"])
        cid = str(clip["clip_id"])
        keyframe_id = int(Path(clip["keyframe_path"]).stem)
        label = int(clip["label"])
        activity = clip["activity"]

        # Exact resolution determination
        if vid in RES_1080P_VIDS:
            img_w, img_h = 1920.0, 1080.0
        else:
            img_w, img_h = 1280.0, 720.0

        tracking_path = PROJECT_ROOT / f"data/raw/volleyball/tracking/{vid}/{cid}/{cid}.txt"
        if not tracking_path.exists():
            continue

        frame_data = parse_tracking_file(tracking_path, img_w, img_h)

        # 16 frames: 8 before keyframe, keyframe, 7 after -> [K-8 .. K+7]
        target_frames = [keyframe_id + offset for offset in range(-8, 8)]

        # Find keyframe players
        keyframe_players = frame_data.get(keyframe_id, {})
        if not keyframe_players:
            available_frames = sorted(frame_data.keys())
            if available_frames:
                keyframe_players = frame_data[available_frames[len(available_frames) // 2]]

        player_tracklets = []
        for player_id, key_info in keyframe_players.items():
            bboxes = []
            norm_bboxes = []
            frame_paths = []
            actions = []

            for fid in target_frames:
                img_path = f"data/raw/volleyball/videos/{vid}/{cid}/{fid}.jpg"
                frame_paths.append(img_path)

                if fid in frame_data and player_id in frame_data[fid]:
                    box = frame_data[fid][player_id]["bbox"]
                    act = frame_data[fid][player_id]["action"]
                else:
                    box = key_info["bbox"]
                    act = key_info["action"]

                bboxes.append(box)
                norm_box = [
                    round(box[0] / img_w, 4),
                    round(box[1] / img_h, 4),
                    round(box[2] / img_w, 4),
                    round(box[3] / img_h, 4),
                ]
                norm_bboxes.append(norm_box)
                actions.append(act)

            key_box = key_info["bbox"]
            cx = round(((key_box[0] + key_box[2]) / 2.0) / img_w, 4)
            cy = round(((key_box[1] + key_box[3]) / 2.0) / img_h, 4)
            key_action = key_info["action"]
            action_id = ACTION_TO_ID.get(key_action, 0)

            player_tracklets.append({
                "player_id"     : player_id,
                "bboxes"        : bboxes,         # [16, 4]
                "norm_bboxes"   : norm_bboxes,    # [16, 4]
                "frame_paths"   : frame_paths,    # 16 image paths
                "actions"       : actions,        # 16 action names
                "key_action"    : key_action,
                "action_id"     : action_id,
                "key_cx"        : cx,
                "key_cy"        : cy,
                "court_side"    : "left" if cx < 0.5 else "right",
            })

        total_tracklets += len(player_tracklets)
        b5_records.append({
            "video_id"        : vid,
            "clip_id"         : cid,
            "keyframe_id"     : keyframe_id,
            "target_frames"   : target_frames,
            "label"           : label,
            "activity"        : activity,
            "num_players"     : len(player_tracklets),
            "players"         : player_tracklets,
        })

    out_path = PROJECT_ROOT / f"data/annotations/b5_tracklets_{split_name}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(b5_records, f, indent=2)

    print(f"[{split_name.upper()}] Processed {len(b5_records):,} clips, {total_tracklets:,} player tracklets (T={NUM_FRAMES}) -> Saved to {out_path}")


def main():
    print("=" * 70)
    print("  Generating B5 Tracklet Annotations (Extended Window T=16 frames)")
    print("=" * 70)
    for split in ["train", "val", "test"]:
        process_split(split)
    print("\n✅ All T=16 tracklet annotations generated successfully!")


if __name__ == "__main__":
    main()
