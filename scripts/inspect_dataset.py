"""Dataset inspection, distribution analysis, and EDA for Volleyball Group Activity Recognition (GAR).

This script performs exploratory data analysis (EDA) across the entire Volleyball dataset:
1. Parses all annotations across the 55 video folders.
2. Analyzes Group Activity distribution and individual Action distribution.
3. Examines data across standard Train / Validation / Test splits.
4. Generates statistical reports (JSON/CSV) in `outputs/statistics/`.
5. Produces high-resolution visualizations in `outputs/figures/`.
6. Generates an annotated sample frame with bounding boxes and labels.
"""

import os
import json
from collections import Counter, defaultdict
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Standard literature splits for Volleyball Dataset (55 videos: 0-54)
TRAIN_VIDEOS = {1, 3, 6, 7, 10, 13, 15, 16, 18, 22, 23, 31, 32, 36, 38, 39, 40, 41, 42, 48, 50, 52, 53, 54}
VAL_VIDEOS = {0, 2, 8, 12, 17, 19, 24, 26, 27, 28, 30, 33, 46, 49, 51}
TEST_VIDEOS = {4, 5, 9, 11, 14, 20, 21, 25, 29, 34, 35, 37, 43, 44, 45, 47}

ACTIVITIES_ORDER = ['r_set', 'r_spike', 'r-pass', 'r_winpoint', 'l_set', 'l-spike', 'l-pass', 'l_winpoint']
ACTIONS_ORDER = ['standing', 'moving', 'waiting', 'blocking', 'digging', 'setting', 'falling', 'spiking', 'jumping']


def parse_dataset(data_root="data/raw/volleyball"):
    """Parse all clips and annotations from the volleyball dataset."""
    videos_dir = os.path.join(data_root, "videos")
    tracking_dir = os.path.join(data_root, "tracking")
    detections_dir = os.path.join(data_root, "detections")

    clips_data = []
    
    for v_id in range(55):
        v_str = str(v_id)
        ann_path = os.path.join(videos_dir, v_str, "annotations.txt")
        if not os.path.exists(ann_path):
            continue
            
        split = "train" if v_id in TRAIN_VIDEOS else ("val" if v_id in VAL_VIDEOS else "test")
        
        with open(ann_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                
                frame_filename = parts[0]
                clip_id = frame_filename.replace(".jpg", "")
                group_activity = parts[1]
                
                # Each player has: x, y, w, h, action
                num_players = (len(parts) - 2) // 5
                players = []
                for p in range(num_players):
                    idx = 2 + p * 5
                    x = int(parts[idx])
                    y = int(parts[idx + 1])
                    w = int(parts[idx + 2])
                    h = int(parts[idx + 3])
                    action = parts[idx + 4]
                    players.append({
                        "player_id": p,
                        "x": x,
                        "y": y,
                        "w": w,
                        "h": h,
                        "cx": x + w / 2.0,
                        "cy": y + h / 2.0,
                        "action": action
                    })
                
                # Check tracking and detections existence
                trk_file = os.path.join(tracking_dir, v_str, clip_id, f"{clip_id}.txt")
                pdet_file = os.path.join(detections_dir, v_str, clip_id, "person_detections.txt")
                adet_file = os.path.join(detections_dir, v_str, clip_id, "action_detections.txt")
                keyframe_img = os.path.join(videos_dir, v_str, clip_id, frame_filename)
                
                clips_data.append({
                    "video_id": v_id,
                    "clip_id": clip_id,
                    "keyframe": frame_filename,
                    "split": split,
                    "activity": group_activity,
                    "num_players": num_players,
                    "players": players,
                    "has_tracking": os.path.exists(trk_file),
                    "has_person_det": os.path.exists(pdet_file),
                    "has_action_det": os.path.exists(adet_file),
                    "keyframe_exists": os.path.exists(keyframe_img),
                    "keyframe_path": keyframe_img
                })
                
    return clips_data


def generate_statistics(clips_data, out_dir="outputs/statistics"):
    """Compute and export dataset distribution statistics."""
    os.makedirs(out_dir, exist_ok=True)
    
    total_clips = len(clips_data)
    total_players = sum(c["num_players"] for c in clips_data)
    
    # Activity distribution overall and per split
    act_counts = Counter(c["activity"] for c in clips_data)
    act_per_split = defaultdict(lambda: Counter())
    for c in clips_data:
        act_per_split[c["split"]][c["activity"]] += 1
        
    act_df = pd.DataFrame([
        {
            "activity": act,
            "total_count": act_counts[act],
            "total_pct": round(act_counts[act] / total_clips * 100, 2),
            "train": act_per_split["train"][act],
            "train_pct": round(act_per_split["train"][act] / sum(act_per_split["train"].values()) * 100, 2),
            "val": act_per_split["val"][act],
            "val_pct": round(act_per_split["val"][act] / sum(act_per_split["val"].values()) * 100, 2),
            "test": act_per_split["test"][act],
            "test_pct": round(act_per_split["test"][act] / sum(act_per_split["test"].values()) * 100, 2),
        }
        for act in ACTIVITIES_ORDER if act in act_counts
    ])
    act_df.to_csv(os.path.join(out_dir, "activity_distribution.csv"), index=False)
    
    # Action distribution overall and per split
    action_counts = Counter()
    action_per_split = defaultdict(lambda: Counter())
    for c in clips_data:
        for p in c["players"]:
            action_counts[p["action"]] += 1
            action_per_split[c["split"]][p["action"]] += 1
            
    action_df = pd.DataFrame([
        {
            "action": act,
            "total_count": action_counts[act],
            "total_pct": round(action_counts[act] / total_players * 100, 2),
            "train": action_per_split["train"][act],
            "train_pct": round(action_per_split["train"][act] / sum(action_per_split["train"].values()) * 100, 2),
            "val": action_per_split["val"][act],
            "val_pct": round(action_per_split["val"][act] / sum(action_per_split["val"].values()) * 100, 2),
            "test": action_per_split["test"][act],
            "test_pct": round(action_per_split["test"][act] / sum(action_per_split["test"].values()) * 100, 2),
        }
        for act in ACTIONS_ORDER if act in action_counts
    ])
    action_df.to_csv(os.path.join(out_dir, "action_distribution.csv"), index=False)
    
    # Activity vs Action cross-tabulation
    matrix_counts = defaultdict(lambda: Counter())
    for c in clips_data:
        grp = c["activity"]
        for p in c["players"]:
            matrix_counts[grp][p["action"]] += 1
            
    matrix_df = pd.DataFrame(index=ACTIVITIES_ORDER, columns=ACTIONS_ORDER)
    for act in ACTIVITIES_ORDER:
        for a in ACTIONS_ORDER:
            matrix_df.loc[act, a] = matrix_counts[act][a]
    matrix_df.fillna(0, inplace=True)
    matrix_df.to_csv(os.path.join(out_dir, "activity_action_matrix.csv"))
    
    # Split summary
    split_summary = {
        "train": {
            "num_videos": len(TRAIN_VIDEOS),
            "num_clips": sum(1 for c in clips_data if c["split"] == "train"),
            "num_player_annotations": sum(c["num_players"] for c in clips_data if c["split"] == "train"),
        },
        "val": {
            "num_videos": len(VAL_VIDEOS),
            "num_clips": sum(1 for c in clips_data if c["split"] == "val"),
            "num_player_annotations": sum(c["num_players"] for c in clips_data if c["split"] == "val"),
        },
        "test": {
            "num_videos": len(TEST_VIDEOS),
            "num_clips": sum(1 for c in clips_data if c["split"] == "test"),
            "num_player_annotations": sum(c["num_players"] for c in clips_data if c["split"] == "test"),
        }
    }
    split_df = pd.DataFrame.from_dict(split_summary, orient="index")
    split_df.to_csv(os.path.join(out_dir, "split_distribution.csv"))
    
    # Bounding box statistics
    all_w = [p["w"] for c in clips_data for p in c["players"]]
    all_h = [p["h"] for c in clips_data for p in c["players"]]
    all_aspect = [p["w"] / max(p["h"], 1) for c in clips_data for p in c["players"]]
    
    summary = {
        "dataset_name": "Volleyball Group Activity Dataset",
        "total_videos": 55,
        "total_clips": total_clips,
        "total_player_bounding_boxes": total_players,
        "frames_per_clip_raw": 41,
        "frames_tracked_per_clip": 20,
        "resolution": {"width": 1280, "height": 720, "aspect_ratio": "16:9"},
        "group_activities_count": len(act_counts),
        "group_activities": list(act_counts.keys()),
        "individual_actions_count": len(action_counts),
        "individual_actions": list(action_counts.keys()),
        "split_counts": {k: v["num_clips"] for k, v in split_summary.items()},
        "tracking_coverage_pct": round(sum(1 for c in clips_data if c["has_tracking"]) / total_clips * 100, 2),
        "detections_coverage_pct": round(sum(1 for c in clips_data if c["has_person_det"]) / total_clips * 100, 2),
        "player_count_stats": {
            "min": int(np.min([c["num_players"] for c in clips_data])),
            "max": int(np.max([c["num_players"] for c in clips_data])),
            "mean": round(float(np.mean([c["num_players"] for c in clips_data])), 2),
            "median": int(np.median([c["num_players"] for c in clips_data]))
        },
        "bbox_stats": {
            "width": {"mean": round(float(np.mean(all_w)), 1), "std": round(float(np.std(all_w)), 1), "min": int(np.min(all_w)), "max": int(np.max(all_w))},
            "height": {"mean": round(float(np.mean(all_h)), 1), "std": round(float(np.std(all_h)), 1), "min": int(np.min(all_h)), "max": int(np.max(all_h))},
            "aspect_ratio_w_over_h": {"mean": round(float(np.mean(all_aspect)), 2), "median": round(float(np.median(all_aspect)), 2)}
        }
    }
    
    with open(os.path.join(out_dir, "dataset_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
        
    return summary, act_df, action_df, matrix_df


def generate_visualizations(clips_data, act_df, action_df, matrix_df, out_dir="outputs/figures"):
    """Generate and save publication-quality visual EDA charts."""
    os.makedirs(out_dir, exist_ok=True)
    
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = "#cccccc"
    plt.rcParams["axes.linewidth"] = 0.8
    
    # 1. Group Activity Distribution Bar Chart
    plt.figure(figsize=(10, 5.5), dpi=200)
    activities = act_df["activity"].tolist()
    counts = act_df["total_count"].tolist()
    percentages = act_df["total_pct"].tolist()
    
    colors = ["#2b5c8f" if a.startswith("r") else "#e05d44" for a in activities]
    bars = plt.bar(activities, counts, color=colors, width=0.6, edgecolor="#1f1f1f", linewidth=0.8)
    
    plt.title("Volleyball Dataset: Group Activity Distribution (4,830 Clips)", fontsize=13, pad=15, fontweight="bold")
    plt.xlabel("Group Activity Class", fontsize=11, labelpad=10)
    plt.ylabel("Number of Clips", fontsize=11)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.xticks(rotation=20, ha="right", fontsize=10)
    
    for bar, count, pct in zip(bars, counts, percentages):
        plt.text(bar.get_x() + bar.get_width() / 2.0, count + 15, f"{count}\n({pct}%)", ha="center", va="bottom", fontsize=8.5)
        
    plt.ylim(0, max(counts) * 1.18)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "group_activity_dist.png"))
    plt.close()
    
    # 2. Individual Actions Distribution (Horizontal Bar Chart)
    plt.figure(figsize=(10, 6), dpi=200)
    actions = action_df["action"].tolist()[::-1]
    act_counts = action_df["total_count"].tolist()[::-1]
    act_pcts = action_df["total_pct"].tolist()[::-1]
    
    bar_colors = ["#2ca02c" if a not in ["standing", "moving", "waiting"] else "#7f7f7f" for a in actions]
    bars = plt.barh(actions, act_counts, color=bar_colors, edgecolor="#1f1f1f", height=0.6, linewidth=0.8)
    
    plt.title("Atomic / Individual Actions Distribution (56,327 Bounding Boxes)", fontsize=13, pad=15, fontweight="bold")
    plt.xlabel("Number of Annotated Bounding Boxes", fontsize=11, labelpad=10)
    plt.ylabel("Individual Action", fontsize=11)
    plt.grid(axis="x", linestyle="--", alpha=0.5)
    
    for bar, count, pct in zip(bars, act_counts, act_pcts):
        plt.text(count + 400, bar.get_y() + bar.get_height() / 2.0, f"{count:,} ({pct}%)", va="center", ha="left", fontsize=9)
        
    plt.xlim(0, max(act_counts) * 1.18)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "individual_action_dist.png"))
    plt.close()
    
    # 3. Activity vs Action Heatmap (Conditional: P(Action | Activity))
    mat = matrix_df.values.astype(float)
    # Row normalization to show percentage of each action per activity
    row_sums = mat.sum(axis=1, keepdims=True)
    mat_norm = np.zeros_like(mat, dtype=float)
    np.divide(mat, row_sums, out=mat_norm, where=row_sums != 0)
    mat_norm *= 100.0
    
    fig, ax = plt.subplots(figsize=(10, 7), dpi=200)
    im = ax.imshow(mat_norm, cmap="Blues", aspect="auto")
    
    ax.set_xticks(np.arange(len(ACTIONS_ORDER)))
    ax.set_yticks(np.arange(len(ACTIVITIES_ORDER)))
    ax.set_xticklabels(ACTIONS_ORDER, rotation=35, ha="right", fontsize=10)
    ax.set_yticklabels(ACTIVITIES_ORDER, fontsize=10)
    
    plt.title("Activity vs. Atomic Action Correlation (% of players in clip)", fontsize=13, pad=15, fontweight="bold")
    plt.xlabel("Player Action", fontsize=11, labelpad=10)
    plt.ylabel("Group Activity", fontsize=11, labelpad=10)
    
    # Overlay text values
    for i in range(len(ACTIVITIES_ORDER)):
        for j in range(len(ACTIONS_ORDER)):
            val = mat_norm[i, j]
            color = "white" if val > 45 else "black"
            text = f"{val:.1f}%" if val > 0 else "-"
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=8.5)
            
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.04)
    cbar.set_label("% Players Performing Action", rotation=270, labelpad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "activity_action_heatmap.png"))
    plt.close()
    
    # 4. Spatial Distribution of Player Bounding Boxes on 1280x720 Court
    plt.figure(figsize=(11, 6), dpi=200)
    
    # Sample 4000 player boxes for clear visualization
    all_cx = [p["cx"] for c in clips_data for p in c["players"]]
    all_cy = [p["cy"] for c in clips_data for p in c["players"]]
    np.random.seed(42)
    sample_indices = np.random.choice(len(all_cx), min(4000, len(all_cx)), replace=False)
    sample_cx = [all_cx[i] for i in sample_indices]
    sample_cy = [all_cy[i] for i in sample_indices]
    
    plt.scatter(sample_cx, sample_cy, c="#1f77b4", alpha=0.25, s=12, edgecolors="none")
    plt.axvline(x=640, color="#d62728", linestyle="--", linewidth=1.8, label="Net / Court Center (x=640)")
    
    plt.title("Spatial Player Distribution Across Court (1280 x 720 Frame)", fontsize=13, pad=15, fontweight="bold")
    plt.xlabel("X Coordinate (pixels: 0 to 1280)", fontsize=11)
    plt.ylabel("Y Coordinate (pixels: 0 to 720, inverted for image coords)", fontsize=11)
    plt.xlim(0, 1280)
    plt.ylim(720, 0)  # Inverted for image coordinate space
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "spatial_bbox_distribution.png"))
    plt.close()
    
    # 5. Visual Sample of Keyframe with Overlaid Bounding Boxes
    sample_clip = None
    for c in clips_data:
        if c["activity"] in ["r_spike", "l_spike"] and c["keyframe_exists"]:
            sample_clip = c
            break
    if sample_clip is None:
        sample_clip = clips_data[0]
        
    img = cv2.imread(sample_clip["keyframe_path"])
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Action color map
    color_map = {
        "standing": (140, 140, 140),
        "moving": (70, 130, 180),
        "waiting": (100, 149, 237),
        "blocking": (220, 20, 60),
        "digging": (255, 140, 0),
        "setting": (148, 0, 211),
        "falling": (178, 34, 34),
        "spiking": (255, 0, 0),
        "jumping": (0, 206, 209)
    }
    
    fig, ax = plt.subplots(figsize=(12, 7), dpi=200)
    ax.imshow(img_rgb)
    
    # Draw player bounding boxes
    for p in sample_clip["players"]:
        rect = plt.Rectangle(
            (p["x"], p["y"]), p["w"], p["h"],
            fill=False,
            color=np.array(color_map.get(p["action"], (255, 255, 255))) / 255.0,
            linewidth=2.5
        )
        ax.add_patch(rect)
        ax.text(
            p["x"], max(0, p["y"] - 6),
            f"P{p['player_id']}: {p['action']}",
            color="white",
            fontsize=8,
            fontweight="bold",
            bbox=dict(facecolor=np.array(color_map.get(p["action"], (0, 0, 0))) / 255.0, alpha=0.85, pad=1.5, edgecolor="none")
        )
        
    # Badge for Group Activity
    ax.text(
        30, 50,
        f"Group Activity: {sample_clip['activity'].upper()} | Clip: {sample_clip['clip_id']} (Video {sample_clip['video_id']})",
        color="yellow",
        fontsize=12,
        fontweight="bold",
        bbox=dict(facecolor="black", alpha=0.8, pad=6, edgecolor="yellow")
    )
    
    ax.set_axis_off()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "sample_clip_overlay.png"), bbox_inches="tight", pad_inches=0.1)
    plt.close()
    
    print("Visualizations successfully saved to", out_dir)


def main():
    print("=" * 60)
    print(" Volleyball Dataset Inspection and Exploratory Analysis ")
    print("=" * 60)
    
    clips_data = parse_dataset()
    print(f"Parsed {len(clips_data)} total clips across 55 videos.")
    
    summary, act_df, action_df, matrix_df = generate_statistics(clips_data)
    print(f"Statistics generated and saved to outputs/statistics/")
    print(f"Summary: {summary['total_clips']} clips, {summary['total_player_bounding_boxes']} annotations.")
    
    generate_visualizations(clips_data, act_df, action_df, matrix_df)
    print("Dataset EDA complete!")


if __name__ == "__main__":
    main()
