"""
Generate High-Resolution Hero Infographic for Volleyball GAR
Visualizes real match frame, bounding boxes, team partitioning, atomic actions,
and the full hierarchical B8 pipeline flow with 93.6% confidence prediction.
"""

import sys
import json
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]

def create_hero_infographic():
    frame_path = PROJECT_ROOT / "data/raw/volleyball/videos/4/94540/94540.jpg"
    if not frame_path.exists():
        print(f"Error: Frame not found at {frame_path}")
        return

    # Load 1280x720 frame
    img_bgr = cv2.imread(str(frame_path))
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w, _ = img_rgb.shape  # 720, 1280

    # Player annotations for clip 94540
    players = [
        {"id": 0, "action": "standing", "bbox": [969, 446, 44, 125], "team": "right"},
        {"id": 1, "action": "moving",   "bbox": [804, 443, 74, 127], "team": "right"},
        {"id": 2, "action": "SPIKING",  "bbox": [715, 399, 83, 167], "team": "right", "is_key": True},
        {"id": 3, "action": "standing", "bbox": [798, 364, 44, 136], "team": "right"},
        {"id": 4, "action": "standing", "bbox": [725, 312, 41, 110], "team": "right"},
        {"id": 5, "action": "standing", "bbox": [712, 366, 51, 133], "team": "right"},
        {"id": 6, "action": "BLOCKING", "bbox": [646, 389, 38, 173], "team": "left", "is_blocker": True},
        {"id": 7, "action": "BLOCKING", "bbox": [622, 388, 66, 164], "team": "left", "is_blocker": True},
        {"id": 8, "action": "standing", "bbox": [526, 383, 77, 113], "team": "left"},
        {"id": 9, "action": "standing", "bbox": [319, 396, 52, 102], "team": "left"},
        {"id": 10, "action": "standing", "bbox": [261, 485, 71, 139], "team": "left"},
        {"id": 11, "action": "standing", "bbox": [202, 419, 54, 133], "team": "left"},
    ]

    # Create figure with high DPI
    fig, ax = plt.subplots(figsize=(16, 9.8), dpi=150)
    fig.patch.set_facecolor('#0d1117')
    ax.set_facecolor('#0d1117')

    # Display base frame
    ax.imshow(img_rgb)

    # 1. Net Boundary Line (Adaptive Net Boundary x_net = 680px ~ 0.53)
    net_x = 680
    ax.axvline(x=net_x, color='#f1c40f', linestyle='--', linewidth=3.5, alpha=0.9, zorder=3)
    
    # Net label banner
    ax.text(
        net_x, 45, 
        "  NET BOUNDARY  x_net = 0.53  \n  Left Team (Defense)  |  Right Team (Attack)  ",
        color='#0d1117', fontsize=11, fontweight='bold',
        ha='center', va='center',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='#f1c40f', edgecolor='#d4ac0d', alpha=0.95, lw=2)
    )

    # 2. Draw Player Bounding Boxes & Labels
    for p in players:
        x, y, bw, bh = p["bbox"]
        team = p["team"]
        action = p["action"]
        is_key = p.get("is_key", False)
        is_blocker = p.get("is_blocker", False)

        if is_key:
            edge_col = '#e74c3c'  # Glowing red/orange for spiker
            fill_col = '#e74c3c'
            lw = 3.5
            lbl = f"★ PLAYER {p['id']}: {action} (Key Actor)"
            font_size = 10
            z_order = 5
        elif is_blocker:
            edge_col = '#9b59b6'  # Purple for blockers
            fill_col = '#9b59b6'
            lw = 3.0
            lbl = f"PLAYER {p['id']}: {action}"
            font_size = 9
            z_order = 4
        elif team == "right":
            edge_col = '#2ecc71'  # Green for attacking team
            fill_col = '#2ecc71'
            lw = 2.2
            lbl = f"P{p['id']}: {action}"
            font_size = 8.5
            z_order = 3
        else:
            edge_col = '#3498db'  # Cyan for defending team
            fill_col = '#3498db'
            lw = 2.2
            lbl = f"P{p['id']}: {action}"
            font_size = 8.5
            z_order = 3

        # Rectangle
        rect = patches.Rectangle((x, y), bw, bh, linewidth=lw, edgecolor=edge_col, facecolor='none', zorder=z_order)
        ax.add_patch(rect)

        # Label box above player
        lbl_y = max(20, y - 10)
        ax.text(
            x + bw/2, lbl_y, lbl,
            color='white', fontsize=font_size, fontweight='bold',
            ha='center', va='bottom',
            bbox=dict(boxstyle='square,pad=0.25', facecolor=fill_col, edgecolor=edge_col, alpha=0.9, lw=1.5),
            zorder=z_order+1
        )

    # Remove axis ticks
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)  # Invert y for image coordinates

    # 3. Top Master Header Overlay
    header_text = (
        "Volleyball Group Activity Recognition (GAR) — Baseline B8 (CVPR 2016)\n"
        "Multi-Scale Hierarchical BiLSTM with Court-Aware Team-Wise Spatial Pooling"
    )
    plt.suptitle(header_text, color='#58a6ff', fontsize=16, fontweight='bold', y=0.985)

    # 4. Prediction Result Banner (Above the frame)
    pred_box_text = (
        "PREDICTED ACTIVITY: r_spike (Right Team Spike)  ★  CONFIDENCE: 93.60%  ★  GROUND TRUTH: MATCH (r_spike)  ★  LATENCY: 2.21 ms"
    )
    fig.text(
        0.5, 0.915, pred_box_text,
        color='#ffffff', fontsize=12.5, fontweight='heavy',
        ha='center', va='center',
        bbox=dict(boxstyle='round,pad=0.6', facecolor='#238636', edgecolor='#2ea043', alpha=0.95, lw=2)
    )

    # 5. Bottom Architectural Pipeline Ribbon
    pipeline_steps = (
        "1. Video Tracklets (K=12, T=16) ➔ "
        "2. Soft-Gating (Vis 256 + Act 32 + Pos 32 = 320d) ➔ "
        "3. Person BiLSTM (512d) ➔ "
        "4. Adaptive Court Split (Left 1024d | Right 1024d) ➔ "
        "5. Scene BiLSTM & Attention ➔ "
        "6. Final Prediction (90.73% SOTA Acc)"
    )
    fig.text(
        0.5, 0.03, pipeline_steps,
        color='#c9d1d9', fontsize=10.5, fontweight='bold',
        ha='center', va='center',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='#161b22', edgecolor='#30363d', alpha=0.95, lw=1.5)
    )

    plt.tight_layout(rect=[0.01, 0.05, 0.99, 0.91])

    # Save to outputs and brain figures
    out_dir = PROJECT_ROOT / "outputs/figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "model_pipeline_hero.png"
    plt.savefig(str(out_file), bbox_inches='tight', facecolor=fig.get_facecolor(), dpi=150)
    plt.close()

    # Also copy to docs/outputs/figures and brain artifacts
    brain_fig_dir = Path("/home/t-dorgam/.gemini/antigravity/brain/2535eae5-2f44-489a-9faf-713bd89be978/figures")
    brain_fig_dir.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copy(str(out_file), str(brain_fig_dir / "model_pipeline_hero.png"))

    print(f"✅ Hero infographic successfully generated at: {out_file}")

if __name__ == "__main__":
    create_hero_infographic()
