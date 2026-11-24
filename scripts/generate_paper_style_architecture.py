"""
Generate paper-style hierarchical architecture diagram for Baseline 8 (Team-Wise Hierarchical BiLSTM)
Styled after the landmark CVPR/ICCV Group Activity Recognition paper figure, populated with our real
project data (crops, court images, exact formulas, dimensions, and test metrics).
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image

def main():
    os.makedirs('outputs/figures', exist_ok=True)
    out_path = 'outputs/figures/model_pipeline_paper_style.png'
    
    # Figure setup: high resolution widescreen canvas (1800 x 1000 at 150 dpi -> 12 x 6.67 inches)
    fig, ax = plt.subplots(figsize=(16, 9), dpi=200)
    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#ffffff')
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 90)
    ax.axis('off')
    
    # Fonts & Colors
    c_red = '#f87171'       # Coral Red
    c_green = '#4ade80'     # Soft Green
    c_blue = '#60a5fa'      # Soft Blue
    c_purple = '#c084fc'    # Soft Purple
    c_yellow = '#facc15'    # Soft Yellow
    c_pink = '#f472b6'      # Soft Pink
    c_cyan = '#38bdf8'      # Soft Cyan
    c_border = '#64748b'    # Slate Gray
    c_dark = '#0f172a'      # Deep Navy Text
    
    # =========================================================================
    # 1. TOP SECTION: 12 PLAYER CROPS + CNN FEATURE EXTRACTOR
    # =========================================================================
    # Dotted rounded bounding box for crops
    rect_top = patches.FancyBboxPatch(
        (33, 72.5), 123, 15.5,
        boxstyle="round,pad=0.5,rounding_size=1.5",
        edgecolor='#94a3b8', facecolor='#f8fafc',
        linestyle='--', linewidth=1.5
    )
    ax.add_patch(rect_top)
    
    # Load 12 player crops
    crop_xs = np.linspace(38, 151, 12)
    crop_y = 81.2
    
    for i, cx in enumerate(crop_xs):
        crop_path = f'data/processed/player_crops/test/4_94540_p{i}.jpg'
        if os.path.exists(crop_path):
            img_c = Image.open(crop_path).resize((50, 50))
            # Border for crop
            im_box = OffsetImage(img_c, zoom=0.55)
            ab = AnnotationBbox(im_box, (cx, crop_y), frameon=True,
                                bboxprops=dict(edgecolor='#cbd5e1', linewidth=1, facecolor='#ffffff'))
            ax.add_artist(ab)
            
        # Draw CNN block (trapezoid-like polygon)
        cnn_y = 75.8
        w_top, w_bot = 4.2, 3.2
        h_cnn = 2.0
        pts = np.array([
            [cx - w_top/2, cnn_y + h_cnn/2],
            [cx + w_top/2, cnn_y + h_cnn/2],
            [cx + w_bot/2, cnn_y - h_cnn/2],
            [cx - w_bot/2, cnn_y - h_cnn/2]
        ])
        poly = patches.Polygon(pts, closed=True, facecolor='#ffffff', edgecolor='#64748b', linewidth=1.2)
        ax.add_patch(poly)
        ax.text(cx, cnn_y, "CNN", fontsize=7.5, fontweight='bold', color='#1e293b',
                ha='center', va='center')
        
    # Top section label
    ax.text(94.5, 73.6, r"$\mathbf{P^0 \in \mathbb{R}^{12 \times 2048}}$   Initial Player ResNet-50 Features ($T=16$ Frames)",
            fontsize=9.5, fontweight='bold', color='#1e293b', ha='center', va='center')
    
    # Down arrow from top to G1
    ax.annotate('', xy=(94.5, 68.8), xytext=(94.5, 72.0),
                arrowprops=dict(facecolor='#64748b', edgecolor='#64748b', width=1.5, headwidth=6, shrink=0.05))

    # =========================================================================
    # 2. STAGE 1 (G1): PERSON-LEVEL TEMPORAL MODELING (LSTM 1)
    # =========================================================================
    # Court G1 on the left
    g1_path = 'outputs/figures/pipeline_parts/court_g1.png'
    if os.path.exists(g1_path):
        img_g1 = Image.open(g1_path).resize((160, 90))
        im_g1_box = OffsetImage(img_g1, zoom=0.7)
        ab_g1 = AnnotationBbox(im_g1_box, (16, 61), frameon=True,
                               bboxprops=dict(edgecolor='#cbd5e1', linewidth=1.2))
        ax.add_artist(ab_g1)
    
    ax.text(31, 61, r"$\mathbf{G^1}$", fontsize=12, fontweight='bold', color='#0f172a', ha='center', va='center')
    ax.annotate('', xy=(35, 61), xytext=(32.5, 61),
                arrowprops=dict(facecolor='#64748b', edgecolor='#64748b', width=1.2, headwidth=4))

    # G1 Container
    rect_g1 = patches.FancyBboxPatch(
        (35.5, 54), 120.5, 14,
        boxstyle="round,pad=0.5,rounding_size=1.0",
        edgecolor='#cbd5e1', facecolor='#ffffff', linewidth=1.2
    )
    ax.add_patch(rect_g1)
    
    # 12 Player blocks in G1 grouped by sub-teams (like reference paper)
    # 4 groups: 3 Red, 3 Green, 3 Blue, 3 Purple
    block_w = 4.8
    block_h = 3.6
    g1_y = 62.5
    
    # Colors for 12 players
    g1_colors = [c_red]*3 + [c_green]*3 + [c_blue]*3 + [c_purple]*3
    start_x = 38
    for i in range(12):
        bx = start_x + i * (block_w + 0.4)
        if i == 3 or i == 6 or i == 9:
            start_x += 1.0 # subtle gap between groups
            bx = start_x + i * (block_w + 0.4)
            
        r_blk = patches.Rectangle((bx, g1_y - block_h/2), block_w, block_h,
                                  facecolor=g1_colors[i], edgecolor='#475569', linewidth=0.8)
        ax.add_patch(r_blk)
        ax.text(bx + block_w/2, g1_y, rf"$P_{{{i+1}}}^0$", fontsize=7.5, fontweight='bold',
                color='#0f172a', ha='center', va='center')
        
    # G1 Text and Formula
    ax.text(38, 56.5, r"$\mathbf{F^1: \mathbb{R}^{12 \times 2048} \longrightarrow \mathbb{R}^{12 \times 512}}$   (Person BiLSTM - LSTM 1)",
            fontsize=8.5, fontweight='bold', color='#1e293b', ha='left', va='center')
    ax.text(90, 56.5, r"$\mathbf{P^1 \in \mathbb{R}^{12 \times 512}}$",
            fontsize=9, fontweight='bold', color='#1e293b', ha='center', va='center')
    ax.text(152, 60.5, r"$h_i^{(t)} = \mathrm{BiLSTM}_1(x_i^{(t)})$" + "\n" + r"$P_i^1 = [ \vec{h}_i^{(t)} \parallel \overleftarrow{h}_i^{(t)} ]$",
            fontsize=8.5, color='#0f172a', ha='right', va='center',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#f8fafc', edgecolor='#cbd5e1', linewidth=0.8))

    # Down arrow from G1 to G2
    ax.annotate('', xy=(94.5, 49.5), xytext=(94.5, 53.5),
                arrowprops=dict(facecolor='#64748b', edgecolor='#64748b', width=1.5, headwidth=6, shrink=0.05))

    # =========================================================================
    # 3. STAGE 2 (G2): COURT-AWARE TEAM-WISE POOLING
    # =========================================================================
    # Court G2 on the left
    g2_path = 'outputs/figures/pipeline_parts/court_g2.png'
    if os.path.exists(g2_path):
        img_g2 = Image.open(g2_path).resize((160, 90))
        im_g2_box = OffsetImage(img_g2, zoom=0.7)
        ab_g2 = AnnotationBbox(im_g2_box, (16, 42), frameon=True,
                               bboxprops=dict(edgecolor='#cbd5e1', linewidth=1.2))
        ax.add_artist(ab_g2)
        
    ax.text(31, 42, r"$\mathbf{G^2}$", fontsize=12, fontweight='bold', color='#0f172a', ha='center', va='center')
    ax.annotate('', xy=(35, 42), xytext=(32.5, 42),
                arrowprops=dict(facecolor='#64748b', edgecolor='#64748b', width=1.2, headwidth=4))

    # G2 Container
    rect_g2 = patches.FancyBboxPatch(
        (35.5, 35), 120.5, 14,
        boxstyle="round,pad=0.5,rounding_size=1.0",
        edgecolor='#cbd5e1', facecolor='#ffffff', linewidth=1.2
    )
    ax.add_patch(rect_g2)
    
    # 2 Large Team Blocks in G2: Left Team (Yellow, 6 players) and Right Team (Pink, 6 players)
    g2_y = 43.5
    start_x = 38
    # Left Team (Yellow)
    for i in range(6):
        bx = start_x + i * (block_w + 0.3)
        r_blk = patches.Rectangle((bx, g2_y - block_h/2), block_w, block_h,
                                  facecolor=c_yellow, edgecolor='#475569', linewidth=0.8)
        ax.add_patch(r_blk)
        ax.text(bx + block_w/2, g2_y, rf"$P_{{{i+1}}}^1$", fontsize=7.5, fontweight='bold',
                color='#0f172a', ha='center', va='center')
        
    # Right Team (Pink)
    start_x_r = start_x + 6 * (block_w + 0.3) + 3.0
    for i in range(6, 12):
        bx = start_x_r + (i - 6) * (block_w + 0.3)
        r_blk = patches.Rectangle((bx, g2_y - block_h/2), block_w, block_h,
                                  facecolor=c_pink, edgecolor='#475569', linewidth=0.8)
        ax.add_patch(r_blk)
        ax.text(bx + block_w/2, g2_y, rf"$P_{{{i+1}}}^1$", fontsize=7.5, fontweight='bold',
                color='#0f172a', ha='center', va='center')

    # G2 Text and Formula
    ax.text(38, 37.5, r"$\mathbf{F^2: \mathbb{R}^{12 \times 512} \longrightarrow \mathbb{R}^{1024}}$   (Court-Aware Max-Pooling across Net)",
            fontsize=8.5, fontweight='bold', color='#1e293b', ha='left', va='center')
    ax.text(92, 37.5, r"$\mathbf{P^2 \in \mathbb{R}^{1024}}$",
            fontsize=9, fontweight='bold', color='#1e293b', ha='center', va='center')
    ax.text(152, 41.5, r"$Z_{\mathrm{court}}^{(t)} = \left[ \max_{i \in \mathcal{T}_L} P_i^1 \parallel \max_{j \in \mathcal{T}_R} P_j^1 \right]$" + "\n" + r"$Z_{\mathrm{court}} = [ Z_{\mathrm{left}} \parallel Z_{\mathrm{right}} ] \in \mathbb{R}^{1024}$",
            fontsize=8.2, color='#0f172a', ha='right', va='center',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#f8fafc', edgecolor='#cbd5e1', linewidth=0.8))

    # Down arrow from G2 to G3
    ax.annotate('', xy=(94.5, 30.5), xytext=(94.5, 34.5),
                arrowprops=dict(facecolor='#64748b', edgecolor='#64748b', width=1.5, headwidth=6, shrink=0.05))

    # =========================================================================
    # 4. STAGE 3 (G3): GLOBAL SCENE-LEVEL TEMPORAL MODELING (LSTM 2)
    # =========================================================================
    # Court G3 on the left
    g3_path = 'outputs/figures/pipeline_parts/court_g3.png'
    if os.path.exists(g3_path):
        img_g3 = Image.open(g3_path).resize((160, 90))
        im_g3_box = OffsetImage(img_g3, zoom=0.7)
        ab_g3 = AnnotationBbox(im_g3_box, (16, 23), frameon=True,
                               bboxprops=dict(edgecolor='#cbd5e1', linewidth=1.2))
        ax.add_artist(ab_g3)
        
    ax.text(31, 23, r"$\mathbf{G^3}$", fontsize=12, fontweight='bold', color='#0f172a', ha='center', va='center')
    ax.annotate('', xy=(35, 23), xytext=(32.5, 23),
                arrowprops=dict(facecolor='#64748b', edgecolor='#64748b', width=1.2, headwidth=4))

    # G3 Container
    rect_g3 = patches.FancyBboxPatch(
        (35.5, 16), 120.5, 14,
        boxstyle="round,pad=0.5,rounding_size=1.0",
        edgecolor='#cbd5e1', facecolor='#ffffff', linewidth=1.2
    )
    ax.add_patch(rect_g3)
    
    # 12 Unified Player slots in G3 (All Cyan/Light Blue indicating Global Scene Cohesion)
    g3_y = 24.5
    start_x = 38
    for i in range(12):
        bx = start_x + i * (block_w + 0.3)
        r_blk = patches.Rectangle((bx, g3_y - block_h/2), block_w, block_h,
                                  facecolor=c_cyan, edgecolor='#475569', linewidth=0.8)
        ax.add_patch(r_blk)
        ax.text(bx + block_w/2, g3_y, rf"$P_{{{i+1}}}^2$", fontsize=7.5, fontweight='bold',
                color='#0f172a', ha='center', va='center')

    # G3 Text and Formula
    ax.text(38, 18.5, r"$\mathbf{F^3: \mathbb{R}^{1024} \longrightarrow \mathbb{R}^{512}}$   (Scene BiLSTM - LSTM 2 Interaction)",
            fontsize=8.5, fontweight='bold', color='#1e293b', ha='left', va='center')
    ax.text(92, 18.5, r"$\mathbf{S \in \mathbb{R}^{512}}$",
            fontsize=9, fontweight='bold', color='#1e293b', ha='center', va='center')
    ax.text(152, 22.5, r"$S^{(t)} = \mathrm{BiLSTM}_2(Z_{\mathrm{court}}^{(t)})$" + "\n" + r"$S = [ \vec{S}^{(T)} \parallel \overleftarrow{S}^{(1)} ] \in \mathbb{R}^{512}$",
            fontsize=8.5, color='#0f172a', ha='right', va='center',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#f8fafc', edgecolor='#cbd5e1', linewidth=0.8))

    # Down arrow from G3 to Fusion
    ax.annotate('', xy=(94.5, 11.8), xytext=(94.5, 15.5),
                arrowprops=dict(facecolor='#64748b', edgecolor='#64748b', width=1.5, headwidth=6, shrink=0.05))

    # =========================================================================
    # 5. HIERARCHICAL BALANCED SOFT-GATING & POOLING BAR
    # =========================================================================
    rect_fuse = patches.FancyBboxPatch(
        (35.5, 7.5), 120.5, 4.0,
        boxstyle="round,pad=0.4,rounding_size=0.8",
        edgecolor='#cbd5e1', facecolor='#f1f5f9', linewidth=1.2
    )
    ax.add_patch(rect_fuse)
    
    fuse_text = r"$\mathbf{F_{\mathrm{final}}} = \gamma \cdot \left( \sum_{i=1}^{12} \alpha_i P_i^1 \right) + (1 - \gamma) \cdot \mathbf{S} \quad\quad \alpha_i = \mathrm{Softmax}\left( \mathbf{w}^T \tanh(\mathbf{W}_h P_i^1 + \mathbf{W}_s \mathbf{S}) \right)$"
    ax.text(95.5, 9.5, fuse_text, fontsize=9.2, color='#0f172a', ha='center', va='center')

    # Down arrow to Final Decision
    ax.annotate('', xy=(95.5, 3.8), xytext=(95.5, 7.2),
                arrowprops=dict(facecolor='#64748b', edgecolor='#64748b', width=1.5, headwidth=6, shrink=0.05))

    # =========================================================================
    # 6. FINAL ACTIVITY CLASSIFICATION BOX
    # =========================================================================
    rect_out = patches.FancyBboxPatch(
        (70, 0.5), 51, 3.2,
        boxstyle="round,pad=0.4,rounding_size=0.8",
        edgecolor='#0f172a', facecolor='#ffffff',
        linestyle='--', linewidth=1.8
    )
    ax.add_patch(rect_out)
    
    out_text = r"$\mathbf{[ \ Right \ Spike \ Activity \ (r\_spike) \ | \ Conf: 93.6\% \ | \ Test \ Acc: 90.73\% \ ]}$"
    ax.text(95.5, 2.1, out_text, fontsize=9.5, fontweight='bold', color='#0f172a', ha='center', va='center')

    # =========================================================================
    # 7. BOTTOM-LEFT LEGEND BOX (Matching reference paper)
    # =========================================================================
    rect_leg = patches.FancyBboxPatch(
        (3.5, 1.0), 25, 13.5,
        boxstyle="round,pad=0.5,rounding_size=1.0",
        edgecolor='#94a3b8', facecolor='#f8fafc',
        linestyle='--', linewidth=1.4
    )
    ax.add_patch(rect_leg)
    
    # Legend thumbnail
    if os.path.exists(g2_path):
        img_thumb = Image.open(g2_path).resize((70, 40))
        im_thumb_box = OffsetImage(img_thumb, zoom=0.5)
        ab_thumb = AnnotationBbox(im_thumb_box, (8.5, 10.5), frameon=True,
                                  bboxprops=dict(edgecolor='#cbd5e1', linewidth=1.0))
        ax.add_artist(ab_thumb)
        
    ax.text(14.5, 11.2, "Court Split", fontsize=8, fontweight='bold', color='#1e293b', ha='left', va='center')
    ax.text(14.5, 9.8, r"$(x = 0.52)$", fontsize=7.5, color='#64748b', ha='left', va='center')
    
    # Symbols
    ax.text(7.5, 6.8, r"$\nabla$", fontsize=11, fontweight='bold', color='#0f172a', ha='center', va='center')
    ax.text(11.5, 6.8, "Max-Pooling", fontsize=7.8, color='#1e293b', ha='left', va='center')

    ax.text(7.5, 4.8, r"$\parallel$", fontsize=10, fontweight='bold', color='#0f172a', ha='center', va='center')
    ax.text(11.5, 4.8, "Concatenation", fontsize=7.8, color='#1e293b', ha='left', va='center')

    ax.text(7.5, 2.8, r"$\alpha_i$", fontsize=9.5, fontweight='bold', color='#d97706', ha='center', va='center')
    ax.text(11.5, 2.8, "Attention Gate", fontsize=7.8, color='#1e293b', ha='left', va='center')

    # Save high-res figure
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight', facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close()
    
    print(f"Master paper-style pipeline figure generated successfully at: {out_path}")

if __name__ == '__main__':
    main()
