"""
Generate individual, cohesive architectural diagrams for Baselines B1, B3, B4, B5, B7, and B8
styled with the exact same visual language and color palette as the master paper-style figure.
"""

import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def draw_card(title, baseline_tag, acc_str, f1_str, components, out_name):
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=180)
    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#ffffff')
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis('off')
    
    # Outer card container
    card = patches.FancyBboxPatch(
        (2, 2), 96, 38,
        boxstyle="round,pad=0.5,rounding_size=1.2",
        edgecolor='#cbd5e1', facecolor='#f8fafc', linewidth=1.5
    )
    ax.add_patch(card)
    
    # Header banner
    is_b8 = "B8" in baseline_tag
    header_color = '#059669' if is_b8 else '#1e293b'
    banner = patches.FancyBboxPatch(
        (2, 32), 96, 8,
        boxstyle="round,pad=0.2,rounding_size=1.0",
        edgecolor=header_color, facecolor=header_color, linewidth=1
    )
    ax.add_patch(banner)
    
    ax.text(5, 36, f"ARCHITECTURE: {baseline_tag} — {title}", fontsize=11, fontweight='bold', color='#ffffff', va='center')
    ax.text(94, 36, f"Test Acc: {acc_str} | F1: {f1_str}", fontsize=9.5, fontweight='bold', color='#34d399' if is_b8 else '#facc15', ha='right', va='center')
    
    # Draw pipeline blocks
    n_blocks = len(components)
    block_w = (88 - (n_blocks - 1) * 4) / n_blocks
    start_x = 6
    
    for i, (name, dim_str, desc, col) in enumerate(components):
        bx = start_x + i * (block_w + 4)
        by = 10
        bw = block_w
        bh = 17
        
        # Block rectangle
        blk = patches.FancyBboxPatch(
            (bx, by), bw, bh,
            boxstyle="round,pad=0.3,rounding_size=0.8",
            edgecolor='#64748b', facecolor=col, linewidth=1.2
        )
        ax.add_patch(blk)
        
        # Block text
        ax.text(bx + bw/2, by + bh - 3.5, name, fontsize=9, fontweight='bold', color='#0f172a', ha='center', va='center')
        ax.text(bx + bw/2, by + bh - 7.5, dim_str, fontsize=8, color='#334155', ha='center', va='center')
        
        # Multi-line desc
        desc_lines = desc.split('\n')
        for dl_idx, dl in enumerate(desc_lines):
            ax.text(bx + bw/2, by + 5.5 - dl_idx * 2.5, dl, fontsize=7.2, color='#475569', ha='center', va='center')
            
        # Arrow between blocks
        if i < n_blocks - 1:
            ax.annotate('', xy=(bx + bw + 3.8, by + bh/2), xytext=(bx + bw + 0.2, by + bh/2),
                        arrowprops=dict(facecolor='#64748b', edgecolor='#64748b', width=1.2, headwidth=4))

    # Bottom summary / Key Insight
    if is_b8:
        insight = "★ SOTA Champion: Court-Aware Net Partitioning ($x=0.52$) prevents defensive noise from corrupting spiker signal + Soft-Gating ($\gamma=0.6$)."
        insight_col = '#065f46'
    elif "B7" in baseline_tag:
        insight = "Paper Baseline: Global max pooling loses court spatial semantics (Left/Right symmetry ambiguity)."
        insight_col = '#1e3a8a'
    elif "B5" in baseline_tag:
        insight = "Player dynamics modeled, but lacks scene-level BiLSTM temporal interaction across rally."
        insight_col = '#374151'
    elif "B4" in baseline_tag:
        insight = "Scene-level temporal modeling, but lacks individual player bounding-box isolation."
        insight_col = '#374151'
    elif "B3" in baseline_tag:
        insight = "Player crops isolated with court pooling, but strictly static ($T=1$ frame, zero temporal context)."
        insight_col = '#374151'
    else: # B1
        insight = "Static single frame full scene. Naive baseline vulnerable to court clutter and background bias."
        insight_col = '#374151'
        
    ax.text(50, 5.2, insight, fontsize=8, fontweight='bold', color=insight_col, ha='center', va='center',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#ffffff', edgecolor='#cbd5e1', linewidth=0.8))
    
    out_path = f'outputs/figures/{out_name}.png'
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"Generated: {out_path}")

def main():
    os.makedirs('outputs/figures', exist_ok=True)
    
    c_cnn = '#e2e8f0'      # Slate
    c_crop = '#fef08a'     # Yellow
    c_pool = '#fed7aa'     # Orange
    c_lstm = '#bfdbfe'     # Blue
    c_hier = '#bbf7d0'     # Green
    c_fuse = '#ddd6fe'     # Purple
    c_out = '#fbcfe8'      # Pink

    # B1: Static Full Scene
    draw_card(
        "Static Full Scene CNN", "Baseline 1", "79.81%", "0.7981",
        [
            ("Raw Frame", "T=1 (1080p)", "Full match view\nNo person crops", c_cnn),
            ("ResNet-50", "d = 2048", "Global Avg Pool\nPretrained features", c_pool),
            ("Linear Layer", "d = 8", "Softmax classifier\nDirect logits", c_out)
        ],
        "arch_b1_static_scene"
    )

    # B3: Static Person Crops + Court Pooling
    draw_card(
        "Person Crops + Court Pool", "Baseline 3", "83.47%", "0.8351",
        [
            ("12 Player Crops", "T=1 (224x224)", "Individual crops\nStatic keyframe", c_crop),
            ("12x ResNet-50", "12 x 2048", "Person features\nFine-tuned backbone", c_cnn),
            ("Court Max-Pool", "Z_L || Z_R (4096)", "Net boundary split\nLeft / Right teams", c_pool),
            ("Classifier", "d = 8", "FC Head\nCross-Entropy", c_out)
        ],
        "arch_b3_court_crops"
    )

    # B4: Scene-Level Temporal BiLSTM
    draw_card(
        "Scene Temporal BiLSTM", "Baseline 4", "82.65%", "0.8265",
        [
            ("Scene Sequence", "T=9 Frames", "Full court views\nTemporal sequence", c_cnn),
            ("ResNet-50", "9 x 2048", "Frame-level\nspatial embeddings", c_crop),
            ("Scene BiLSTM", "d = 512", "Temporal rally\nforward + backward", c_lstm),
            ("Classifier", "d = 8", "Final state h_T\nLogits output", c_out)
        ],
        "arch_b4_temporal_scene"
    )

    # B5: Player-Level Temporal BiLSTM + Court Pool
    draw_card(
        "Player BiLSTM + Court Pool", "Baseline 5", "84.82%", "0.8485",
        [
            ("12 Player Tracks", "T=9 Frames", "Tracked crops\nPlayer dynamics", c_crop),
            ("12x Person BiLSTM", "12 x 512", "LSTM 1 temporal\nmotion tracking", c_lstm),
            ("Court Max-Pool", "Z_L || Z_R (1024)", "Team partitioning\nMax over teammates", c_pool),
            ("Classifier", "d = 8", "Activity Softmax\nLoss minimization", c_out)
        ],
        "arch_b5_player_bilstm"
    )

    # B7: Global Hierarchical BiLSTM (Ibrahim et al. 2016)
    draw_card(
        "Hierarchical BiLSTM (Global)", "Baseline 7", "89.45%", "0.8943",
        [
            ("12 Player Tracks", "T=16 Frames", "Tracked crops\nFull rally window", c_crop),
            ("Person BiLSTM", "12 x 512 (LSTM 1)", "Player dynamics\n12 parallel streams", c_lstm),
            ("Global Max-Pool", "d = 512", "Global pool (all 12)\nLoses court sides", c_pool),
            ("Scene BiLSTM", "d = 512 (LSTM 2)", "Temporal scene flow\nInter-player pooling", c_hier),
            ("Classifier", "d = 8", "Activity logits\nIbrahim baseline", c_out)
        ],
        "arch_b7_global_hierarchical"
    )

    # B8: Team-Wise Hierarchical BiLSTM (Ours)
    draw_card(
        "Team-Wise Hierarchical BiLSTM + Soft-Gating", "Baseline 8 (Ours)", "90.73%", "0.9107",
        [
            ("12 Player Tracks", "T=16 Frames", "Unified tracklets\nResNet-50 features", c_crop),
            ("12x Person BiLSTM", "12 x 512 (LSTM 1)", "Individual motion\nApproach + Jump", c_lstm),
            ("Court Team-Pool", "Z_L || Z_R (1024)", "Net boundary split\nPreserves tactics", c_pool),
            ("Scene BiLSTM", "d = 512 (LSTM 2)", "Team interaction\nGlobal match flow", c_hier),
            ("Soft-Gating", "gamma = 0.6", "Attention alpha_i\n+ Residual skip", c_fuse),
            ("Classifier", "d = 8", "Right Spike (93.6%)\nMacro F1: 0.9107", c_out)
        ],
        "arch_b8_teamwise_hierarchical"
    )

if __name__ == '__main__':
    main()
