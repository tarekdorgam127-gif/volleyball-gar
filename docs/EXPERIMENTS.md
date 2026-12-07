# Experimental Methodology & Training Progression
## Group Activity Recognition (GAR) Baselines B1 through B8

---

## 1. Experimental Overview & Hyperparameter Configuration

All models were trained under unified optimization protocols using PyTorch on an NVIDIA GeForce RTX 4050 Laptop GPU (CUDA):

| Baseline | Target Objective | Optimizer | Initial LR | LR Scheduler | Batch Size | Epochs / Patience | Loss Function | Regularization |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B1** | Group Activity (8 classes) | Adam | Backbone $10^{-4}$ / Head $5 \times 10^{-4}$ | ReduceLROnPlateau (pat=4, fac=0.5) | 32 | 30 (Best Ep 25) | CrossEntropyLoss | Weight Decay $10^{-4}$, Dropout 0.5 |
| **B3 (Part A)** | Person Actions (9 classes) | AdamW | $1 \times 10^{-4}$ | CosineAnnealingLR | 32 | 15 (Patience 4) | CrossEntropyLoss | Weight Decay $10^{-2}$, Dropout 0.5 |
| **B4** | Group Activity (8 classes) | AdamW | $1 \times 10^{-3}$ | CosineAnnealingLR | 32 | 30 (Patience 7) | Label Smoothing (0.1) | LayerNorm, Dropout 0.4, Clip 1.0 |
| **B5** | Group Activity (8 classes) | AdamW | $1 \times 10^{-3}$ | CosineAnnealingLR | 32 | 30 (Patience 8) | Label Smoothing (0.1) | LayerNorm, Dropout 0.5, Clip 1.0 |
| **B7** | Group Activity (8 classes) | AdamW | $1 \times 10^{-3}$ | CosineAnnealingLR | 32 | 30 (Patience 10) | Label Smoothing (0.1) | LayerNorm, Dropout 0.5, Clip 1.0 |
| **B8** | Group Activity (8 classes) | AdamW | $1 \times 10^{-3}$ | CosineAnnealingLR | 32 | 30 (Patience 10) | Label Smoothing (0.1) | LayerNorm, Dropout 0.5, Clip 1.0 |

---

## 2. Baseline Architecture Evolution & Results

```mermaid
graph TD
    B1["B1: Static Frame ResNet-50\nVal: 76.70% | Test: 79.81%"] --> B4["B4: Scene Temporal BiLSTM\nVal: 77.93% | Test: 82.65%"]
    B3["B3: Person Crops + Court Pool\nVal: 80.69% | Test: 83.47%"] --> B5["B5: Player Temporal BiLSTM\nVal: 82.10% | Test: 84.82%"]
    B4 --> B7["B7: Global Hierarchical BiLSTM\nVal: 87.70% | Test: 89.45%"]
    B5 --> B7
    B7 --> B8["★ B8: Team-Wise Hierarchical BiLSTM\nVal: 88.89% | Test: 90.73%"]
    style B8 fill:#27ae60,stroke:#1e8449,stroke-width:3px,color:#fff
    style B7 fill:#2980b9,stroke:#1f618d,stroke-width:2px,color:#fff
```

### Detailed Progression:
1. **B1 — ResNet-50 Fine-tuned on Keyframe Scene:**
   - Evaluated single-frame classification without temporal modeling. Reached **79.81% Test Accuracy** (Best Val: 76.70% at epoch 25 of 30). Strong on static events (e.g. `winpoint`), but frequently confused `spike` with `set` or `pass` due to lack of motion cues.
2. **B3 — ResNet-50 Person Action Classifier + Spatial Pooling:**
   - Fine-tuned on 56,327 cropped player bounding boxes. Part A achieved **82.64% Action Accuracy** (balanced accuracy: **65.92%**) on test crops (`outputs/statistics/b3_part_a_results.json`). Part B/C applied Court-Aware Max/Mean pooling across players, pushing Group Activity Test Accuracy to **83.47%** (+3.66% over B1).
3. **B4 — Scene-Level Temporal BiLSTM ($T=10$):**
   - `B4SceneLSTM` (`scripts/train_b4.py`, `5.98M` params) over `10` continuous frame features extracted from B1 achieved **82.27% Test Accuracy** (Best Val: `77.70%`, `outputs/statistics/b4_results.json`). `B4-Direct` (`scripts/train_b4_direct.py`, `26.35M` total params with frozen backbone, `best_epoch=1`) achieved **82.65% Test Accuracy** (Best Val: `77.93%`, Macro F1: `0.8366`, `outputs/statistics/b4_direct_results.json`).
4. **B5 — Player-Level Temporal BiLSTM + Court-Aware Pooling:**
   - Applied temporal BiLSTM directly to player tracklets across $T=9$ frames, followed by Court-Aware spatial pooling (Left vs Right). Captured individual player trajectories, achieving **84.82% Test Accuracy** (Best Val: 82.10%).
5. **B7 — Hierarchical Deep Temporal BiLSTM (Global Spatial Pooling):**
   - Implemented two-level temporal modeling (Player BiLSTM $\to$ Global Max/Mean Pooling $\to$ Scene BiLSTM) with extended window $T=16$ and balanced feature projection. Reached **89.45% Test Accuracy** (Best Val: 87.70%) and **0.8951 Macro F1**.
6. **B8 — Team-Wise Hierarchical Deep Temporal BiLSTM (Ours):**
   - Preserved court duality by partitioning players into Left and Right teams prior to Scene LSTM modeling, combined with adaptive net boundary, balanced projection, and multi-scale skip residual fusion:
     - **Test Accuracy: 90.73%** (Best Val: **88.89%** at epoch 27)
     - **Delta vs B1:** $+10.92\%$
     - **Delta vs B7:** $+1.28\%$ (17 clips difference on 1,337 test clips; note that B8 has **2.89M** parameters vs **2.10M** in B7, so component contributions are not isolated and there is a capacity confound)
     - **Macro F1: 0.9107**
     - **Weighted F1: 0.9073**

---

## 3. Generalization Gap & Overfitting Analysis

<p align="center">
  <img src="../outputs/figures/audit_fig3_train_val_curves.png" alt="Training vs Validation Accuracy Across Baselines" width="85%">
</p>

### Scientific Observations on Model Capacity:
- On logged training histories (e.g., B7 reaches `99.95%` train accuracy vs `87.70%` val in `outputs/statistics/b7_results.json`), deep recurrent models saturate the `2,152` training clips. Note that `outputs/statistics/b8_results.json` has `history: []`, so B8's per-epoch training curve is not logged in JSON (`audit_fig3_train_val_curves.png` was generated prior to the `--eval_only` overwrite).
- **Mitigation Techniques Deployed:**
  1. Label smoothing ($0.1$) on classification cross-entropy loss.
  2. Dropout ($0.5$) applied across input projections, recurrent states, and classifier heads.
  3. Weight decay ($10^{-2}$) and gradient norm clipping ($1.0$).
  4. Early stopping and checkpoint selection used validation accuracy; test error analysis informed design decisions.
