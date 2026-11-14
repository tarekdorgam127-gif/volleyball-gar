# Experimental Methodology & Training Progression
## Group Activity Recognition (GAR) Baselines B1 through B8

---

## 1. Experimental Overview & Hyperparameter Configuration

All models were trained under unified optimization protocols using PyTorch on an NVIDIA GeForce RTX 4050 Laptop GPU (CUDA):

| Baseline | Target Objective | Optimizer | Initial LR | LR Scheduler | Batch Size | Epochs / Patience | Loss Function | Regularization |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B1** | Group Activity (8 classes) | AdamW | $1 \times 10^{-4}$ | CosineAnnealingLR | 16 | 20 (Patience 5) | CrossEntropyLoss | Weight Decay $10^{-2}$, Dropout 0.5 |
| **B3 (Part A)** | Person Actions (9 classes) | AdamW | $1 \times 10^{-4}$ | CosineAnnealingLR | 32 | 15 (Patience 4) | CrossEntropyLoss | Weight Decay $10^{-2}$, Dropout 0.5 |
| **B4** | Group Activity (8 classes) | AdamW | $1 \times 10^{-3}$ | CosineAnnealingLR | 32 | 30 (Patience 7) | Label Smoothing (0.1) | LayerNorm, Dropout 0.4, Clip 1.0 |
| **B5** | Group Activity (8 classes) | AdamW | $1 \times 10^{-3}$ | CosineAnnealingLR | 32 | 30 (Patience 8) | Label Smoothing (0.1) | LayerNorm, Dropout 0.5, Clip 1.0 |
| **B7** | Group Activity (8 classes) | AdamW | $1 \times 10^{-3}$ | CosineAnnealingLR | 32 | 30 (Patience 10) | Label Smoothing (0.1) | LayerNorm, Dropout 0.5, Clip 1.0 |
| **B8** | Group Activity (8 classes) | AdamW | $1 \times 10^{-3}$ | CosineAnnealingLR | 32 | 30 (Patience 10) | Label Smoothing (0.1) | LayerNorm, Dropout 0.5, Clip 1.0 |

---

## 2. Baseline Architecture Evolution & Results

```mermaid
graph TD
    B1["B1: Static Frame ResNet-50\nVal: 75.32% | Test: 79.81%"] --> B4["B4: Scene Temporal BiLSTM\nVal: 77.93% | Test: 82.65%"]
    B3["B3: Person Crops + Court Pool\nVal: 80.69% | Test: 83.47%"] --> B5["B5: Player Temporal BiLSTM\nVal: 82.10% | Test: 84.82%"]
    B4 --> B7["B7: Global Hierarchical BiLSTM\nVal: 87.70% | Test: 89.45%"]
    B5 --> B7
    B7 --> B8["★ B8: Team-Wise Hierarchical BiLSTM\nVal: 88.89% | Test: 90.73%"]
    style B8 fill:#27ae60,stroke:#1e8449,stroke-width:3px,color:#fff
    style B7 fill:#2980b9,stroke:#1f618d,stroke-width:2px,color:#fff
```

### Detailed Progression:
1. **B1 — ResNet-50 Fine-tuned on Keyframe Scene:**
   - Evaluated single-frame classification without temporal modeling. Reached **79.81% Test Accuracy**. Strong on static events (e.g. `winpoint`), but frequently confused `spike` with `set` or `pass` due to lack of motion cues.
2. **B3 — ResNet-50 Person Action Classifier + Spatial Pooling:**
   - Fine-tuned on 56,327 cropped player bounding boxes. Part A achieved **82.35% Action Accuracy** on test crops. Part B/C applied Court-Aware Max/Mean pooling across players, pushing Group Activity Test Accuracy to **83.47%** (+3.66% over B1).
3. **B4 — Scene-Level Temporal BiLSTM:**
   - Bidirectional LSTM with temporal attention over 9 continuous frame features extracted from B1. Captured temporal flow of the ball and scene, reaching **82.65% Test Accuracy**.
4. **B5 — Player-Level Temporal BiLSTM + Court-Aware Pooling:**
   - Applied temporal BiLSTM directly to player tracklets across $T=9$ frames, followed by Court-Aware spatial pooling (Left vs Right). Captured individual player trajectories, achieving **84.82% Test Accuracy**.
5. **B7 — Hierarchical Deep Temporal BiLSTM (Global Spatial Pooling):**
   - Implemented two-level temporal modeling (Player BiLSTM $\to$ Global Max/Mean Pooling $\to$ Scene BiLSTM) with extended window $T=16$ and balanced soft-gating. Reached **89.45% Test Accuracy** and **0.8951 Macro F1**.
6. **B8 — Team-Wise Hierarchical Deep Temporal BiLSTM (Proposed SOTA):**
   - Preserved court duality by partitioning players into Left and Right teams prior to Scene LSTM modeling. Combined with adaptive net boundary and multi-scale skip residual fusion, achieving the landmark result:
     - **Test Accuracy: 90.73%**
     - **Validation Accuracy: 88.89%**
     - **Macro F1: 0.9107**
     - **Weighted F1: 0.9073**
