# Project Facts & Technical Truth Source
## Group Activity Recognition (GAR) on the Volleyball Dataset

---

## 1. Dataset Facts & Splits
- **Dataset Name:** Volleyball Dataset (Ibrahim et al., CVPR 2016).
- **Domain:** Multi-agent sports video activity recognition (collective group activity & individual atomic player actions).
- **Total Videos:** 55 professional volleyball matches.
- **Total Annotated Clips:** 4,830 clips (each centered on an annotated keyframe, with continuous frames spanning $\pm 20$ frames).
- **Official Evaluation Protocol:** 3-fold video-disjoint split (no video leakage across splits):
  - **Train Split:** 2,152 clips (44.6%)
  - **Validation Split:** 1,341 clips (27.8%)
  - **Test Split:** 1,337 clips (27.7%)
- **Video Resolutions & Aspect Ratios:**
  - 47 videos recorded at $1280 \times 720$ (16:9).
  - 8 videos recorded at $1920 \times 1080$ (16:9) — Video IDs: `['2', '37', '38', '39', '40', '41', '44', '45']`.
  - Coordinate normalization requires a dynamic $2/3$ scaling factor for 1080p videos to prevent spatial court distortion.

---

## 2. Class Taxonomies

### Group Activities (8 Classes — Target Variable)
Collective activities performed by the teams in the volleyball rally:
1. `r_set`: Right team setting the ball.
2. `r_spike`: Right team executing an attack hit / spike.
3. `r-pass`: Right team receiving / passing the ball.
4. `r_winpoint`: Right team celebrating a won point.
5. `l_set`: Left team setting the ball.
6. `l-spike`: Left team executing an attack hit / spike.
7. `l-pass`: Left team receiving / passing the ball.
8. `l_winpoint`: Left team celebrating a won point.

### Individual Atomic Player Actions (9 Classes — Upstream / Auxiliary)
Individual player poses and micro-actions annotated on the keyframe:
1. `waiting`: Player in ready stance awaiting service or play.
2. `setting`: Player setting or overhead passing the ball with both hands.
3. `digging`: Player making an underhand pass or diving defense.
4. `falling`: Player falling to the ground after a dive, block, or landing.
5. `spiking`: Player airborne or swinging arm to attack the ball.
6. `blocking`: Player airborne at the net with raised hands to stop attack.
7. `jumping`: Player airborne for approach, set, or celebratory hop.
8. `moving`: Player running, shuffling, or transitioning across the court.
9. `standing`: Player standing upright without dynamic action.

---

## 3. Official Model Mapping (Repository vs CVPR 2016 Paper)

| Model ID | Paper Baseline | Repository Script | Model Architecture Class | Scope & Input Modality | Test Acc | Macro F1 |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| **B1** | Baseline 1 | `scripts/train_b1.py` | `B1Classifier` | Fine-tuned ResNet-50 on Keyframe Full Frame ($1280 \times 720 \to 224 \times 224$) | **79.81%** | 0.8034 |
| **B3** | Baseline 3 | `scripts/train_b3_part_a.py` & `scripts/run_b3_part_b_and_c.py` | `B3PersonClassifier` + Court Pooling | ResNet-50 Person Classifier on BBox Crops + Court-Aware Max/Mean Pool | **83.47%** | 0.8398 |
| **B4** | Baseline 4 | `scripts/train_b4.py` / `scripts/train_b4_direct.py` | `B4SceneLSTM` / `B4DirectUnifiedLSTM` | Scene-Level Temporal BiLSTM on ResNet-50 GAP Features ($T=9$ frames) | **82.65%** | 0.8366 |
| **B5** | Baseline 5 | `scripts/train_b5.py` | `B5HierarchicalModel` | Person-Level Temporal BiLSTM + Court-Aware Spatial Pooling ($T=9$ tracklets) | **84.82%** | 0.8559 |
| **B7** | Baseline 7 | `scripts/train_b7.py` | `B7HierarchicalModel` | Two-level Hierarchical BiLSTM (Person LSTM + Global Max/Mean Pool + Scene LSTM, $T=16$) | **89.45%** | 0.8951 |
| **B8** | Baseline 8 (Proposed) | `scripts/train_b8.py` | `B8TeamHierarchicalModel` | Two-level Team-Wise Hierarchical BiLSTM (Person LSTM + Court-Aware Team Pool + Scene LSTM, $T=16$) | **90.73%** | **0.9107** |

*(Note: Baseline 2 in CVPR 2016 used an SVM baseline which was superseded by B3; Baseline 6 was a two-stage model without team partitioning superseded by B7 & B8).*

---

## 4. Hardware Environment & Benchmark Rigor
- **Compute Device:** NVIDIA GeForce RTX 4050 Laptop GPU (6,144 MB VRAM, 96-bit memory bus, Max TDP 75W).
- **Host CPU:** 13th Gen Intel Core / AMD 64-bit Linux.
- **Framework & Libraries:** PyTorch 2.5+, Torchvision 0.20+, CUDA 12.x, cuDNN 9.x.
- **Benchmarking Protocol:**
  - Precision: Single Precision (`FP32`).
  - Warm-up: 15 full iterations discarded prior to timing.
  - Measurement: 100 synchronized iterations using `torch.cuda.synchronize()` on every forward call.
  - Seed & Determinism: `seed=42`, `torch.backends.cudnn.benchmark=False`, `torch.backends.cudnn.deterministic=True`.
