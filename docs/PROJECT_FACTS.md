# Project Facts & Technical Truth Source
## Group Activity Recognition (GAR) on the Volleyball Dataset

---

## 1. Dataset Facts & Splits
- **Dataset Name:** Volleyball Dataset (Ibrahim et al., CVPR 2016).
- **Domain:** Multi-agent sports video activity recognition (collective group activity & individual atomic player actions).
- **Total Videos:** 55 professional volleyball matches.
- **Total Annotated Clips:** 4,830 clips (each centered on an annotated keyframe, with continuous frames spanning $\pm 20$ frames).
- **Total Player Crop Annotations:** 56,327 individual player bounding box annotations on keyframes.
- **Official Evaluation Protocol:** 3-fold video-disjoint split (zero match or video leakage across splits):
  - **Train Split (24 videos):** `[1, 3, 6, 7, 10, 13, 15, 16, 18, 22, 23, 31, 32, 36, 38, 39, 40, 41, 42, 48, 50, 52, 53, 54]` — **2,152 clips** (44.6%)
  - **Validation Split (15 videos):** `[0, 2, 8, 12, 17, 19, 24, 26, 27, 28, 30, 33, 46, 49, 51]` — **1,341 clips** (27.8%)
  - **Test Split (16 videos):** `[4, 5, 9, 11, 14, 20, 21, 25, 29, 34, 35, 37, 43, 44, 45, 47]` — **1,337 clips** (27.7%)
- **Video Resolutions & Aspect Ratios:**
  - 47 videos recorded at $1280 \times 720$ (16:9).
  - 8 videos recorded at $1920 \times 1080$ (16:9) — Video IDs: `['2', '37', '38', '39', '40', '41', '44', '45']`.
  - Coordinate normalization requires a dynamic $2/3$ scaling factor for 1080p videos to prevent spatial court distortion.

---

## 2. Class Taxonomies

### Group Activities (8 Classes — Target Variable)
Collective activities performed by the teams in the volleyball rally (total: 4,830 clips):
1. `l-pass` (826 clips, 17.10%): Left team receiving / passing the ball.
2. `r-pass` (801 clips, 16.58%): Right team receiving / passing the ball.
3. `r_set` (644 clips, 13.33%): Right team setting the ball.
4. `l-spike` (642 clips, 13.29%): Left team executing an attack hit / spike.
5. `l_set` (632 clips, 13.08%): Left team setting the ball.
6. `r_spike` (623 clips, 12.90%): Right team executing an attack hit / spike.
7. `l_winpoint` (367 clips, 7.60%): Left team celebrating a won point.
8. `r_winpoint` (295 clips, 6.11%): Right team celebrating a won point.

### Individual Atomic Player Actions (9 Classes — Upstream / Auxiliary)
Individual player poses and micro-actions annotated on the keyframe (total: 56,327 instances):
1. `standing`: 38,686 instances (68.68%) — Player standing upright without dynamic action.
2. `moving`: 5,120 instances (9.09%) — Player running, shuffling, or transitioning across the court.
3. `waiting`: 3,600 instances (6.39%) — Player in ready stance awaiting service or play.
4. `blocking`: 2,458 instances (4.36%) — Player airborne at the net with raised hands to stop attack.
5. `digging`: 2,333 instances (4.14%) — Player making an underhand pass or diving defense.
6. `setting`: 1,332 instances (2.36%) — Player setting or overhead passing the ball with both hands.
7. `falling`: 1,241 instances (2.20%) — Player falling to the ground after a dive, block, or landing.
8. `spiking`: 1,216 instances (2.16%) — Player airborne or swinging arm to attack the ball.
9. `jumping`: 341 instances (0.61%) — Player airborne for approach, set, or celebratory hop.

---

## 3. Official Model Mapping (Repository vs CVPR 2016 Paper)

| Model ID | Project Baseline (Inspired by Ibrahim et al. 2016) | Repository Script | Model Architecture Class | Scope & Input Modality | Test Acc | Macro F1 |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| **B1** | Baseline 1 | `scripts/train_b1.py` | `B1Classifier` | Fine-tuned ResNet-50 on Keyframe Full Frame ($1280 \times 720 \to 224 \times 224$) | **79.81%** | 0.8034 |
| **B3** | Baseline 3 | `scripts/train_b3_part_a.py` & `scripts/run_b3_part_b_and_c.py` | `B3PersonClassifier` + Court Pooling | ResNet-50 Person Classifier on BBox Crops + Court-Aware Max/Mean Pool | **83.47%** | 0.8398 |
| **B4** | Baseline 4 | `scripts/train_b4.py` / `scripts/train_b4_direct.py` | `B4SceneLSTM` / `B4DirectUnifiedLSTM` | Scene-Level Temporal BiLSTM on ResNet-50 GAP Features ($T=9$ frames) | **82.65%** | 0.8366 |
| **B5** | Baseline 5 | `scripts/train_b5.py` | `B5HierarchicalModel` | Person-Level Temporal BiLSTM + Court-Aware Spatial Pooling ($T=9$ tracklets) | **84.82%** | 0.8559 |
| **B7** | Baseline 7 | `scripts/train_b7.py` | `B7HierarchicalModel` | Two-level Hierarchical BiLSTM (Person LSTM + Global Max/Mean Pool + Scene LSTM, $T=16$) | **89.45%** | 0.8951 |
| **B8** | Baseline 8 (Proposed) | `scripts/train_b8.py` | `B8TeamHierarchicalModel` | Two-level Team-Wise Hierarchical BiLSTM (Person LSTM + Court-Aware Team Pool + Scene LSTM, $T=16$) | **90.73%** | **0.9107** |

*(Note: Baseline 2 in CVPR 2016 used an SVM baseline which was superseded by B3; Baseline 6 was a two-stage model without team partitioning superseded by B7 & B8. Baseline B8 establishes the top performance among frozen-feature recurrent architectures on ResNet-50, while modern end-to-end spatial transformers in the broader literature reach 94–95%+ as discussed in `docs/FUTURE_VISION.md`).*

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
