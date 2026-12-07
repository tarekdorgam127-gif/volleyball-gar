# Dataset Reference & Exploratory Data Analysis (EDA)
## Volleyball Group Activity Dataset (Ibrahim et al., CVPR 2016)

---

## Table of Contents
- [1. Overview & Dataset Topology](#1-overview--dataset-topology)
- [2. Split Protocol & Leakage Prevention](#2-split-protocol--leakage-prevention)
- [3. Group Activity Class Distribution](#3-group-activity-class-distribution)
- [4. Individual Atomic Action Imbalance](#4-individual-atomic-action-imbalance)
- [5. Cross-Class Activity-Action Heatmap](#5-cross-class-activity-action-heatmap)
- [6. Resolution Anomaly & Geometric Correction](#6-resolution-anomaly--geometric-correction)
- [7. Bounding Box Geometric Statistics](#7-bounding-box-geometric-statistics)

---

## 1. Overview & Dataset Topology

The **Volleyball Dataset** is the academic standard benchmark for multi-agent Group Activity Recognition (GAR). It consists of 55 professional volleyball matches recorded at 30 fps, segmented into 4,830 annotated video clips. Each clip is centered on an annotated keyframe, with 41 continuous video frames spanning ~1.3 seconds per rally snippet.

```mermaid
pie title Official Video-Disjoint Split (4,830 Clips Total)
    "Train (2,152 clips)" : 44.55
    "Validation (1,341 clips)" : 27.76
    "Test (1,337 clips)" : 27.68
```

### Dataset Topology Summary:

| Metric | Measured Value | Notes & Scope |
| :--- | :---: | :--- |
| **Total Match Videos** | 55 videos | Sourced from YouTube professional broadcasts |
| **Total Rally Clips** | 4,830 clips | Each annotated with group activity label |
| **Total Annotated BBoxes** | 56,327 instances | Individual player bounding boxes on keyframes |
| **Frames per Raw Clip** | 41 frames | 30 FPS (~1.37 seconds continuous window) |
| **Temporal Window ($T$)** | 16 frames | $K-8 \dots K+7$ optimal window used in B8 |
| **Players per Clip (Mean)** | 11.66 players | Min: 7, Max: 12, Median: 12 players |
| **Group Activity Classes** | 8 classes | Symmetric bilateral activities (Left vs Right) |
| **Atomic Action Classes** | 9 classes | Poses and atomic actions per player |

---

## 2. Split Protocol & Leakage Prevention

To ensure strict zero-leakage evaluation, clips from the same match video never appear across different splits. The official video-disjoint train/val/test split partitions the 55 videos (`24/15/16`) as follows:

| Split Name | Video Count | Video IDs Included | Clip Count | Percentage | Primary Purpose |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **Train** | 24 videos | `1, 3, 6, 7, 10, 13, 15, 16, 18, 22, 23, 31, 32, 36, 38, 39, 40, 41, 42, 48, 50, 52, 53, 54` | 2,152 | 44.55% | Backpropagation & feature learning |
| **Validation** | 15 videos | `0, 2, 8, 12, 17, 19, 24, 26, 27, 28, 30, 33, 46, 49, 51` | 1,341 | 27.76% | Hyperparameter tuning & early stopping checkpoint selection |
| **Test** | 16 videos | `4, 5, 9, 11, 14, 20, 21, 25, 29, 34, 35, 37, 43, 44, 45, 47` | 1,337 | 27.68% | Official holdout generalization benchmark |

---

## 3. Group Activity Class Distribution

The target group activities represent collective tactical events in volleyball. Computed directly from raw annotation files across all 55 videos (4,830 clips):

<p align="center">
  <img src="../outputs/figures/group_activity_dist.png" alt="Group Activity Distribution" width="85%">
</p>

| Class Name | Train Clips | Val Clips | Test Clips | Total Clips | Dataset Share | Tactical Description |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`l-pass`** | 378 | 222 | 226 | 826 | 17.10% | Left team receiving or underhand passing the ball |
| **`r-pass`** | 353 | 238 | 210 | 801 | 16.58% | Right team receiving or underhand passing the ball |
| **`r_set`** | 283 | 169 | 192 | 644 | 13.33% | Right team setter positioning ball for an attacker |
| **`l-spike`** | 289 | 174 | 179 | 642 | 13.29% | Left team attacking the ball over the net |
| **`l_set`** | 304 | 160 | 168 | 632 | 13.08% | Left team setter positioning ball for an attacker |
| **`r_spike`** | 261 | 189 | 173 | 623 | 12.90% | Right team attacking the ball over the net |
| **`l_winpoint`** | 161 | 104 | 102 | 367 | 7.60% | Left team successfully earning a point / celebration |
| **`r_winpoint`** | 123 | 85 | 87 | 295 | 6.11% | Right team successfully earning a point / celebration |
| **Total** | **2,152** | **1,341** | **1,337** | **4,830** | **100.00%** | Comprehensive multi-agent coverage |

---

## 4. Individual Atomic Action Imbalance

Atomic actions are annotated per player on keyframes (56,327 total annotations). Computed directly from raw annotations:

<p align="center">
  <img src="../outputs/figures/individual_action_dist.png" alt="Individual Player Action Distribution" width="85%">
</p>

| Action Class | Total Instances | Percentage | Imbalance Ratio vs Majority | Primary Tactical Role |
| :--- | :---: | :---: | :---: | :--- |
| **`standing`** | 38,686 | 68.68% | $1.0\times$ (Majority) | Player standing upright awaiting rally movement |
| **`moving`** | 5,120 | 9.09% | $7.6\times$ fewer | Player transitioning or repositioning across court |
| **`waiting`** | 3,600 | 6.39% | $10.7\times$ fewer | Player in defensive athletic ready position |
| **`blocking`** | 2,458 | 4.36% | $15.7\times$ fewer | Defensive players at the net with raised arms |
| **`digging`** | 2,333 | 4.14% | $16.6\times$ fewer | Defensive diving underhand contact to save ball |
| **`setting`** | 1,332 | 2.36% | $29.0\times$ fewer | Setter making overhead finger contact |
| **`falling`** | 1,241 | 2.20% | $31.2\times$ fewer | Player hitting the floor after dive or block landing |
| **`spiking`** | 1,216 | 2.16% | $31.8\times$ fewer | Attacker airborne striking ball downwards |
| **`jumping`** | 341 | 0.61% | $113.4\times$ fewer | Player airborne for jump set, approach, or block |

> [!IMPORTANT]
> **Why Balanced Projection Was Critical:**
> Notice that `setting` accounts for only **2.36%** of player crops, while `standing` accounts for **68.68%**. In early baselines, when setters crouched, the upstream classifier mispredicted `falling` or `digging` with 0.0% probability for `setting`. This directly motivated the **Balanced Projection Layer** in Baseline B8, which projects upstream actions into a regulated 32-d subspace alongside visual features (256-d) and positional features (32-d) so false action probabilities cannot overpower visual features.

---

## 5. Cross-Class Activity-Action Heatmap

The relationship between individual actions and collective activities shows high correlation along tactical lines:

<p align="center">
  <img src="../outputs/figures/activity_action_heatmap.png" alt="Activity vs Action Co-occurrence Heatmap" width="85%">
</p>

- In `r_spike` and `l-spike`, the frequency of `spiking` on the attacking side strongly coincides with `blocking` on the opposing net side.
- In `r_winpoint` and `l_winpoint`, instances of `jumping` and `moving` spike dramatically due to team celebrations, while the opposing team remains `standing` or `falling`.

---

## 6. Resolution Anomaly & Geometric Correction

A crucial discovery from our deep error analysis is that the 55 match videos are split across two distinct video resolutions:

| Video Resolution | Video Count | Video IDs | Aspect Ratio | Standard Center $x_{\text{net}}$ | Normalized Center ($x/1280.0$) | Status without Fix |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **Standard 720p** | 47 videos | All other videos | 16:9 | $x \approx 640\text{ px}$ | **$0.50$ (Correct)** | Valid court partition |
| **Full HD 1080p** | 8 videos | `['2', '37', '38', '39', '40', '41', '44', '45']` | 16:9 | $x \approx 960\text{ px}$ | **$0.75$ (Distorted)** | Left team pooled into Right |

<p align="center">
  <img src="../outputs/figures/spatial_bbox_distribution.png" alt="Spatial Bounding Box Distribution on Court" width="85%">
</p>

### The Resolution Correction Formula:
To eliminate court distortion, bounding box coordinates for 1080p videos are pre-scaled by $2/3$ prior to normalization:
$$x_{\text{normalized}} = \begin{cases} \frac{x}{1280.0} & \text{if video is } 720\text{p} \\ \frac{x \times (2/3)}{1280.0} = \frac{x}{1920.0} & \text{if video is } 1080\text{p} \end{cases}$$

Combined with our **Adaptive Net Boundary Estimator**, this eliminated spatial assignment errors across all 55 matches.

---

## 7. Bounding Box Geometric Statistics

Keyframe player bounding box geometry reflects human player proportions:

| Bounding Box Metric | Minimum | Mean ($\mu$) | Median | Maximum | Std ($\sigma$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Width ($w$)** | 6 px | **58.1 px** | 56 px | 221 px | 20.3 px |
| **Height ($h$)** | 21 px | **125.9 px** | 125 px | 323 px | 30.8 px |
| **Aspect Ratio ($w/h$)** | 0.12 | **0.48** | 0.44 | 1.85 | 0.15 |
| **Centroid $x$ ($cx$)** | 0.04 | **0.51** | 0.51 | 0.98 | 0.22 |
| **Centroid $y$ ($cy$)** | 0.15 | **0.62** | 0.63 | 0.94 | 0.11 |
