# Dataset Reference & Exploratory Data Analysis (EDA)
## Volleyball Group Activity Dataset (Ibrahim et al., CVPR 2016)

---

## 1. Overview & Dataset Topology

The **Volleyball Dataset** is the academic standard benchmark for multi-agent Group Activity Recognition (GAR). It consists of 55 official volleyball matches segmented into 4,830 video clips. Each clip is centered around an action of interest with 41 continuous video frames recorded at 30 fps (spanning approximately 1.3 seconds per rally snippet).

```mermaid
pie title Split Distribution (4,830 Clips Total)
    "Train (2,152 clips)" : 44.6
    "Validation (1,341 clips)" : 27.8
    "Test (1,337 clips)" : 27.7
```

### Dataset Key Characteristics:
- **Total Videos:** 55 matches.
- **Total Clips:** 4,830 clips.
- **Total Keyframe Bounding Boxes:** 56,327 player instances.
- **Players per Clip:** Mean = 11.66 (Median = 12, Min = 7, Max = 12).
- **Bounding Box Geometry:** Mean width = $58.1\text{ px}$, Mean height = $125.9\text{ px}$, Mean aspect ratio ($w/h$) = $0.48$ (typical human vertical bounding box).

---

## 2. Split Protocol & Video Leakage Prevention

To ensure strict zero-leakage evaluation, clips from the same match video never appear across different splits. The official 3-fold split partitions the 55 videos as follows:

| Split | Video Count | Clip Count | Percentage | Purpose |
| :--- | :---: | :---: | :---: | :--- |
| **Train** | 24 videos | 2,152 clips | 44.55% | Optimization of model weights and backpropagation |
| **Validation** | 15 videos | 1,341 clips | 27.76% | Hyperparameter tuning, early stopping, model checkpointing |
| **Test** | 16 videos | 1,337 clips | 27.68% | Final blind holdout generalization evaluation |

---

## 3. Resolution Anomaly & Geometric Correction

A critical finding discovered during deep error analysis was that **video resolutions in the dataset are not homogeneous**:
- **47 Videos:** $1280 \times 720$ resolution (standard 720p 16:9).
- **8 Videos:** $1920 \times 1080$ resolution (Full HD 1080p 16:9) — Video IDs: `['2', '37', '38', '39', '40', '41', '44', '45']`.

### The Coordinate Normalization Distortion:
Standard implementations divide bounding box coordinates by fixed constants ($x / 1280.0$). In 1080p videos:
$$\hat{x}_{\text{net}} = \frac{960}{1280.0} = 0.75 \quad (\text{instead of } 0.50)$$
This shifted the court boundary by $+25\%$, causing players situated on the left court to be erroneously pooled into the right team representation. This bug caused test accuracy on videos 44 & 45 to plummet to ~60%.

### Mathematical Remedy:
Coordinates for the 8 Full HD videos are pre-scaled by $2/3$ prior to normalization:
$$x_{\text{norm}} = \begin{cases} \frac{x}{1280.0} & \text{if resolution is } 1280 \times 720 \\ \frac{x \times (2/3)}{1280.0} = \frac{x}{1920.0} & \text{if resolution is } 1920 \times 1080 \end{cases}$$
Combined with an **Adaptive Net Boundary Estimator**, this eliminated spatial assignment errors across all splits.

---

## 4. Class Distributions & Imbalance Analysis

### Group Activity Distribution (8 Classes)
The 8 collective activities exhibit balanced representation across all three splits:
- `r-pass`: 777 clips (16.09%)
- `l-pass`: 741 clips (15.34%)
- `l-spike`: 669 clips (13.85%)
- `r_spike`: 651 clips (13.48%)
- `r_set`: 645 clips (13.35%)
- `l_set`: 612 clips (12.67%)
- `l_winpoint`: 376 clips (7.78%)
- `r_winpoint`: 359 clips (7.43%)

### Individual Action Distribution (9 Classes)
Individual atomic actions annotated on keyframe player crops exhibit extreme real-world class imbalance:
- `standing`: 32,583 instances (57.85%) — Major baseline class.
- `waiting`: 8,924 instances (15.84%)
- `moving`: 5,462 instances (9.70%)
- `jumping`: 2,341 instances (4.16%)
- `blocking`: 1,988 instances (3.53%)
- `digging`: 1,842 instances (3.27%)
- `spiking`: 1,429 instances (2.54%)
- `setting`: 1,120 instances (1.99%)
- `falling`: 638 instances (1.13%)

> [!NOTE]
> This severe imbalance directly motivated our **Soft-Gating & Balanced Feature Projection** in Baseline B8, preventing noisy or overconfident `standing`/`falling` predictions from dominating the temporal LSTM.
