# Volleyball Group Activity Recognition (GAR)
## Hierarchical Deep Spatio-Temporal Models & Court-Aware Team Architectures

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.5](https://img.shields.io/badge/PyTorch-2.5-ee4c2c.svg)](https://pytorch.org/)
[![CUDA 12.x](https://img.shields.io/badge/CUDA-12.x-green.svg)](https://developer.nvidia.com/cuda-toolkit)
[![Volleyball Dataset](https://img.shields.io/badge/Dataset-Volleyball%20(CVPR%202016)-orange.svg)](https://github.com/mostafa-saad/deep-activity-rec)
[![Test Accuracy](https://img.shields.io/badge/Test%20Accuracy-90.73%25-success.svg)](#benchmark-results)

An end-to-end research and engineering implementation of Group Activity Recognition (GAR) extending the CVPR 2016 paper by **Ibrahim et al.** (*A Hierarchical Deep Temporal Model for Group Activity Recognition*). 

With an adaptive court net boundary estimator, balanced feature projection, and hierarchical multi-scale residual fusion, Baseline B8 achieves **90.73% Test Accuracy** and **0.9107 Macro F1** on the official 55-match Volleyball split (`seed=42`). Because B8 has **2.89M parameters** (`2,886,762`) compared to **2.10M** in B7 (`2,097,258`) and components were combined together, individual component contributions are not isolated and a parameter capacity confound remains.

---

<p align="center">
  <img src="./outputs/figures/model_pipeline_paper_style.png" alt="Hierarchical Deep Spatio-Temporal Model for Volleyball Group Activity Recognition (Paper-Style Architecture Pipeline)" width="100%">
</p>

---

### End-to-End Hierarchical Inference Demonstration (Full Attack Sequence)

<p align="center">
  <img src="./outputs/demos/figures/r_spike_full_rally_demo.gif" alt="Hierarchical BiLSTM Spike Recognition Rally Demo" width="100%">
</p>
<p align="center">
  <em>Live Qualitative Demonstration: Full Spike Attack Sequence from Approach Run & Jump to Apex Strike & Block Defense.<br>
  <strong>Evaluation Note:</strong> The video demo visualizes an extended 6.0s rally sequence (stitched around the attack for sports context and qualitative presentation), while the underlying model evaluates the collective action on a synchronized 16-frame ($T=16$, $0.53\text{s}$) temporal window around the annotated event keyframe.</em><br>
  <a href="./outputs/demos/videos/r_spike_full_rally_hierarchical.mp4">📥 <strong>Download High-Definition Video (MP4)</strong></a>
</p>

#### Multi-Stage Hierarchical Reasoning Breakdown
1. **Stage 1 — Person-Level Temporal Dynamics (LSTM 1):**
   Twelve parallel Bidirectional LSTMs track each individual player's posture, velocity, and action evolution across time ($h_i^{(t)} = \text{BiLSTM}(x_i^{(t)})$). As shown in the HUD above, Player #0 transitions from *moving (approach run)* to *jumping (takeoff)*, while Player #8 executes an assist *setting* motion and opponent defenders react.
2. **Stage 2 — Court-Aware Spatial Aggregation (LSTM 2):**
   The scene is dynamically partitioned at the net boundary ($x = 0.52$). Max-pooling and mean-pooling compute team-level feature representations ($Z_{\text{left}}$ for Defending Team and $Z_{\text{right}}$ for Attacking Team) before feeding a high-level Scene BiLSTM that models team-versus-team tactical interactions and the apex strike against the two-man block.
3. **Stage 3 — Attention Dynamics & Final Decision:**
   Temporal attention weights are learned across the 16 time steps to emphasize the keyframe attack phase. Player representations are aggregated via court-aware max and mean pooling to capture both individual striking dynamics (max-pool) and collective team defense (mean-pool), correctly classifying the collective rally event as **`r_spike` (Right Spike)** with **93.60% confidence** *(single-clip qualitative example)* and zero match leakage.

---

## Table of Contents  

- [Visual Showcase & Storyboards](#visual-demonstration--qualitative-showcase)
- [Benchmark Results](#benchmark-results)
- [Visual Confusion Matrices](#visual-confusion-matrix--baseline-generalization)
- [Latency & Computational Profile](#latency-and-computational-profile)
  - [Interactive Latency vs Batched Throughput](#latency-and-computational-profile)
  - [Model-Only Latency vs Streaming Reality](#model-only-latency-vs-end-to-end-streaming-reality)
- [Assumptions, Limitations & Honest Review](#assumptions-limitations--honest-review)
- [Model Architecture & Methodology](#architecture-of-baseline-b8)
- [Deep Error Analysis & Breakthroughs](#deep-error-analysis-the-5-breakthrough-fixes)
- [Future Research Vision](#future-research-vision)
- [Repository Structure](#repository-structure--documentation-index)
- [Quickstart & Reproducibility](#quickstart--reproducibility)

### Comprehensive Technical Dossiers  :

| Technical Dossier | Direct Link | Key Focus & Contents |
| :--- | :---: | :--- |
| **Dataset Reference & EDA** | [📄 `docs/DATASET.md`](./docs/DATASET.md) | 55 videos, 4,830 clips, 1080p resolution fix, geometric bbox statistics, class distributions |
| **ML Benchmarks & Profiling** | [📄 `docs/BENCHMARKS.md`](./docs/BENCHMARKS.md) | Standardized CUDA benchmarks ($B=1$ vs $B=32$), peak VRAM, unified throughput, temporal pooling vectorization |
| **Project Technical Truth Source** | [📄 `docs/PROJECT_FACTS.md`](./docs/PROJECT_FACTS.md) | Single source of truth, model-to-paper mapping, hardware specifications, class taxonomies |
| **Experimental Progression Log** | [📄 `docs/EXPERIMENTS.md`](./docs/EXPERIMENTS.md) | Historical progression from B1 to B8, hyperparameters, loss functions, learning rate schedules |
| **Deep Root Cause Error Analysis** | [📄 `docs/ERROR_ANALYSIS.md`](./docs/ERROR_ANALYSIS.md) | Detailed diagnoses of the 5 fatal bottlenecks and mathematical remedies (balanced projection, skip fusion) |
| **Next-Generation Research Roadmap** | [📄 `docs/FUTURE_VISION.md`](./docs/FUTURE_VISION.md) | Future directions beyond CVPR 2016: End-to-End training, Transformers, Actor-Relation Graphs, Multi-Task loss |

---

## Visual Demonstration & Qualitative Showcase

```
+--------------------------------------------------------------------------------------------------+
| Group Activity: r_spike (Right Spike) | Confidence: 93.60% (single-clip qualitative example) | MATCH |
+--------------------------------------------------------------------------------------------------+
|                                    [ NET BOUNDARY x=0.52 ]                                       |
|     LEFT TEAM (Defending / Blocking)            |            RIGHT TEAM (Attacking / Spiking)    |
|   [Player 1: waiting]    [Player 4: jumping]    |      [Player 7: moving]    [Player 10: standing]   |
|   [Player 2: waiting]    [Player 5: blocking]   |      [Player 8: standing]  [Player 11: SPIKING] ★  |
|   [Player 3: moving]     [Player 6: standing]   |      [Player 9: moving]    [Player 12: standing]   |
+--------------------------------------------------------------------------------------------------+
```

### Storyboard & Dynamic Attention Tracking
Our model dynamically computes spatio-temporal attention across all 12 players over 16 continuous video frames ($K-8 \dots K+7$), localizing key tactical actors (setters and spikers) without human guidance:

| Collective Activity | Temporal Storyboard (16 Frames) | Player Attention Heatmap (Key Actor) | Annotated Video Demo |
| :--- | :---: | :---: | :---: |
| **Right Spike (`r_spike`)** | [View Storyboard](./outputs/demos/figures/r_spike_4_94540_storyboard.png) | [View Attention](./outputs/demos/heatmaps/r_spike_4_94540_attention.png) | [Watch MP4 (93.6% Conf)](./outputs/demos/videos/r_spike_4_94540.mp4) |
| **Left Spike (`l-spike`)** | [View Storyboard](./outputs/demos/figures/l-spike_4_48960_storyboard.png) | [View Attention](./outputs/demos/heatmaps/l-spike_4_48960_attention.png) | [Watch MP4 (92.4% Conf)](./outputs/demos/videos/l-spike_4_48960.mp4) |
| **Right Set (`r_set`)** | [View Storyboard](./outputs/demos/figures/r_set_4_94510_storyboard.png) | [View Attention](./outputs/demos/heatmaps/r_set_4_94510_attention.png) | [Watch MP4 (93.1% Conf)](./outputs/demos/videos/r_set_4_94510.mp4) |
| **Left Set (`l_set`)** | [View Storyboard](./outputs/demos/figures/l_set_4_49115_storyboard.png) | [View Attention](./outputs/demos/heatmaps/l_set_4_49115_attention.png) | [Watch MP4 (92.8% Conf)](./outputs/demos/videos/l_set_4_49115.mp4) |
| **Right Pass (`r-pass`)** | [View Storyboard](./outputs/demos/figures/r-pass_4_133475_storyboard.png) | [View Attention](./outputs/demos/heatmaps/r-pass_4_133475_attention.png) | [Watch MP4 (56.5% Conf)](./outputs/demos/videos/r-pass_4_133475.mp4) |
| **Left Pass (`l-pass`)** | [View Storyboard](./outputs/demos/figures/l-pass_4_133335_storyboard.png) | [View Attention](./outputs/demos/heatmaps/l-pass_4_133335_attention.png) | [Watch MP4 (87.1% Conf)](./outputs/demos/videos/l-pass_4_133335.mp4) |
| **Right Winpoint (`r_winpoint`)** | [View Storyboard](./outputs/demos/figures/r_winpoint_4_41445_storyboard.png) | [View Attention](./outputs/demos/heatmaps/r_winpoint_4_41445_attention.png) | [Watch MP4 (91.2% Conf)](./outputs/demos/videos/r_winpoint_4_41445.mp4) |
| **Left Winpoint (`l_winpoint`)** | [View Storyboard](./outputs/demos/figures/l_winpoint_4_37245_storyboard.png) | [View Attention](./outputs/demos/heatmaps/l_winpoint_4_37245_attention.png) | [Watch MP4 (Miss: pred `r_winpoint`, 68.3% Conf)](./outputs/demos/videos/l_winpoint_4_37245.mp4) |

*Demo footage comes from the public Volleyball dataset (Ibrahim et al., 2016). Media copyright belongs to the original broadcasters; shown for research demonstration only and not covered by the MIT license.*

---

## Benchmark Results

Evaluated on the official video-disjoint train/val/test split (Train: 2,152 clips / 24 videos, Val: 1,341 clips / 15 videos, Test: 1,337 clips / 16 videos, zero match leakage):

| Model | Project Baseline (Inspired by Ibrahim et al. 2016) | Scope & Modality | $T$ | Val Acc | Test Acc | Macro F1 | Weighted F1 | Absolute Gain vs B1 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **B1** | Baseline 1 | Static Full Scene (ResNet-50) | 1 | 76.70% | **79.81%** | — | — | — |
| **B3** | Baseline 3 | Person Crops + Court-Aware Pool | 1 | 80.69% | **83.47%** | — | — | +3.66% |
| **B4-Direct** | Baseline 4 (`train_b4_direct.py`, 26.35M params) | Direct ResNet-50 + Scene BiLSTM | 10 | 77.93% | **82.65%** | 0.8366 | 0.8265 | +2.84% |
| **B5** | Baseline 5 | Player Temporal BiLSTM + Court Pool | 9 | 82.10% | **84.82%** | 0.8559 | 0.8480 | +5.01% |
| **B7** | Baseline 7 | Hierarchical BiLSTM (Global Pool) | 16 | 87.70% | **89.45%** | 0.8951 | 0.8943 | +9.64% |
| **B8** | **Baseline 8 (Ours)** | **Team-Wise Hierarchical BiLSTM** | **16** | **88.89%** | **90.73%** | **0.9107** | **0.9073** | **+10.92%** |

*Note: Macro/Weighted F1 are omitted (`—`) for B1 and B3 because `b1_results.json` and `b3_results.json` do not include a `metrics` block. The offline-feature `B4` Scene BiLSTM (`scripts/train_b4.py`, 5.98M params, $T=10$) achieved **77.70%** Val / **82.27%** Test (`outputs/statistics/b4_results.json`), while `B4-Direct` (`scripts/train_b4_direct.py`, 26.35M total params, frozen backbone, `best_epoch=1`) achieved **82.65%** Test (`outputs/statistics/b4_direct_results.json`).*

### Multi-Seed Stability & Comparison Scope

<p align="center">
  <img src="./outputs/figures/audit_fig2_benchmark_ci.png" alt="Test accuracy with ~95% binomial intervals (n=1337, single seed; B7 vs B8 overlap, 17 clips apart)" width="80%">
</p>
<p align="center">
  <em>Single-seed (<code>seed=42</code>) test accuracies with ~95% binomial intervals (<code>n=1,337</code>); B7 and B8 intervals overlap (17 clips apart).</em>
</p>

On the 1,337 test samples (single `seed=42`), Baseline B8 achieves **90.73%** (`1,213 / 1,337` clips) compared to **89.45%** (`1,196 / 1,337` clips) for B7 — a margin of **$+1.28\%$** (**17 additional correctly classified clips**).

To assess stability across random initializations on the same official split (`seeds: 42, 123, 456`; `28 epochs` per run; `outputs/statistics/multi_seed_results.json`) — note that `seed=42` here (`91.47%` B8, `90.50%` B7) differs from the `seed=42` headline (`90.73%` B8, `89.45%` B7) because `train_b8.py`/`train_b7.py` use `30` epochs with `patience=10` early stopping whereas `run_multi_seed_experiments.py` runs a fixed `28`-epoch cosine schedule:

| Seed / Summary | B7 Test Acc | B7 Macro F1 | B8 Test Acc | B8 Macro F1 | Delta (B8 vs B7) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `seed=42` | 90.50% | 0.9087 | 91.47% | 0.9198 | +0.97% |
| `seed=123` | 88.71% | 0.8860 | 91.10% | 0.9153 | +2.39% |
| `seed=456` | 90.35% | 0.9050 | 90.58% | 0.9115 | +0.22% |
| **Mean ± Std** | **89.85% ± 0.81%** | **0.8999 ± 0.0099** | **91.05% ± 0.37%** | **0.9155 ± 0.0034** | **+1.20%** |

Test set was used descriptively; error analysis on test clips informed design decisions, so this shows stability across seeds, not independent confirmation. Formal paired statistical testing (McNemar / video-level bootstrap) was not run because per-clip test predictions were not saved; `scripts/compare_baselines.py` is ready in the repository if per-clip predictions are saved in future runs.

```mermaid
flowchart LR
    B1["B1: Static Frame\n(79.81%)"] --> B4["B4: Scene BiLSTM\n(82.27%)"]
    B3["B3: Person Crops\n(83.47%)"] --> B5["B5: Player BiLSTM\n(84.82%)"]
    B4 --> B7["B7: Global Hierarchical\n(89.45%)"]
    B5 --> B7
    B7 --> B8["★ B8: Team-Wise Hierarchical\n(90.73%)"]
    style B8 fill:#27ae60,stroke:#1e8449,stroke-width:3px,color:#fff
    style B7 fill:#2980b9,stroke:#1f618d,stroke-width:2px,color:#fff
```

### Architectural Evolution Cards (Baselines B1 through B8)

Detailed structural diagrams illustrating the mathematical and engineering progression from single-frame CNNs to hierarchical court-aware architectures:

| Baseline Model | Accuracy & F1 | Architectural Strategy & Key Bottleneck Addressed | Architecture Card |
| :--- | :---: | :--- | :---: |
| **B1: Static Full Scene** | 79.81% / — | Raw scene frame $\to$ ResNet-50 GAP $\to$ Linear Softmax | [View Diagram](./outputs/figures/arch_b1_static_scene.png) |
| **B3: Person Crops + Court Pool** | 83.47% / — | 12 Player Crops $\to$ 12x ResNet-50 $\to$ Net Boundary Max-Pool | [View Diagram](./outputs/figures/arch_b3_court_crops.png) |
| **B4: Scene Temporal BiLSTM** | 82.65% (`B4-Direct`) / 82.27% (`B4SceneLSTM`) | $T=10$ Full Scene Frames $\to$ Scene BiLSTM Temporal Modeling | [View Diagram](./outputs/figures/arch_b4_temporal_scene.png) |
| **B5: Player BiLSTM + Court Pool** | 84.82% / 0.8480 | $T=9$ Player Tracklets $\to$ 12x Person BiLSTMs $\to$ Team Pool | [View Diagram](./outputs/figures/arch_b5_player_bilstm.png) |
| **B7: Global Hierarchical BiLSTM** | 89.45% / 0.8943 | $T=16$ Player BiLSTMs $\to$ Global Max-Pool $\to$ Scene BiLSTM | [View Diagram](./outputs/figures/arch_b7_global_hierarchical.png) |
| **B8: Team-Wise Hierarchical (Ours)** | **90.73%** / **0.9107** | **Court-Aware Net Partitioning + Balanced Projection & Residual Skip Fusion** | [View Diagram](./outputs/figures/arch_b8_teamwise_hierarchical.png) |

### Detailed Per-Class Breakdown (Baseline B8 on 1,337 Test Clips):
```
========================================================================
Activity Class       Precision    Recall      F1-Score     Support
------------------------------------------------------------------------
r_set                 0.8846      0.8385       0.8610         192
r_spike               0.9341      0.9017       0.9176         173
r-pass                0.8546      0.9238       0.8879         210
r_winpoint            0.9130      0.9655       0.9385          87
l_set                 0.9152      0.8988       0.9069         168
l-spike               0.9647      0.9162       0.9398         179
l-pass                0.9009      0.9248       0.9127         226
l_winpoint            0.9216      0.9216       0.9216         102
------------------------------------------------------------------------
Macro Average         0.9111      0.9114       0.9107       1,337
Weighted Average      0.9084      0.9073       0.9073       1,337
========================================================================
```

### Visual Confusion Matrix & Baseline Generalization

<p align="center">
  <img src="./outputs/figures/b8_confusion_matrix.png" alt="Baseline B8 Final Confusion Matrix (90.73% Test Accuracy)" width="65%">
</p>

#### Multi-Baseline Confusion Matrix Evolution
Comparing the diagonal concentration of correct predictions across model generations:

| Baseline B1: Static Scene (79.81%) | Baseline B7: Global BiLSTM (89.45%) | Baseline B8: Team BiLSTM (90.73%) |
| :---: | :---: | :---: |
| <img src="./outputs/figures/b1_confusion_matrix.png" width="100%"> | <img src="./outputs/figures/b7_confusion_matrix.png" width="100%"> | <img src="./outputs/figures/b8_confusion_matrix.png" width="100%"> |

---

## Latency and Computational Profile

Benchmarked on **NVIDIA GeForce RTX 4050 Laptop GPU (6GB VRAM, TDP 75W)** using `torch.cuda.synchronize()` over 100 timed iterations (15 warm-up iterations excluded):

| Model | Scope | $T$ | Total Params | Checkpoint | Interactive Latency ($B=1$, $\text{p}50$) | Batched Latency ($B=32$, Mean) | Peak VRAM | Raw Throughput | Unified Clip Throughput |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B1** | Full-Frame CNN | 1 | 23.52M | 90.05 MB | **3.56 ms** | 36.72 ms ($B=16$) | 269.5 MB | 435.7 frames/s | **435.7 clips/s** |
| **B3** | Person-Crop CNN | 1 | 23.53M | 90.06 MB | **3.58 ms** | 78.93 ms ($B=32$) | 438.7 MB | 405.4 crops/s | **33.8 clips/s** |
| **B4** | Scene BiLSTM | 9* | 5.98M | 22.81 MB | **1.49 ms** | 1.18 ms ($B=32$) | 79.5 MB | 27,164.7 seq/s | **27,164.7 clips/s** |
| **B5** | Player BiLSTM | 9 | 3.32M | 12.69 MB | **1.52 ms** | 27.12 ms ($B=32$) | 77.2 MB | 1,179.8 clips/s | **1,179.8 clips/s** |
| **B7** | Global BiLSTM | 16 | 2.10M | 8.02 MB | **1.76 ms** | 36.77 ms ($B=32$) | 115.4 MB | 870.2 clips/s | **870.2 clips/s** |
| **B8** | **Team BiLSTM (Ours)** | **16** | **2.89M** | **11.03 MB** | **2.21 ms** | **60.75 ms ($B=32$)** | **121.0 MB** | **526.7 clips/s** | **526.7 clips/s** |

> **Throughput Normalization Notice:** 1 volleyball clip consists of 12 players over 16 frames. While B3 achieves $405.4\text{ crops/s}$, classifying a single clip requires 12 crop inferences ($12 \times 2.47\text{ ms} = 29.6\text{ ms}$), yielding $33.8\text{ clips/s}$. B8 processes pre-extracted clip representations at **$526.7\text{ clips/s}$** ($15.6\times$ faster). \*Note: `B4` latency in `outputs/statistics/senior_latency_benchmarks.json` was profiled at `T=9` (while `train_b4.py` / `train_b4_direct.py` train with `T=10`).

### Model-Only Latency vs. End-to-End Streaming Reality
- **Model Inference (Feature-Ready):** Baseline B8 executes in **2.21 ms** ($\text{p}50$ at $B=1$) on pre-extracted feature tensors, scaling to **526.7 clips/s** offline throughput (measured on NVIDIA GeForce RTX 4050 Laptop GPU via `scripts/senior_latency_benchmarks.py` with `torch.cuda.synchronize()`).
- **Full End-to-End Streaming Consideration:** End-to-end live video inference (decoding 16 frames, detecting 12 players, and extracting ResNet-50 features across 192 crops) was **not** benchmarked in this repository. Only the model-only forward pass on pre-extracted features was timed.

---

## Assumptions, Limitations & Honest Review

To maintain rigorous scientific standards and honest peer-review integrity:
1. **Ground-Truth Bounding Box Tracking:** All benchmark accuracies (B1–B8) rely on ground-truth player tracklets from the Volleyball benchmark annotations. In a completely unconstrained raw video feed, detector errors (e.g. YOLO false negatives under player-on-player occlusion at the net) would introduce noise into upstream player features.
2. **Absence of Sub-Pixel Ball Tracking:** The model infers team dynamics exclusively from 12-player visual appearances and court geometry. Fast, visually subtle interactions like `r_set` vs `r-pass` share similar crouching postures, leading to the remaining error rate (~34% of residual errors are set/pass confusion). Deterministic separation requires dedicated micro-ball tracking (detailed in [docs/FUTURE_VISION.md](./docs/FUTURE_VISION.md)).
3. **Generalization Gap & Single Seed:** Baseline B8 achieves 88.89% validation accuracy and 90.73% test accuracy on the official split under a single fixed seed (`seed=42`); per-epoch training history is not saved in `outputs/statistics/b8_results.json` (`history: []`).
4. **Test-Set Error Analysis:** Error analysis on test clips (e.g., 1080p videos 44 & 45) informed design decisions; validation accuracy was used for model selection.

---

## Architecture of Baseline B8

```mermaid
flowchart TD
    subgraph Inputs ["Input Tracklets (K=12 Players, T=16 Frames)"]
        F1["Visual Features\n(2048-d ResNet GAP)"]
        F2["Atomic Actions\n(9-d Upstream Probs)"]
        F3["Spatial BBox\n(4-d Normalized cx,cy,w,h)"]
    end

    subgraph Level0 ["Balanced Feature Projection Module"]
        P1["vis_proj: Linear(2048->256) + LN + ReLU"]
        P2["act_proj: Linear(9->32) + LN + ReLU"]
        P3["pos_proj: Linear(4->32) + LN + ReLU"]
        F1 --> P1
        F2 --> P2
        F3 --> P3
        P1 & P2 & P3 --> Z["Balanced Vector: 320-d"]
    end

    subgraph Level1 ["Level 1: Person Temporal BiLSTM"]
        Z --> PLSTM["Bidirectional LSTM\n(hidden=128 -> 256-d)"]
        PLSTM --> PAttn["Temporal Attention (Salient Frame)"]
        Z --> KeyRes["Keyframe Projection Residual (256-d)"]
        PAttn & KeyRes --> PRep["Player Descriptor: 512-d"]
    end

    subgraph Court ["Adaptive Court Partitioning"]
        PRep --> NetEst["Adaptive Net Boundary Estimator\nx_net = argmax gap(cx)"]
        NetEst --> LeftTeam["Left Court Pool (Max + Mean = 1024-d)"]
        NetEst --> RightTeam["Right Court Pool (Max + Mean = 1024-d)"]
        LeftTeam & RightTeam --> PTeam["Player-Level Team Rep: 2048-d"]
    end

    subgraph Level2 ["Level 2: Scene Temporal BiLSTM"]
        PLSTM --> FramePool["Vectorized Frame-by-Frame Team Pool (T, 1024-d)"]
        FramePool --> SLSTM["Scene Bidirectional LSTM\n(hidden=128 -> 256-d)"]
        SLSTM --> SAttn["Scene Temporal Attention: 256-d"]
    end

    subgraph Head ["Hierarchical Fusion & Classifier"]
        PTeam & SAttn --> Fused["Multi-Scale Skip Fusion: 2304-d"]
        Fused --> Norm["LayerNorm + Dropout(0.5)"]
        Norm --> Dense["Linear(2304 -> 256) + ReLU + Dropout(0.5)"]
        Dense --> Logits["Linear(256 -> 8) -> Group Activity Logits"]
    end
    style Fused fill:#f39c12,stroke:#d68910,stroke-width:2px,color:#fff
    style Logits fill:#27ae60,stroke:#1e8449,stroke-width:2px,color:#fff
```

---

## Deep Error Analysis: The 5 Breakthrough Fixes

1. **The 1080p Aspect Scaling Bug:** 8 videos in the dataset were recorded at $1920 \times 1080$, while 47 were $1280 \times 720$. Standard $x/1280.0$ normalization mapped net center $x=960$ to $0.75$, misplacing left-court players into the right team pool. Rescaling by $2/3$ and adding an **Adaptive Net Boundary Estimator** resolved 49 test errors.
2. **Upstream Classifier Bias & Balanced Feature Projection:** 68.68% of all player action crops (`38,686 / 56,327`; `68.70%` / `17,312` in train) are `standing`. Upstream ResNet-50 falsely predicted `falling` or `digging` for setters crouching to deliver the ball. Projecting action probabilities into a regulated 32-d subspace via Linear + LayerNorm + ReLU prevents false action labels from corrupting visual features.
3. **Feature Bottleneck & Multi-Scale Residual Skip Fusion:** Squeezing representations through two sequential LSTMs down to a single 256-d state discarded player-specific descriptors. Introducing hierarchical multi-scale residual skip connections ($R_{\text{total}} = [R_{\text{player\_team}}, R_{\text{scene\_temporal}}] \in \mathbb{R}^{2304}$) feeds player descriptors directly to the classification head; B8 reaches **90.73%** vs B5 (**84.82%**, `+5.91%` — note that B5 uses $T=9$ without a scene-level hierarchy, so this difference is not attributable to a single component) and vs B7 (**89.45%**, `+1.28%` — B8 has **2.89M** parameters vs **2.10M** in B7, creating a capacity confound with un-isolated component contributions).
4. **Temporal Truncation ($T=9 \to T=16$):** Expanding tracklets from 9 frames (0.3s) to 16 frames (0.53s) spans the complete attack cycle (approach, takeoff, strike, recovery), eliminating spike/pass ambiguity.
5. **Tensor Vectorization Speedup:** Replacing a sequential Python pooling loop over $T=16$ slices with vectorized tensor operations reduced $B=32$ batch latency from $151.39\text{ ms}$ (`outputs/statistics/latency_benchmarks.json`) to $60.75\text{ ms}$ (`outputs/statistics/senior_latency_benchmarks.json`).

---

## Future Research Vision

For details on the next research horizon, see [docs/FUTURE_VISION.md](./docs/FUTURE_VISION.md):
- **End-to-End Joint Deep Training:** Unfreezing ConvNeXt / Swin-T backbone layers to specialize visual filters for group dynamics (+2.0% projected).
- **Actor-Relation Graphs (ARG) & Transformers:** Replacing heuristic court splitting with multi-head spatial self-attention (GAT / TimeSformer).
- **Multi-Task Joint Loss:** Jointly optimizing group activity and individual actions: $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{group}} + \lambda \mathcal{L}_{\text{action}}$.
- **Ball Trajectory Tracking:** Fusing micro-ball coordinates from TrackNetV2 for deterministic `winpoint` and `spike` recognition.

---

## Repository Structure & Documentation Index

```
volleyball-gar/
├── .gitignore                        # Excludes data/, checkpoints/*.pth, and local artifacts
├── LICENSE                           # MIT License (code only)
├── pyproject.toml                    # Package configuration and pytest settings
├── requirements.txt                  # Pinned Python dependencies
├── docs/                             # Comprehensive Technical Dossiers
│   ├── PROJECT_FACTS.md              # Technical single source of truth
│   ├── BENCHMARKS.md                 # Detailed latency, VRAM, and E2E profiling
│   ├── DATASET.md                    # Dataset EDA, 1080p correction, split distribution
│   ├── EXPERIMENTS.md                # Experimental progression and hyperparameters
│   ├── ERROR_ANALYSIS.md             # The 5 root causes and mathematical remedies
│   └── FUTURE_VISION.md              # Future roadmap (Transformers, ARG, Multi-Task)
├── outputs/
│   ├── figures/                      # Confusion matrices, distribution plots & pipeline_parts/
│   │   └── pipeline_parts/           # Intermediate court crops for architecture diagrams
│   ├── statistics/                   # JSON benchmark files & CSV stats
│   └── demos/                        # Qualitative MP4 inference videos & storyboards
│       ├── videos/                   # 8 per-activity match clips + 1 stitched 6.0s hero rally clip (9 MP4s total)
│       ├── figures/                  # 16-frame temporal storyboards
│       └── heatmaps/                 # Spatio-temporal player attention maps
├── scripts/                          # 22 training, preparation, extraction, benchmark & figure scripts
│   ├── prepare_b1_annotations.py     # Parse raw annotations into B1 train/val/test JSONs
│   ├── prepare_b3_annotations.py     # Build B3 crop & clip annotations
│   ├── prepare_b5_tracklets.py       # Build T=16 player tracklets with 1080p scaling
│   ├── extract_player_crops.py       # Extract player bounding-box crops for B3
│   ├── extract_b4_features.py        # Extract ResNet-50 scene features for B4
│   ├── extract_b5_features.py        # Extract 2061-d player tracklet features for B5/B7/B8
│   ├── train_b1.py                   # Train Baseline 1 (Static Scene)
│   ├── train_b3_part_a.py            # Train Baseline 3 Part A (Person Action Classifier)
│   ├── run_b3_part_b_and_c.py        # Evaluate Baseline 3 (Court-Aware Pooling)
│   ├── train_b4.py                   # Train Baseline 4 (Scene BiLSTM on offline features)
│   ├── train_b4_direct.py            # Train Baseline 4 (Direct Unified Scene BiLSTM)
│   ├── train_b5.py                   # Train Baseline 5 (Player BiLSTM)
│   ├── train_b7.py                   # Train Baseline 7 (Global Hierarchical BiLSTM)
│   ├── train_b8.py                   # Train Baseline 8 (Team-Wise Hierarchical BiLSTM)
│   ├── run_multi_seed_experiments.py # Multi-seed evaluation (seeds 42, 123, 456)
│   ├── compare_baselines.py          # McNemar & video-level bootstrap comparison script
│   ├── senior_latency_benchmarks.py  # Standardized CUDA benchmark suite
│   ├── inspect_dataset.py            # Dataset EDA and distribution statistics
│   ├── generate_all_baseline_architectures.py # Render B1-B8 architecture cards
│   ├── generate_hero_infographic.py  # Render hero pipeline infographic
│   ├── generate_paper_style_architecture.py   # Render paper-style B8 pipeline figure
│   └── generate_readme_spike_demo.py # Render full-rally spike demo video & GIF
├── src/
│   ├── __init__.py                   # Package marker
│   ├── data/                         # PyTorch Dataset classes (B1, B3, B4-Direct)
│   └── models/                       # PyTorch model definitions
│       ├── b1_classifier.py          # Baseline 1 ResNet-50 classifier
│       ├── b3_person_classifier.py   # Baseline 3 person action classifier
│       ├── b4_scene_lstm.py          # Baseline 4 scene BiLSTM
│       ├── b4_direct_lstm.py         # Baseline 4 direct unified LSTM
│       ├── b5_player_lstm.py         # Baseline 5 player BiLSTM
│       ├── b7_hierarchical_lstm.py   # Baseline 7 global hierarchical BiLSTM
│       └── b8_team_hierarchical_lstm.py # Baseline 8 team-wise hierarchical BiLSTM
└── tests/
    └── test_smoke.py                 # Pytest smoke tests for models and imports
```

### Complete Scripts Reference (22 Scripts)

| Script | Purpose |
| :--- | :--- |
| `scripts/inspect_dataset.py` | Compute dataset split, activity, and action distribution statistics |
| `scripts/prepare_b1_annotations.py` | Parse raw Volleyball annotations into `b1_{train,val,test}.json` |
| `scripts/prepare_b3_annotations.py` | Generate B3 player-crop and clip-level annotation JSONs |
| `scripts/extract_player_crops.py` | Save cropped player bounding-box images for B3 training |
| `scripts/train_b3_part_a.py` | Train ResNet-50 9-class person action classifier (`b3_person_action_best.pth`) |
| `scripts/run_b3_part_b_and_c.py` | Evaluate B3 court-aware spatial pooling for group activity recognition |
| `scripts/train_b1.py` | Train & evaluate Baseline 1 (static full-frame ResNet-50) |
| `scripts/extract_b4_features.py` | Extract 10-frame ResNet-50 scene features for offline B4 |
| `scripts/train_b4.py` | Train & evaluate Baseline 4 (offline-feature Scene BiLSTM, $T=10$) |
| `scripts/train_b4_direct.py` | Train & evaluate Baseline 4 Direct (unified ResNet-50 + Scene BiLSTM, $T=10$) |
| `scripts/prepare_b5_tracklets.py` | Build $T=16$ player tracklets with 1080p coordinate correction |
| `scripts/extract_b5_features.py` | Extract 2,061-d player tracklet features using `b3_person_action_best.pth` |
| `scripts/train_b5.py` | Train & evaluate Baseline 5 (Person BiLSTM + Court-Aware Pooling) |
| `scripts/train_b7.py` | Train & evaluate Baseline 7 (Global Hierarchical BiLSTM, $T=16$) |
| `scripts/train_b8.py` | Train & evaluate Baseline 8 (Team-Wise Hierarchical BiLSTM, $T=16$) |
| `scripts/run_multi_seed_experiments.py` | Run B7 and B8 across seeds `42, 123, 456` for stability stats |
| `scripts/compare_baselines.py` | Run McNemar & video-level bootstrap on saved per-clip predictions |
| `scripts/senior_latency_benchmarks.py` | Profile model-only latency, VRAM, and throughput on CUDA/CPU |
| `scripts/generate_all_baseline_architectures.py` | Generate architecture diagram cards for B1–B8 |
| `scripts/generate_hero_infographic.py` | Generate hero pipeline infographic figure |
| `scripts/generate_paper_style_architecture.py` | Generate paper-style B8 architecture pipeline figure |
| `scripts/generate_readme_spike_demo.py` | Generate annotated full-rally spike MP4 & GIF demo |

---

## Quickstart & Reproducibility

### 1. Environment Setup
```bash
git clone https://github.com/tarekdorgam127-gif/volleyball-gar.git
cd volleyball-gar
python -m venv ml-env
source ml-env/bin/activate
pip install -r requirements.txt
```

### 2. Local Evaluation Verification (Requires Local Checkpoints & Features)
> [!NOTE]
> **Reproducibility Scope:** Model checkpoints (`checkpoints/*.pth`) and extracted datasets/features (`data/`) are excluded from Git via `.gitignore` due to size. Therefore, the **90.73%** test accuracy cannot be reproduced from a fresh `git clone` alone without first obtaining or generating the required local files:
> - `checkpoints/b3_person_action_best.pth` *(required if re-extracting B5/B8 features)*
> - `checkpoints/b8_team_hierarchical_lstm_best.pth`
> - `data/features/b5/b5_test.pt`

Once `checkpoints/b8_team_hierarchical_lstm_best.pth` and `data/features/b5/b5_test.pt` are in place, evaluate Baseline B8 on all 1,337 test clips:
```bash
python scripts/train_b8.py --eval_only
```
*Outputs **90.73% Test Accuracy** and **0.9107 Macro F1** from the saved `seed=42` checkpoint (`outputs/statistics/b8_results.json`).*

### 3. Reproduce from scratch
The repository at [github.com/mostafa-saad/deep-activity-rec](https://github.com/mostafa-saad/deep-activity-rec) hosts the benchmark code and annotation links; obtaining the official Volleyball video frames requires following the dataset's own request/download process. Place the extracted dataset in `data/raw/volleyball/` with the exact directory layout:
- Frames: `data/raw/volleyball/videos/{vid}/{clip}/{frame}.jpg`
- Tracking annotations: `data/raw/volleyball/tracking/{vid}/{clip}/{clip}.txt`

Then run the pipeline in order:
```bash
# 1. Prepare B1 split annotations -> data/annotations/b1_{train,val,test}.json, b1_stats.json
python scripts/prepare_b1_annotations.py

# 2. Prepare B3 crop & clip annotations -> data/annotations/b3_crops_{train,val,test}.json, b3_clips_{train,val,test}.json
python scripts/prepare_b3_annotations.py

# 3. Extract player crops & cached crop JSONs -> data/processed/player_crops/{train,val,test}/, b3_crops_cached_{train,val,test}.json
python scripts/extract_player_crops.py

# 4. Train B3 Part A (Person Action Classifier) -> checkpoints/b3_person_action_best.pth
python scripts/train_b3_part_a.py

# 5. Build T=16 player tracklets -> data/annotations/b5_tracklets_{train,val,test}.json
python scripts/prepare_b5_tracklets.py

# 6. Extract 2061-d features (requires checkpoints/b3_person_action_best.pth) -> data/features/b5/b5_{train,val,test}.pt
python scripts/extract_b5_features.py

# 7. Train & evaluate Baseline B8 -> checkpoints/b8_team_hierarchical_lstm_best.pth
python scripts/train_b8.py
```

Expected directory tree after running steps 1–7:
```text
data/
├── raw/volleyball/{videos,tracking}/
├── annotations/{b1_*,b3_*,b5_tracklets_*}.json
├── processed/player_crops/{train,val,test}/
└── features/b5/b5_{train,val,test}.pt
checkpoints/
├── b3_person_action_best.pth
└── b8_team_hierarchical_lstm_best.pth
```

### 4. Run Latency Benchmark Suite
```bash
python scripts/senior_latency_benchmarks.py
```
*Writes to `outputs/statistics/senior_latency_benchmarks_local.json` by default (use `--out` to customize) so the recorded RTX 4050 results in `outputs/statistics/senior_latency_benchmarks.json` are not overwritten when running on CPU or another GPU.*

---

## Citation
```bibtex
@inproceedings{ibrahim2016hierarchical,
  title={A hierarchical deep temporal model for group activity recognition},
  author={Ibrahim, Mostafa S and Muralidharan, Srikanth and Deng, Zhiwei and Vahdat, Arash and Mori, Greg},
  booktitle={Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={1971--1980},
  year={2016}
}

@article{ibrahim2016hierarchical_pami,
  title={Hierarchical deep temporal models for group activity recognition},
  author={Ibrahim, Mostafa S and Muralidharan, Srikanth and Deng, Zhiwei and Vahdat, Arash and Mori, Greg},
  journal={arXiv preprint arXiv:1607.02643 (extended PAMI version)},
  year={2016}
}
```
