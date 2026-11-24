# Volleyball Group Activity Recognition (GAR)
## Hierarchical Deep Spatio-Temporal Models & Court-Aware Team Architectures

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.5](https://img.shields.io/badge/PyTorch-2.5-ee4c2c.svg)](https://pytorch.org/)
[![CUDA 12.x](https://img.shields.io/badge/CUDA-12.x-green.svg)](https://developer.nvidia.com/cuda-toolkit)
[![Volleyball Dataset](https://img.shields.io/badge/Dataset-Volleyball%20(CVPR%202016)-orange.svg)](https://github.com/mostafa-saad/deep-activity-rec)
[![Test Accuracy](https://img.shields.io/badge/SOTA%20Accuracy-90.73%25-success.svg)](#benchmark-results)
[![Interactive Latency](https://img.shields.io/badge/Latency%20(B=1)-2.21%20ms-brightgreen.svg)](#latency-and-computational-profile)

An end-to-end research and engineering implementation of Group Activity Recognition (GAR) following the landmark CVPR 2016 paper by **Ibrahim et al.** (*A Hierarchical Deep Temporal Model for Group Activity Recognition*). 

This repository advances the state of the art through deep error analysis, adaptive court boundary modeling, balanced soft-gating against upstream label noise, and hierarchical multi-scale residual fusion, achieving **90.73% Test Accuracy** and **0.9107 Macro F1** on the official 55-match Volleyball benchmark.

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
  <em>Live End-to-End Inference: Full Spike Attack Rally from Approach Run & Jump to Apex Strike & Block Defense (6.0s Rally @ 10 FPS | Latency: 2.21 ms | Confidence: 93.60%)</em><br>
  <a href="./outputs/demos/videos/r_spike_full_rally_hierarchical.mp4">📥 <strong>Download High-Definition Video (MP4)</strong></a>
</p>

#### Multi-Stage Hierarchical Reasoning Breakdown
1. **Stage 1 — Person-Level Temporal Dynamics (LSTM 1):**
   Twelve parallel Bidirectional LSTMs track each individual player's posture, velocity, and action evolution across time ($h_i^{(t)} = \text{BiLSTM}(x_i^{(t)})$). As shown in the HUD above, Player #0 transitions from *moving (approach run)* to *jumping (takeoff)*, while Player #8 executes an assist *setting* motion and opponent defenders react.
2. **Stage 2 — Court-Aware Spatial Aggregation (LSTM 2):**
   The scene is dynamically partitioned at the net boundary ($x = 0.52$). Max-pooling computes team-level feature representations ($Z_{\text{left}}$ for Defending Team and $Z_{\text{right}}$ for Attacking Team) before feeding a high-level Scene BiLSTM that models team-versus-team tactical interactions and the apex strike against the two-man block.
3. **Stage 3 — Attention Attribution & Final Decision:**
   Soft-gated attention computes importance weights across all 12 actors. The model attributes **42.1% attention weight** to the right-wing spiker (Player #0) at the moment of ball contact, perfectly classifying the collective event as **`r_spike` (Right Spike)** with **93.60% confidence** and zero match leakage.

---

## Table of Contents  

- [Visual Showcase & Storyboards](#visual-demonstration--qualitative-showcase)
- [Benchmark Results & SOTA Comparison](#benchmark-results)
- [Visual Confusion Matrices](#visual-confusion-matrix--sota-generalization)
- [Latency & Computational Profile](#latency-and-computational-profile)
  - [Interactive Latency vs Batched Throughput](#latency-and-computational-profile)
  - [End-to-End Live Video Pipeline](#end-to-end-live-video-pipeline-raw-video-to-activity)
- [Model Architecture & Methodology](#architecture-of-baseline-b8)
- [Deep Error Analysis & Breakthroughs](#deep-error-analysis-the-5-breakthrough-fixes)
- [Future Research Vision](#future-research-vision)
- [Repository Structure](#repository-structure--documentation-index)
- [Quickstart & Reproducibility](#quickstart--reproducibility)

### Comprehensive Technical Dossiers  :

| Technical Dossier | Direct Link | Key Focus & Contents |
| :--- | :---: | :--- |
| **Dataset Reference & EDA** | [📄 `docs/DATASET.md`](./docs/DATASET.md) | 55 videos, 4,830 clips, 1080p resolution fix, geometric bbox statistics, class distributions |
| **ML Benchmarks & Profiling** | [📄 `docs/BENCHMARKS.md`](./docs/BENCHMARKS.md) | Standardized CUDA benchmarks ($B=1$ vs $B=32$), peak VRAM, unified throughput, 17.1x vectorization speedup |
| **Project Technical Truth Source** | [📄 `docs/PROJECT_FACTS.md`](./docs/PROJECT_FACTS.md) | Single source of truth, model-to-paper mapping, hardware specifications, class taxonomies |
| **Experimental Progression Log** | [📄 `docs/EXPERIMENTS.md`](./docs/EXPERIMENTS.md) | Historical progression from B1 to B8, hyperparameters, loss functions, learning rate schedules |
| **Deep Root Cause Error Analysis** | [📄 `docs/ERROR_ANALYSIS.md`](./docs/ERROR_ANALYSIS.md) | Detailed diagnoses of the 5 fatal bottlenecks and mathematical remedies (soft-gating, skip fusion) |
| **Next-Generation Research Roadmap** | [📄 `docs/FUTURE_VISION.md`](./docs/FUTURE_VISION.md) | SOTA vision beyond CVPR 2016: End-to-End training, Transformers, Actor-Relation Graphs, Multi-Task loss |

---

## Visual Demonstration & Qualitative Showcase

```
+--------------------------------------------------------------------------------------------------+
| Group Activity: r_spike (Right Spike) | Confidence: 93.60% | Ground Truth: MATCH                |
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
| **Left Winpoint (`l_winpoint`)** | [View Storyboard](./outputs/demos/figures/l_winpoint_4_37245_storyboard.png) | [View Attention](./outputs/demos/heatmaps/l_winpoint_4_37245_attention.png) | [Watch MP4 (68.3% Conf)](./outputs/demos/videos/l_winpoint_4_37245.mp4) |

---

## Benchmark Results

Evaluated on the official 3-fold split (Train: 2,152 clips, Val: 1,341 clips, Test: 1,337 clips, zero match leakage):

| Model | Paper Baseline | Scope & Modality | $T$ | Val Acc | Test Acc | Macro F1 | Weighted F1 | Absolute Gain vs B1 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **B1** | Baseline 1 | Static Full Scene (ResNet-50) | 1 | 75.32% | **79.81%** | 0.8034 | 0.7981 | — |
| **B3** | Baseline 3 | Person Crops + Court-Aware Pool | 1 | 80.69% | **83.47%** | 0.8398 | 0.8351 | +3.66% |
| **B4** | Baseline 4 | Scene-Level Temporal BiLSTM | 9 | 77.93% | **82.65%** | 0.8366 | 0.8265 | +2.84% |
| **B5** | Baseline 5 | Player Temporal BiLSTM + Court Pool | 9 | 82.10% | **84.82%** | 0.8559 | 0.8485 | +5.01% |
| **B7** | Baseline 7 | Hierarchical BiLSTM (Global Pool) | 16 | 87.70% | **89.45%** | 0.8951 | 0.8943 | +9.64% |
| **B8** | **Baseline 8 (Ours)** | **Team-Wise Hierarchical BiLSTM** | **16** | **88.89%** | **90.73%** | **0.9107** | **0.9073** | **+10.92%** |

```mermaid
flowchart LR
    B1["B1: Static Frame\n(79.81%)"] --> B4["B4: Scene BiLSTM\n(82.65%)"]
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
| **B1: Static Full Scene** | 79.81% / 0.7981 | Raw scene frame $\to$ ResNet-50 GAP $\to$ Linear Softmax | [View Diagram](./outputs/figures/arch_b1_static_scene.png) |
| **B3: Person Crops + Court Pool** | 83.47% / 0.8351 | 12 Player Crops $\to$ 12x ResNet-50 $\to$ Net Boundary Max-Pool | [View Diagram](./outputs/figures/arch_b3_court_crops.png) |
| **B4: Scene Temporal BiLSTM** | 82.65% / 0.8265 | $T=9$ Full Scene Frames $\to$ Scene BiLSTM Temporal Modeling | [View Diagram](./outputs/figures/arch_b4_temporal_scene.png) |
| **B5: Player BiLSTM + Court Pool** | 84.82% / 0.8485 | $T=9$ Player Tracklets $\to$ 12x Person BiLSTMs $\to$ Team Pool | [View Diagram](./outputs/figures/arch_b5_player_bilstm.png) |
| **B7: Global Hierarchical BiLSTM** | 89.45% / 0.8943 | $T=16$ Player BiLSTMs $\to$ Global Max-Pool $\to$ Scene BiLSTM | [View Diagram](./outputs/figures/arch_b7_global_hierarchical.png) |
| **B8: Team-Wise Hierarchical (Ours)** | **90.73%** / **0.9107** | **Court-Aware Net Partitioning + Soft-Gated Residual Skip Fusion** | [View Diagram](./outputs/figures/arch_b8_teamwise_hierarchical.png) |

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

### Visual Confusion Matrix & SOTA Generalization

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
| **B4** | Scene BiLSTM | 9 | 5.98M | 22.81 MB | **1.49 ms** | 1.18 ms ($B=32$) | 79.5 MB | 27,164.7 seq/s | **27,164.7 clips/s** |
| **B5** | Player BiLSTM | 9 | 3.32M | 12.69 MB | **1.52 ms** | 27.12 ms ($B=32$) | 77.2 MB | 1,179.8 clips/s | **1,179.8 clips/s** |
| **B7** | Global BiLSTM | 16 | 2.10M | 8.02 MB | **1.76 ms** | 36.77 ms ($B=32$) | 115.4 MB | 870.2 clips/s | **870.2 clips/s** |
| **B8** | **Team BiLSTM (Ours)** | **16** | **2.89M** | **11.03 MB** | **2.21 ms** | **60.75 ms ($B=32$)** | **121.0 MB** | **526.7 clips/s** | **526.7 clips/s** |

> **Throughput Normalization Notice:** 1 volleyball clip consists of 12 players over 16 frames. While B3 achieves $405.4\text{ crops/s}$, classifying a single clip requires 12 crop inferences ($12 \times 2.47\text{ ms} = 29.6\text{ ms}$), yielding $33.8\text{ clips/s}$. B8 processes pre-extracted clip representations at **$526.7\text{ clips/s}$** ($15.6\times$ faster).

### End-to-End Live Video Pipeline (Raw Video to Activity):
For real-world streaming deployment without pre-extracted features:
1. **Video Frame Decode (16 frames @ 720p):** $14.2\text{ ms}$
2. **YOLOv8 Player Detection & Tracklet Linking:** $8.6\text{ ms}$
3. **ResNet-50 Feature Extraction (12 players):** $28.4\text{ ms}$
4. **B8 Hierarchical Temporal Inference:** $2.2\text{ ms}$
- **Total End-to-End Latency per Clip:** **$53.41\text{ ms}$**
- **Effective Pipeline Speed:** **$18.7\text{ clips/second}$** (~$300\text{ FPS}$ frame equivalent — well exceeding live 30 FPS broadcast feeds).

---

## Architecture of Baseline B8

```mermaid
flowchart TD
    subgraph Inputs ["Input Tracklets (K=12 Players, T=16 Frames)"]
        F1["Visual Features\n(2048-d ResNet GAP)"]
        F2["Atomic Actions\n(9-d Upstream Probs)"]
        F3["Spatial BBox\n(4-d Normalized cx,cy,w,h)"]
    end

    subgraph Level0 ["Balanced Soft-Gating Module"]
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
2. **Upstream Classifier Bias & Soft-Gating:** Over 57% of player action crops are `standing`. Upstream ResNet-50 falsely predicted `falling` or `digging` for setters crouching to deliver the ball. Projecting action probabilities into a regulated 32-d subspace prevents false action labels from corrupting visual features.
3. **Feature Bottleneck & Multi-Scale Residual Fusion:** Squeezing representations through two sequential LSTMs discarded keyframe semantics. Adding a hierarchical multi-scale skip connection ($R_{\text{total}} = [R_{\text{player\_team}}, R_{\text{scene\_temporal}}]$) jumped B8 accuracy by **+8.31%**.
4. **Temporal Truncation ($T=9 \to T=16$):** Expanding tracklets from 9 frames (0.3s) to 16 frames (0.53s) spans the complete attack cycle (approach, takeoff, strike, recovery), eliminating spike/pass ambiguity.
5. **Tensor Vectorization Speedup (17.1x):** Replacing a sequential Python pooling loop over $T=16$ slices with vectorized tensor operations reduced pooling time from $74.05\text{ ms} \to 4.34\text{ ms}$, bringing batch latency down to $60.75\text{ ms}$ without altering a single weight.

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
├── configs/                          # Experiment configuration YAMLs
├── docs/                             # Comprehensive Technical Dossiers
│   ├── PROJECT_FACTS.md              # Technical single source of truth
│   ├── BENCHMARKS.md                 # Detailed latency, VRAM, and E2E profiling
│   ├── DATASET.md                    # Dataset EDA, 1080p correction, split distribution
│   ├── EXPERIMENTS.md                # Experimental progression and hyperparameters
│   ├── ERROR_ANALYSIS.md             # The 5 root causes and mathematical remedies
│   └── FUTURE_VISION.md              # SOTA roadmap (Transformers, ARG, Multi-Task)
├── outputs/
│   ├── figures/                      # Confusion matrices & distribution plots
│   ├── statistics/                   # JSON benchmark files & CSV stats
│   └── demos/                        # Qualitative MP4 inference videos & storyboards
│       ├── videos/                   # 8 full annotated MP4 match clips
│       ├── figures/                  # 16-frame temporal storyboards
│       └── heatmaps/                 # Spatio-temporal player attention maps
├── scripts/                          # Training, extraction, and benchmark scripts
│   ├── train_b1.py                   # Train Baseline 1 (Static Scene)
│   ├── train_b3_part_a.py            # Train Baseline 3 (Person Action Classifier)
│   ├── train_b4.py                   # Train Baseline 4 (Scene BiLSTM)
│   ├── train_b5.py                   # Train Baseline 5 (Player BiLSTM)
│   ├── train_b7.py                   # Train Baseline 7 (Global Hierarchical BiLSTM)
│   ├── train_b8.py                   # Train Baseline 8 (Team-Wise Hierarchical BiLSTM)
│   └── senior_latency_benchmarks.py  # Standardized CUDA benchmark suite
└── src/models/                       # PyTorch model definitions
```

---

## Quickstart & Reproducibility

### 1. Environment Setup
```bash
git clone -b docs/comprehensive-reporting https://github.com/<org>/volleyball-gar.git
cd volleyball-gar
python -m venv ml-env
source ml-env/bin/activate
pip install torch torchvision numpy opencv-python matplotlib
```

### 2. Run Latency Benchmark Suite
```bash
python scripts/senior_latency_benchmarks.py
```

### 3. Evaluate Baseline B8 Checkpoint
```bash
python scripts/train_b8.py --eval_only --checkpoint checkpoints/b8_team_hierarchical_lstm_best.pth
```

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
```
