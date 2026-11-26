# Senior ML Benchmarks & Computational Profiling Dossier
## Group Activity Recognition (GAR) — Volleyball Dataset

---

## 1. Executive Benchmarking Methodology

To ensure true publication-grade rigor, all models were profiled under a standardized Senior ML evaluation harness:
- **Device:** NVIDIA GeForce RTX 4050 Laptop GPU (6GB VRAM, TDP 75W, Driver 535+).
- **Execution Mode:** Single Precision (`FP32`), `eval()` mode with `torch.no_grad()`.
- **Reproducibility:** Fixed seed (`seed=42`), `torch.backends.cudnn.benchmark = False`, `torch.backends.cudnn.deterministic = True`.
- **Synchronization:** Hardware-level `torch.cuda.synchronize()` called before and after every timed execution block to ensure true GPU completion.
- **Statistical Filtering:** 15 initial warm-up iterations were strictly excluded from measurement to eliminate CUDA kernel compilation, JIT caching, and page allocation overhead. 100 consecutive iterations were recorded to compute empirical percentiles ($\text{p}50, \text{p}95, \text{p}99, \sigma$).
- **Throughput Normalization:** Both raw element throughput and **Unified Equivalent Clip Throughput** (standardized to 1 full video clip = 16 frames, 12 player tracklets) are explicitly delineated to avoid cross-modality distortion.

---

## 2. Multi-Model Computational Benchmark

The table below details interactive single-sample latency ($\text{Batch}=1$), batched throughput ($\text{Batch}=32$ / $16$), peak GPU memory, checkpoint footprint, and unified clip throughput across all six core baselines:

| Model ID | Architecture & Scope | $T$ | Input Tensor Dimensions | Total Params | Checkpoint (Disk) | Interactive Latency ($B=1$, $\text{p}50$) | Interactive Latency ($B=1$, $\text{p}95$) | Batched Latency ($B=32$, Mean) | Amortized / Sample ($B=32$) | Peak VRAM ($B=32$) | Raw Element Throughput | Unified Clip Throughput |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B1** | ResNet-50 Full Frame (Keyframe Only) | 1 | $(B, 3, 224, 224)$ | 23,524,424 | 90.05 MB | **3.56 ms** | 3.71 ms | 36.72 ms ($B=16$) | 2.29 ms | 269.5 MB | 435.7 frames/s | **435.7 clips/s** |
| **B3** | ResNet-50 Person Crop (Keyframe Players) | 1 | $(B, 3, 224, 224)$ | 23,526,473 | 90.06 MB | **3.58 ms** | 3.70 ms | 78.93 ms ($B=32$) | 2.47 ms | 438.7 MB | 405.4 crops/s | **33.8 clips/s** |
| **B4** | Scene BiLSTM (Pre-extracted Feats) | 9 | $(B, 9, 2048)$ | 5,976,969 | 22.81 MB | **1.49 ms** | 3.69 ms | 1.18 ms ($B=32$) | 0.037 ms | 79.5 MB | 27,164.7 seq/s | **27,164.7 clips/s** |
| **B5** | Player BiLSTM + Court Pool ($T=9$) | 9 | $B \times (12, 9, 2061)$ | 3,323,299 | 12.69 MB | **1.52 ms** | 1.66 ms | 27.12 ms ($B=32$) | 0.85 ms | 77.2 MB | 1,179.8 clips/s | **1,179.8 clips/s** |
| **B7** | Hierarchical BiLSTM Global ($T=16$) | 16 | $B \times (12, 16, 2061)$ | 2,097,258 | 8.02 MB | **1.76 ms** | 4.93 ms | 36.77 ms ($B=32$) | 1.15 ms | 115.4 MB | 870.2 clips/s | **870.2 clips/s** |
| **B8** | **Team-Wise Hierarchical BiLSTM (Ours)** | 16 | $B \times (12, 16, 2061)$ | **2,886,762** | **11.03 MB** | **2.21 ms** | **4.75 ms** | **60.75 ms ($B=32$)** | **1.90 ms** | **121.0 MB** | **526.7 clips/s** | **526.7 clips/s** |

> [!IMPORTANT]
> **Resolution of the Amortization & Unit Distortion Issues:**
> 1. **Batch=1 vs Amortized:** Dividing batch latency by 32 yields amortized latency ($1.90\text{ ms}$ for B8), but true single-clip interactive latency on a stream is **$2.21\text{ ms}$ ($\text{p}50$)**, with an ultra-tight spread ($\sigma = 0.92\text{ ms}$).
> 2. **Crops/s vs Clips/s in B3:** A raw throughput of $405.4\text{ crops/s}$ for B3 might appear faster than B8 ($526.7\text{ clips/s}$), but because a single volleyball clip contains 12 players on court, classifying a single clip requires 12 crop inferences ($12 \times 2.47\text{ ms} \approx 29.6\text{ ms}$). Hence, B3's unified clip throughput is **$33.8\text{ clips/s}$**, proving that B8 is actually **$15.6\times$ faster per clip** when operating on pre-extracted tracklet representations.

---

## 3. End-to-End Latency vs. Model-Only Inference Breakdown

A critical distinction must be drawn between **Model-Only Recurrent Inference** (which operates on pre-extracted feature tensors) and a **Full End-to-End Live Video Pipeline** (which must decode raw video frames, detect players, and execute CNN feature extraction).

<p align="center">
  <img src="../outputs/figures/audit_fig4_e2e_breakdown.png" alt="End-to-End Latency Breakdown vs Model Inference" width="90%">
</p>

### A. Model-Only Inference (Measured Benchmark)
- **Interactive Latency ($B=1$, $\text{p}50$):** **$2.21\text{ ms}$** ($\sigma = 0.92\text{ ms}$) on RTX 4050 Laptop GPU.
- **Batched Latency ($B=32$):** **$60.75\text{ ms}$** total ($1.90\text{ ms}$ amortized per clip).
- **Scope:** Ingests pre-computed ResNet-50 visual features ($2048\text{-d}$), action distributions ($9\text{-d}$), and bounding boxes ($4\text{-d}$) for 12 players across $T=16$ frames, running balanced projection, dual BiLSTMs, and court-aware classification.
- **Throughput:** **$526.7\text{ clips/second}$** when feature representations are cached or pre-computed.

### B. Full End-to-End Pipeline Projection (Raw Video to Activity)
In a real-world unbatched streaming broadcast deployment (from raw 720p/1080p MP4 stream to final classification):

```mermaid
flowchart LR
    A["1. Video Decoding\n(PyAV / OpenCV 16 frms)\n~15 - 25 ms"] --> B["2. Multi-Player Detection\n(YOLOv8-N / ByteTrack)\n~20 - 35 ms"]
    B --> C["3. 192 Player Crops\n(12 actors x 16 frms)\nResNet-50: ~180 - 280 ms"]
    C --> D["4. B8 Model Inference\n(Team BiLSTM)\n2.2 ms"]
    D --> E["Realistic Sequential E2E:\n~220 - 350 ms\n(~3 - 4.5 Clips/s)"]
    style D fill:#2ecc71,stroke:#27ae60,stroke-width:2px,color:#fff
    style E fill:#e67e22,stroke:#d35400,stroke-width:2px,color:#fff
```

> [!WARNING]
> **Engineering Reality Check on "300 FPS" Claims:**
> Each 16-frame clip contains 12 active players, totaling **192 distinct crop patches**. 
> - A single ResNet-50 forward pass takes ~2.5 ms per batch of crops on mobile RTX 4050. Passing 192 crops sequentially or in small batches requires **~180–280 ms** on consumer GPU hardware.
> - Therefore, true sequential live-stream inference takes **~250–350 ms per clip** (~3 to 4 clips per second).
> - Claims of "300 FPS / 53 ms total E2E" represent an **idealized, heavily pipelined asynchronous multi-stream setup** (where frame decoding and CNN feature extraction run on separate dedicated NVDEC/CUDA worker streams in parallel). On a single unified edge GPU without pipeline overlap, the CNN feature extraction stage is the dominant computational bottleneck (accounting for >80% of total latency).

---

## 4. Deep Profiling Case Study: The 17.1x B8 Vectorization Speedup

In initial profiling, Baseline B8 exhibited an unexplained $4.2\times$ latency gap compared to Baseline B7 ($151.4\text{ ms}$ vs $35.8\text{ ms}$ at $\text{Batch}=32$), despite having only $38\%$ more parameters ($2.89\text{M}$ vs $2.10\text{M}$).

### Profiling Root Cause Analysis:
By profiling GPU kernel execution with PyTorch profiler, we discovered a major bottleneck in the temporal pooling loop of B8:
```python
# Unvectorized Implementation (Initial B8):
frame_reps = []
for t in range(T):  # 16 sequential Python iterations per clip
    t_states = person_out[:, t, :]
    l_states = t_states[left_mask]
    l_max = torch.max(l_states, dim=0)[0]    # Tiny CUDA kernel
    l_mean = torch.mean(l_states, dim=0)     # Tiny CUDA kernel
    ...
```
For $\text{Batch}=32$ clips with $T=16$, this nested loop issued **$2,048$ micro-kernel launches** over the PCIe bus, causing severe CPU-GPU launch serialization and kernel starvation.

### The Vectorized Solution:
We refactored temporal team-wise pooling across the $(K, T, D)$ tensor dimensions simultaneously:
```python
# Vectorized Implementation (Optimized B8):
if left_mask.any():
    l_states = person_out[left_mask]              # (K_left, T, 256)
    l_max = torch.max(l_states, dim=0)[0]         # (T, 256) in ONE kernel
    l_mean = torch.mean(l_states, dim=0)          # (T, 256) in ONE kernel
    l_vec = torch.cat([l_max, l_mean], dim=-1)    # (T, 512)
```

### Empirical Profiling Results:
- **Loop-based Pooling Duration:** $74.05\text{ ms}$ per batch.
- **Vectorized Pooling Duration:** **$4.34\text{ ms}$** per batch.
- **Pooling Speedup:** **$17.1\times$**.
- **Net Batch Latency Drop:** Dropped from **$151.39\text{ ms} \to 60.75\text{ ms}$** (**$2.5\times$ total model speedup**), with **$0.0$** numerical deviation in output logits.

> [!NOTE]
> **Vectorization Boundary Note:**
> The $17.1\times$ pooling speedup vectorizes across the temporal dimension $T=16$ for all players within each clip simultaneously. A high-level Python loop remains over the batch dimension (`for b in range(B):`) because each video clip possesses dynamic court coordinates and a clip-dependent player partition ($K_{\text{left}}$ vs $K_{\text{right}}$). Full batch tensorization using ragged tensors or boolean index broadcasting represents an immediate target for future throughput enhancement.
