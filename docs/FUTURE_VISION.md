# Research Roadmap & Future Vision
## Beyond CVPR 2016: Next-Generation Group Activity Recognition (GAR)

---

## 1. Context & Architectural Interpretation

With **Baseline B8 reaching 90.73% Test Accuracy and 0.9107 Macro F1**, we have evaluated the hierarchical temporal framework of Ibrahim et al. (CVPR 2016) under offline feature extraction protocols.

However, remaining residual errors (~9.27% error rate) stem from three fundamental structural constraints:
1. **Decoupled Backbone Representation:** Offline ResNet-50 features are frozen; they were optimized for single-player action classification rather than global collective tactics.
2. **Hard Heuristic Court Splitting:** While our Adaptive Net Boundary effectively handles camera motion, it assumes volleyball dynamics strictly adhere to a binary spatial cut, which fails during complex net crossovers or out-of-system plays.
3. **Single-Task Optimization:** The temporal network receives no direct feedback on whether it correctly identified the key actor (e.g. the spiker or blocker) versus incidental background players.

Below is our strategic roadmap to surpass 93%+ accuracy and establish a modern, production-grade GAR system.

---

## 2. Vision Pillar 1: End-to-End Joint Deep Training (E2E-GAR) — *Speculative Target, Not Evaluated*

```mermaid
flowchart LR
    A["Raw Video Clips\n(16 Frames @ 720p)"] --> B["Player BBoxes\n(YOLOv8 Tracker)"]
    B --> C["Backbone CNN / ViT\n(ConvNeXt / Swin-T)\n[Unfrozen Layer 4]"]
    C --> D["Hierarchical Temporal Module\n(B8 Team-Wise BiLSTM)"]
    D --> E["Cross-Entropy Loss\n(Backprop all the way to CNN)"]
    style C fill:#e67e22,stroke:#d35400,stroke-width:2px,color:#fff
    style D fill:#2ecc71,stroke:#27ae60,stroke-width:2px,color:#fff
```

### Proposed Mechanism:
- **Architecture:** Unfreeze the top stage (Layer 4) of ResNet-50 (or substitute with modern ConvNeXt-Tiny or Swin Transformer).
- **Gradient Flow:** Use gradient checkpointing and mixed-precision (`FP16` / `BF16`) to backpropagate gradients directly from the group activity loss through the temporal pooling layers and back into the visual backbone.
- **Expected Benefit:** Visual filters adapt specifically to recognize group-level affordances (e.g. ball proximity, player gaze, and joint body orientation toward the net) rather than generic static appearance.
- **Projected Gain:** **+1.5% to +2.0% Test Accuracy**.

---

## 3. Vision Pillar 2: Actor-Relation Graphs & Spatio-Temporal Transformers — *Speculative Target, Not Evaluated*

```mermaid
flowchart TD
    subgraph Current Approach ["Current B8 (Heuristic Court Splitting)"]
        P1["Left Team Pool\n(cx < x_net)"]
        P2["Right Team Pool\n(cx >= x_net)"]
        P1 & P2 --> Fusion["Concatenation [L, R]"]
    end
    
    subgraph Proposed Vision ["Proposed (Learned Relational Attention)"]
        N["Player Embeddings\n(K=12 Players)"] --> GAT["Multi-Head Graph Attention (GAT)\nor Spatio-Temporal Transformer"]
        GAT --> R["Learned Relational Matrix A_ij\n(Who passes to whom?)"]
        R --> S["Dynamic Key-Actor Gating\n(Setter <-> Spiker Attention)"]
    end
```

### Proposed Mechanism:
- **Graph Attention Networks (GAT) / Actor-Relation Graphs (ARG):** Treat each player $i$ as a graph node. The edge weight $e_{ij}$ represents the tactical interaction between player $i$ and player $j$:
  $$\alpha_{ij} = \frac{\exp\left(\text{LeakyReLU}\left(\mathbf{a}^T [W\mathbf{h}_i \parallel W\mathbf{h}_j \parallel \Delta \mathbf{s}_{ij}]\right)\right)}{\sum_{k \in \mathcal{N}_i} \exp\left(\text{LeakyReLU}\left(\mathbf{a}^T [W\mathbf{h}_i \parallel W\mathbf{h}_k \parallel \Delta \mathbf{s}_{ik}]\right)\right)}$$
  where $\Delta \mathbf{s}_{ij} = (\Delta x, \Delta y, \Delta \text{scale})$ encodes relative spatial configuration.
- **Spatio-Temporal Transformer (GroupFormer):** Alternating Spatial Self-Attention across players in the same frame, followed by Temporal Self-Attention across frames for each player.
- **Expected Benefit:** Completely eliminates heuristic net boundaries. The model naturally learns that two players close to the net jumping simultaneously represent a spike-and-block interaction.
- **Projected Gain:** **+1.8% to +2.5% Test Accuracy**.

---

## 4. Vision Pillar 3: Multi-Task Learning with Joint Loss — *Speculative Target, Not Evaluated*

### Proposed Formulation:
Instead of treating atomic player actions merely as fixed, noisy inputs, optimize the network jointly on both individual and group objectives:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{group}}(\hat{y}_{\text{group}}, y_{\text{group}}) + \lambda_1 \sum_{k=1}^{K} \mathcal{L}_{\text{action}}(\hat{a}_k, a_k) + \lambda_2 \mathcal{L}_{\text{key}}(\hat{w}_k, \mathbb{I}[k = \text{key\_actor}])$$
where:
- $\mathcal{L}_{\text{group}}$ is the Cross-Entropy loss for the 8 group activities.
- $\mathcal{L}_{\text{action}}$ is the Cross-Entropy loss for individual atomic actions of each player.
- $\mathcal{L}_{\text{key}}$ is a binary focal loss encouraging the network to allocate maximum attention weights to the player actively touching or striking the ball.
- $\lambda_1 = 0.5, \lambda_2 = 0.2$ are uncertainty-weighted loss coefficients.

### Expected Benefit:
- Solves the upstream action error propagation permanently.
- The shared representations are regularized, preventing overfitting on small group activity sample sizes.

---

## 5. Vision Pillar 4: Active Ball Trajectory Tracking & Multimodal Fusion — *Speculative Target, Not Evaluated*

<p align="center">
  <img src="../outputs/figures/audit_fig5_pipeline_ball.png" alt="Pipeline Architecture with Ball Trajectory Integration" width="90%">
</p>

### Root Cause & Motivation:
In our empirical error analysis, **33.9% of all remaining errors** in B8 (42 out of 124 total test errors) stem from confusion between `set` and `pass` (25 errors) or `set` and `spike` (17 errors). Because player postures for crouching setters and passing defenders can appear identical from broadcast camera angles, the ball's physical state (flight velocity vector, apex height above net, and proximity to active player hands) is the essential missing modality:

### Proposed Mechanism:
- Leverage the official ball position annotations for the Volleyball dataset (Perez et al., available as a dataset extension).
- Incorporate a micro-ball detector (e.g. TrackNetV2) tracking temporal ball coordinates $(x_{\text{ball}}^{(t)}, y_{\text{ball}}^{(t)}, v_x^{(t)}, v_y^{(t)})$.
- Concatenate the 4-d ball dynamics into the Scene-Level BiLSTM stream alongside player team representations.
- Downward ball trajectory terminating on the court floor provides definitive physical confirmation of `winpoint`, high parabolic vertical arcs confirm `set`, and high-velocity downward spikes past the net plane confirm `spike`.

---

## 6. Strategic Summary of Roadmap Targets *(Speculative Targets, Not Evaluated)*

| Horizon | Milestone Description | Primary Technology | Target Test Accuracy |
| :--- | :--- | :--- | :---: |
| **Current (B8 Reference)** | **Team-Wise Hierarchical BiLSTM ($T=16$, Balanced Projection)** | **BiLSTM + Adaptive Court Pool** | **90.73%** |
| **Short-Term (Phase 1)** | Multi-Task Joint Training ($\mathcal{L}_{\text{group}} + \lambda \mathcal{L}_{\text{action}}$) | Shared Backprop + Action Heads | **91.80% - 92.40% (speculative, not evaluated)** |
| **Mid-Term (Phase 2)** | Actor-Relation Graphs & Spatio-Temporal Transformers | GAT / Multi-Head Self-Attention | **92.50% - 93.80% (speculative, not evaluated)** |
| **Long-Term (Phase 3)** | End-to-End Multimodal Vision + Ball Trajectory Fusion | Swin-T + TrackNetV2 + Ball Fusion | **94.50%+ (speculative, not evaluated)** |

---

## 7. Planned Directions, Not Yet Implemented

All items below are **planned / not evaluated** and represent future engineering and experimental work beyond the current `v1.0` scope:

1. **End-to-End Training & Full Video-to-Classification Latency** *(planned / not evaluated)*:
   - Replace frozen ResNet-50 feature extraction with end-to-end joint training of the visual backbone and temporal hierarchy, and measure full end-to-end latency from raw video decoding and player detection/tracking through final group activity classification.
2. **Hierarchical Relational Networks (Ibrahim and Mori, ECCV 2018), planned / not evaluated:**
   - Implement a Graph Neural Network (GNN) baseline following: Mostafa S. Ibrahim and Greg Mori, *"Hierarchical Relational Networks for Group Activity Recognition and Retrieval"*, ECCV 2018.
3. **Capacity-Matched Head Ablation** *(planned / not evaluated)*:
   - Conduct a controlled ablation study using a capacity-matched classification head on the same official split and random seeds to isolate the individual contribution of multi-scale residual fusion from parameter count differences.
4. **Extended Multi-Seed & Multi-Split Evaluation** *(planned / not evaluated)*:
   - Evaluate across additional random seeds and multiple train/validation/test splits to further measure stability and split sensitivity.
