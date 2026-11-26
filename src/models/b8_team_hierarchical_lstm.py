"""
Baseline B8: Team-Wise Hierarchical Deep Temporal Model with Adaptive Court Partitioning
src/models/b8_team_hierarchical_lstm.py

Architecture:
  Input Encoding (Balanced Feature Projection):
    - Decouples visual features, action probabilities, and spatial bboxes:
        * Visual features : Linear(2048 -> 256) + LayerNorm + ReLU
        * Action probabilities : Linear(9 -> 32) + LayerNorm + ReLU (mitigates upstream bias)
        * Spatial positions : Linear(4 -> 32) + LayerNorm + ReLU
    - Fused balanced representation: 320-d per player per frame

  Level 1: Person-Level Temporal BiLSTM
    - Inputs: Features for each player across T=16 frames: (K, 16, 320)
    - Bidirectional LSTM (hidden_dim=128 -> 256 per time step)
    - Temporal Attention Pooling + Keyframe Projection Residual -> 512-d Player Descriptor

  Level 2: Adaptive Court Partitioning & Team-Wise Spatial Pooling
    - Estimates net boundary x_net dynamically per clip (largest inter-player gap)
    - Frame-level pooling: Left Team (Max+Mean = 512) || Right Team (Max+Mean = 512) -> 1024-d
    - Player-level pooling: Left Team (Max+Mean = 1024) || Right Team (Max+Mean = 1024) -> 2048-d

  Level 3: Scene-Level Temporal BiLSTM
    - Inputs: Sequence of team-structured frame states: (16, 1024)
    - Bidirectional LSTM (hidden_dim=128 -> 256)
    - Temporal Attention Pooling across the 16 time steps -> 256-d Scene Representation

  Classification Head (Hierarchical Skip Fusion):
    - Multi-scale concatenation: Player Team Representation (2048) + Scene Temporal State (256) = 2304-d
    - LayerNorm -> Dropout(0.5) -> Linear(2304 -> 256) -> ReLU -> Dropout(0.5) -> Linear(256 -> 8)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class B8TeamHierarchicalModel(nn.Module):
    def __init__(
        self,
        in_dim: int = 2061,
        person_hidden: int = 128,
        scene_hidden: int = 128,
        num_classes: int = 8,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.person_hidden = person_hidden
        self.scene_hidden = scene_hidden
        self.num_classes = num_classes

        # ── Balanced Feature Projection ─────────────────────────────────────
        # Decouples 2048 visual features, 9 biased action probs, and 4 spatial coordinates
        self.vis_norm = nn.LayerNorm(2048)
        self.vis_proj = nn.Sequential(
            nn.Linear(2048, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
        )

        # Action Subspace Projection: projects upstream action probabilities into a regulated
        # 32-d subspace to prevent overconfident biased classes from overpowering visual representations
        self.act_proj = nn.Sequential(
            nn.Linear(9, 32),
            nn.LayerNorm(32),
            nn.ReLU(),
        )

        # Spatial Position Embedding
        self.pos_proj = nn.Sequential(
            nn.Linear(4, 32),
            nn.LayerNorm(32),
            nn.ReLU(),
        )

        lstm_in_dim = 256 + 32 + 32  # 320-dim balanced representation

        # ── Level 1: Person-Level Temporal LSTM ─────────────────────────────
        self.person_drop = nn.Dropout(p=0.2)
        self.person_lstm = nn.LSTM(
            input_size=lstm_in_dim,
            hidden_size=person_hidden,
            batch_first=True,
            bidirectional=True,
        )
        p_out_dim = person_hidden * 2  # 256

        # Person Temporal Attention & Keyframe Residual (as perfected in B5)
        self.person_attn = nn.Sequential(
            nn.Linear(p_out_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        self.key_proj = nn.Sequential(
            nn.Linear(lstm_in_dim, p_out_dim),
            nn.LayerNorm(p_out_dim),
            nn.ReLU(),
        )
        # Full representation per player = context (256) + keyframe residual (256) = 512
        player_rep_dim = p_out_dim * 2  # 512

        # ── Level 2: Team-Wise Spatial Pooling ──────────────────────────────
        # A) Frame-by-frame team pooling for Scene LSTM:
        #    Left (Max: 256 + Mean: 256 = 512) + Right (Max: 256 + Mean: 256 = 512) = 1024
        scene_in_dim = p_out_dim * 4  # 1024

        # B) Player-level team pooling (Level 1 skip representation):
        #    Left (Max: 512 + Mean: 512 = 1024) + Right (Max: 512 + Mean: 512 = 1024) = 2048
        player_pooled_dim = player_rep_dim * 4  # 2048

        # ── Level 3: Scene-Level Temporal LSTM ──────────────────────────────
        self.scene_norm = nn.LayerNorm(scene_in_dim)
        self.scene_drop = nn.Dropout(p=0.2)
        self.scene_lstm = nn.LSTM(
            input_size=scene_in_dim,
            hidden_size=scene_hidden,
            batch_first=True,
            bidirectional=True,
        )
        s_out_dim = scene_hidden * 2  # 256

        # Temporal attention over scene time steps
        self.scene_attn = nn.Sequential(
            nn.Linear(s_out_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

        # ── Hierarchical Fusion & Classification Head ───────────────────────
        # Combines Player-Level Team Representation (2048) + Scene-Level Temporal Context (256) = 2304
        total_dim = player_pooled_dim + s_out_dim  # 2304
        self.head = nn.Sequential(
            nn.LayerNorm(total_dim),
            nn.Dropout(p=dropout),
            nn.Linear(total_dim, 256),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )

    def forward_clip(
        self,
        player_feats: torch.Tensor,
        player_cxs: torch.Tensor,
    ) -> torch.Tensor:
        """
        player_feats: (K, T, 2061)
        player_cxs  : (K,) centroid horizontal position in [0, 1]
        Returns:
            fused_rep: (total_dim,)
        """
        K, T, _ = player_feats.shape
        device = player_feats.device

        # 1. Balanced Feature Projection & Soft-Gating
        vis = self.vis_proj(self.vis_norm(player_feats[..., :2048]))  # (K, T, 256)
        act = self.act_proj(player_feats[..., 2048:2057])             # (K, T, 32)
        pos = self.pos_proj(player_feats[..., 2057:])                 # (K, T, 32)
        balanced_p = torch.cat([vis, act, pos], dim=-1)               # (K, T, 320)

        # 2. Person Temporal LSTM
        drop_p = self.person_drop(balanced_p)
        person_out, _ = self.person_lstm(drop_p)  # (K, T, p_out_dim=256)

        # 2a. Player-Level Temporal Attention & Keyframe Residual
        mid_idx = T // 2
        key_feat = balanced_p[:, mid_idx]
        key_emb = self.key_proj(key_feat)  # (K, 256)

        p_scores = self.person_attn(person_out).squeeze(-1)  # (K, T)
        p_weights = F.softmax(p_scores, dim=-1)              # (K, T)
        p_context = torch.sum(person_out * p_weights.unsqueeze(-1), dim=1)  # (K, 256)
        player_embeddings = torch.cat([p_context, key_emb], dim=-1)         # (K, 512)

        # Adaptive Court Partitioning: find true net boundary between player clusters
        if K >= 4:
            sorted_cxs, _ = torch.sort(player_cxs)
            min_i = max(1, K // 2 - 2)
            max_i = min(K - 2, K // 2 + 2)
            gaps = sorted_cxs[min_i + 1:max_i + 1] - sorted_cxs[min_i:max_i]
            max_gap_idx = torch.argmax(gaps).item() + min_i
            cand_net = ((sorted_cxs[max_gap_idx] + sorted_cxs[max_gap_idx + 1]) / 2.0).item()
            if 0.35 <= cand_net <= 0.65:
                net_x = cand_net
            else:
                net_x = 0.5
        else:
            net_x = 0.5

        left_mask = (player_cxs < net_x)
        right_mask = (player_cxs >= net_x)

        # Fallback guarantee: ensure at least one player on each side
        if not left_mask.any():
            left_mask[torch.argmin(player_cxs)] = True
            right_mask[torch.argmin(player_cxs)] = False
        if not right_mask.any():
            right_mask[torch.argmax(player_cxs)] = True
            left_mask[torch.argmax(player_cxs)] = False

        p_dim = person_out.shape[-1]         # 256
        rep_dim = player_embeddings.shape[-1] # 512

        # 1b. Player-Level Team-Wise Court-Aware Pooling
        if left_mask.any():
            l_pe = player_embeddings[left_mask]
            l_p_max = torch.max(l_pe, dim=0)[0]
            l_p_mean = torch.mean(l_pe, dim=0)
            l_p_vec = torch.cat([l_p_max, l_p_mean], dim=0)  # 1024
        else:
            l_p_vec = torch.zeros(rep_dim * 2, device=device)

        if right_mask.any():
            r_pe = player_embeddings[right_mask]
            r_p_max = torch.max(r_pe, dim=0)[0]
            r_p_mean = torch.mean(r_pe, dim=0)
            r_p_vec = torch.cat([r_p_max, r_p_mean], dim=0)  # 1024
        else:
            r_p_vec = torch.zeros(rep_dim * 2, device=device)

        player_team_rep = torch.cat([l_p_vec, r_p_vec], dim=0)  # (2048,)

        # 2. Frame-by-Frame Team-Wise Pooling (t = 1..T) for Scene LSTM (Vectorized)
        if left_mask.any():
            l_states = person_out[left_mask]                    # (K_left, T, p_dim=256)
            l_max = torch.max(l_states, dim=0)[0]               # (T, 256)
            l_mean = torch.mean(l_states, dim=0)                # (T, 256)
            l_vec = torch.cat([l_max, l_mean], dim=-1)          # (T, 512)
        else:
            l_vec = torch.zeros(T, p_dim * 2, device=device)

        if right_mask.any():
            r_states = person_out[right_mask]                  # (K_right, T, p_dim=256)
            r_max = torch.max(r_states, dim=0)[0]               # (T, 256)
            r_mean = torch.mean(r_states, dim=0)                # (T, 256)
            r_vec = torch.cat([r_max, r_mean], dim=-1)          # (T, 512)
        else:
            r_vec = torch.zeros(T, p_dim * 2, device=device)

        frame_seq = torch.cat([l_vec, r_vec], dim=-1).unsqueeze(0)  # (1, T, 1024)

        # 3. Scene-Level Temporal LSTM
        norm_s = self.scene_norm(frame_seq)
        drop_s = self.scene_drop(norm_s)
        scene_out, _ = self.scene_lstm(drop_s)  # (1, T, s_out_dim=256)

        # 4. Temporal Attention Pooling over Scene LSTM
        s_scores = self.scene_attn(scene_out).squeeze(-1)  # (1, T)
        s_weights = F.softmax(s_scores, dim=-1)            # (1, T)
        scene_rep = torch.sum(scene_out * s_weights.unsqueeze(-1), dim=1).squeeze(0)  # (256,)

        # 5. Hierarchical Multi-Scale Fusion: Player-Level Dynamics + Scene-Level Flow
        fused_rep = torch.cat([player_team_rep, scene_rep], dim=0)  # (2304,)
        return fused_rep

    def forward(
        self,
        batch_feats: list,
        batch_cxs: list,
    ) -> torch.Tensor:
        """
        batch_feats: list of length B, each (K_b, T, 2061)
        batch_cxs  : list of length B, each (K_b,)
        """
        scene_reps = [self.forward_clip(f, c) for f, c in zip(batch_feats, batch_cxs)]
        scene_tensor = torch.stack(scene_reps, dim=0)  # (B, s_out_dim)
        logits = self.head(scene_tensor)               # (B, num_classes)
        return logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = B8TeamHierarchicalModel().to(device)
    print(f"Device: {device}")
    print(f"B8 Model parameters: {model.count_parameters():,}")

    c1_f = torch.randn(12, 9, 2061, device=device)
    c1_c = torch.tensor([0.2, 0.3, 0.4, 0.25, 0.35, 0.45, 0.6, 0.7, 0.8, 0.65, 0.75, 0.85], device=device)

    c2_f = torch.randn(10, 9, 2061, device=device)
    c2_c = torch.tensor([0.2, 0.3, 0.4, 0.25, 0.35, 0.6, 0.7, 0.8, 0.65, 0.75], device=device)

    out = model([c1_f, c2_f], [c1_c, c2_c])
    print(f"Output shape: {out.shape}")  # (2, 8)
    print("✅ Smoke test passed!")
