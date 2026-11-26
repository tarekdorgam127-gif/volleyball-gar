"""
Baseline B7: Hierarchical Deep Temporal Model (CVPR 2016)
src/models/b7_hierarchical_lstm.py

Architecture:
  Level 1: Person-Level Temporal LSTM
    - Inputs: Features for each player across T=16 frames (K, 16, D_in)
    - Bidirectional LSTM (hidden_dim=128 -> 256)
    - Output: Temporal hidden states for each player at each time step (K, T, H_person)

  Pooling across players per frame (t = 1..T):
    - At each time step t, pool across all K players via Max-Pooling (+ Mean-Pooling)
    - Frame representation at step t: f_t in R^{H_person}

  Level 2: Scene-Level Temporal LSTM
    - Inputs: Sequence of frame states across time (T, H_scene_in)
    - Bidirectional LSTM (hidden_dim=128 -> 256)
    - Temporal Attention / Pooling over scene states -> final scene descriptor

  Classifier Head:
    - LayerNorm -> Dropout -> Linear(256 -> 128) -> ReLU -> Dropout -> Linear(128 -> 8)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class B7HierarchicalModel(nn.Module):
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

        # ── Balanced Feature Encoding & Soft-Gating ─────────────────────────
        self.vis_norm = nn.LayerNorm(2048)
        self.vis_proj = nn.Sequential(
            nn.Linear(2048, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
        )
        self.act_proj = nn.Sequential(
            nn.Linear(9, 32),
            nn.LayerNorm(32),
            nn.ReLU(),
        )
        self.pos_proj = nn.Sequential(
            nn.Linear(4, 32),
            nn.LayerNorm(32),
            nn.ReLU(),
        )
        lstm_in_dim = 256 + 32 + 32  # 320

        # ── Level 1: Player-Level Temporal LSTM ─────────────────────────────
        self.person_drop = nn.Dropout(p=0.2)
        self.person_lstm = nn.LSTM(
            input_size=lstm_in_dim,
            hidden_size=person_hidden,
            batch_first=True,
            bidirectional=True,
        )
        p_out_dim = person_hidden * 2  # 256

        # Person Temporal Attention & Keyframe Residual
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
        player_rep_dim = p_out_dim * 2  # 512

        # ── Level 2: Global Spatial Pooling per Frame ───────────────────────
        # A) Frame-by-frame global pooling for Scene LSTM: Max (256) + Mean (256) = 512
        scene_in_dim = p_out_dim * 2  # 512

        # B) Player-level global pooling (Level 1 skip): Max (512) + Mean (512) = 1024
        player_pooled_dim = player_rep_dim * 2  # 1024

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
        total_dim = player_pooled_dim + s_out_dim  # 1024 + 256 = 1280
        self.head = nn.Sequential(
            nn.LayerNorm(total_dim),
            nn.Dropout(p=dropout),
            nn.Linear(total_dim, 256),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )

    def forward_clip(self, player_feats: torch.Tensor) -> torch.Tensor:
        """
        player_feats: (K, T, 2061) where K is players, T frames
        Returns:
            fused_rep: (total_dim,)
        """
        K, T, _ = player_feats.shape
        device = player_feats.device

        # 1. Balanced Feature Projection & Soft-Gating
        vis = self.vis_proj(self.vis_norm(player_feats[..., :2048]))
        act = self.act_proj(player_feats[..., 2048:2057])
        pos = self.pos_proj(player_feats[..., 2057:])
        balanced_p = torch.cat([vis, act, pos], dim=-1)  # (K, T, 320)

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

        # 2b. Player-Level Global Pooling (Max + Mean across all K players)
        p_max = torch.max(player_embeddings, dim=0)[0]  # 512
        p_mean = torch.mean(player_embeddings, dim=0)   # 512
        player_global_rep = torch.cat([p_max, p_mean], dim=0)  # (1024,)

        # 3. Pool across players at each time step t for Scene LSTM (Global Max + Mean)
        p_by_t = person_out.transpose(0, 1)  # (T, K, 256)
        max_pooled = torch.max(p_by_t, dim=1)[0]   # (T, 256)
        mean_pooled = torch.mean(p_by_t, dim=1)    # (T, 256)
        frame_seq = torch.cat([max_pooled, mean_pooled], dim=-1).unsqueeze(0)  # (1, T, 512)

        # 4. Scene-Level Temporal LSTM
        norm_s = self.scene_norm(frame_seq)
        drop_s = self.scene_drop(norm_s)
        scene_out, _ = self.scene_lstm(drop_s)  # (1, T, 256)

        # 5. Temporal Attention Pooling over scene sequence
        scores = self.scene_attn(scene_out).squeeze(-1)  # (1, T)
        weights = F.softmax(scores, dim=-1)              # (1, T)
        scene_rep = torch.sum(scene_out * weights.unsqueeze(-1), dim=1).squeeze(0)  # (256,)

        # 6. Hierarchical Fusion
        fused_rep = torch.cat([player_global_rep, scene_rep], dim=0)  # (1280,)
        return fused_rep
        return fused_rep

    def forward(self, batch_feats: list) -> torch.Tensor:
        """
        batch_feats: list of length B, each tensor is (K_b, T, 2061)
        """
        scene_reps = [self.forward_clip(f) for f in batch_feats]
        scene_tensor = torch.stack(scene_reps, dim=0)  # (B, s_out_dim)
        logits = self.head(scene_tensor)               # (B, num_classes)
        return logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = B7HierarchicalModel().to(device)
    print(f"Device: {device}")
    print(f"B7 Model parameters: {model.count_parameters():,}")

    dummy_clip1 = torch.randn(12, 9, 2061, device=device)
    dummy_clip2 = torch.randn(10, 9, 2061, device=device)

    out = model([dummy_clip1, dummy_clip2])
    print(f"Output shape: {out.shape}")  # (2, 8)
    print("✅ Smoke test passed!")
