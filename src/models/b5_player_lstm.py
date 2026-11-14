"""
Baseline B5 Model — src/models/b5_player_lstm.py

Hierarchical Model: Player-Level Temporal LSTM with Court-Aware Spatial Pooling.

Architecture:
  1. Input: For each player, a sequence of T=9 frame features: (K, T, D_in).
  2. Input Layer: Normalisation + Projection of visual (2048), action probs (9), spatial bbox (4).
  3. Person-Level Temporal LSTM:
       - Bidirectional LSTM (hidden_dim=128 per direction -> 256).
       - Temporal Attention Pooling across the 9 frames to get a rich representation per player: p_i in R^256.
  4. Court-Aware Spatial Pooling (Left vs Right):
       - Left court players (cx < 0.5): Max-Pool + Mean-Pool -> 512-dim.
       - Right court players (cx >= 0.5): Max-Pool + Mean-Pool -> 512-dim.
       - Concatenated Scene Representation -> 1024-dim.
  5. Regularized Classification Head:
       - LayerNorm -> Dropout(0.5) -> Linear(1024 -> 128) -> ReLU -> Dropout(0.5) -> Linear(128 -> 8).
"""

from typing import Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class PlayerTemporalLSTM(nn.Module):
    """
    Encodes the temporal dynamics of an individual player over T frames.
    Input : (N_players, T, D_in)
    Output: (N_players, D_out)
    """

    def __init__(
        self,
        in_dim: int = 2061,  # 2048 visual + 9 action probs + 4 spatial
        hidden_dim: int = 128,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim

        self.norm = nn.LayerNorm(in_dim)
        self.input_drop = nn.Dropout(p=0.2)

        self.lstm = nn.LSTM(
            input_size=in_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=True,
        )

        # Temporal attention over the T frames for this player
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

        # Central keyframe projection residual
        self.key_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (N, T, D_in) where N is number of players, T is frames
        Returns: (N, hidden_dim * 4) representation per player
        """
        norm_x = self.norm(x)
        mid_idx = norm_x.shape[1] // 2
        key_feat = norm_x[:, mid_idx]
        key_emb = self.key_proj(key_feat)  # (N, hidden_dim * 2)

        dropped_x = self.input_drop(norm_x)
        out, _ = self.lstm(dropped_x)      # (N, T, hidden_dim * 2)

        scores = self.attn(out).squeeze(-1)            # (N, T)
        weights = F.softmax(scores, dim=-1)            # (N, T)
        context = torch.sum(out * weights.unsqueeze(-1), dim=1)  # (N, hidden_dim * 2)

        # Fusion of player temporal dynamics + keyframe state
        player_emb = torch.cat([context, key_emb], dim=-1)       # (N, hidden_dim * 4)
        return player_emb


class B5HierarchicalModel(nn.Module):
    """
    Baseline B5: Full Hierarchical Group Activity Recognition Model.
    Processes clips with variable numbers of players (K_i <= 12).
    """

    def __init__(
        self,
        in_dim: int = 2061,
        lstm_hidden: int = 128,
        num_classes: int = 8,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.lstm_hidden = lstm_hidden
        self.num_classes = num_classes

        # 1. Player-Level Temporal LSTM
        self.player_lstm = PlayerTemporalLSTM(
            in_dim=in_dim,
            hidden_dim=lstm_hidden,
            dropout=dropout,
        )
        player_rep_dim = lstm_hidden * 4  # 128 * 4 = 512

        # 2. Court-Aware Spatial Pooling:
        # Left Court (Max + Mean = 1024) + Right Court (Max + Mean = 1024) = 2048
        pooled_dim = player_rep_dim * 4

        # 3. Regularized Classification Head
        self.head = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Dropout(p=dropout),
            nn.Linear(pooled_dim, 256),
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
        Processes a single clip.
        player_feats: (K, T, 2061)
        player_cxs  : (K,) centroid horizontal position in [0, 1]
        Returns:
            pooled_rep: (pooled_dim,)
        """
        K = player_feats.shape[0]
        player_embeddings = self.player_lstm(player_feats)  # (K, player_rep_dim)

        left_mask = (player_cxs < 0.5)
        right_mask = (player_cxs >= 0.5)
        rep_dim = player_embeddings.shape[1]

        # Left court pooling
        if left_mask.any():
            left_feats = player_embeddings[left_mask]
            left_max = torch.max(left_feats, dim=0)[0]
            left_mean = torch.mean(left_feats, dim=0)
            left_vec = torch.cat([left_max, left_mean], dim=0)
        else:
            left_vec = torch.zeros(rep_dim * 2, device=player_feats.device)

        # Right court pooling
        if right_mask.any():
            right_feats = player_embeddings[right_mask]
            right_max = torch.max(right_feats, dim=0)[0]
            right_mean = torch.mean(right_feats, dim=0)
            right_vec = torch.cat([right_max, right_mean], dim=0)
        else:
            right_vec = torch.zeros(rep_dim * 2, device=player_feats.device)

        pooled_rep = torch.cat([left_vec, right_vec], dim=0)  # (pooled_dim,)
        return pooled_rep

    def forward(
        self,
        batch_feats: list,
        batch_cxs: list,
    ) -> torch.Tensor:
        """
        Batch forward pass.
        batch_feats: list of length B, each (K_b, T, 2061)
        batch_cxs  : list of length B, each (K_b,)
        """
        pooled_reps = []
        for feats, cxs in zip(batch_feats, batch_cxs):
            rep = self.forward_clip(feats, cxs)
            pooled_reps.append(rep)

        scene_tensor = torch.stack(pooled_reps, dim=0)  # (B, pooled_dim)
        logits = self.head(scene_tensor)               # (B, num_classes)
        return logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─── Quick smoke-test ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    model = B5HierarchicalModel(in_dim=2061, lstm_hidden=128, num_classes=8).to(device)
    print(f"B5HierarchicalModel Trainable params: {model.count_parameters():,}")

    # Dummy batch of 2 clips: clip 1 has 12 players, clip 2 has 10 players
    c1_feats = torch.randn(12, 9, 2061, device=device)
    c1_cxs = torch.tensor([0.2, 0.3, 0.4, 0.25, 0.35, 0.45, 0.6, 0.7, 0.8, 0.65, 0.75, 0.85], device=device)

    c2_feats = torch.randn(10, 9, 2061, device=device)
    c2_cxs = torch.tensor([0.2, 0.3, 0.4, 0.25, 0.35, 0.6, 0.7, 0.8, 0.65, 0.75], device=device)

    logits = model([c1_feats, c2_feats], [c1_cxs, c2_cxs])
    print(f"Output logits shape: {logits.shape}")  # (2, 8)
    print("\n✅ B5HierarchicalModel smoke-test passed!")
