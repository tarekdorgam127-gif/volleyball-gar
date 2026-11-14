"""
B4 Scene-Level LSTM Model — src/models/b4_scene_lstm.py

Temporal model over full-scene frame feature sequences (Baseline B4).
Architecture:
  • Input: (B, T, 2048) ResNet-50 GAP feature sequence (T=10 frames).
  • LayerNorm + Input Dropout: Stabilizes feature distributions and prevents overfitting.
  • Bidirectional LSTM: Models bidirectional temporal dynamics across the frame sequence.
  • Temporal Attention Pooling: Dynamically weights the salient moment (e.g. spike/set/winpoint).
  • Keyframe Residual Conditioning: Preserves keyframe scene context from B1.
  • Regularized Classifier Head: LayerNorm, Dropout, Linear(128), ReLU, Dropout, Linear(num_classes).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class B4SceneLSTM(nn.Module):
    """
    Temporal Scene-Level LSTM for Group Activity Recognition (8 classes).

    Args:
        in_dim     : feature dimension per frame (default 2048 for ResNet-50 GAP)
        hidden_dim : LSTM hidden state dimension per direction (default 256 -> 512 bidirectional)
        num_classes: number of group activity classes (default 8)
        dropout    : dropout rate for regularisation
    """

    def __init__(
        self,
        in_dim: int = 2048,
        hidden_dim: int = 256,
        num_classes: int = 8,
        dropout: float = 0.4,
    ):
        super().__init__()

        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

        # ── Normalisation & Input Regularisation ─────────────────────────────
        self.norm = nn.LayerNorm(in_dim)
        self.input_drop = nn.Dropout(p=0.2)

        # ── Bidirectional Temporal Modeling ──────────────────────────────────
        self.lstm = nn.LSTM(
            input_size=in_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=True,
        )

        # ── Temporal Attention Pooling ───────────────────────────────────────
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

        # ── Keyframe Residual Conditioning ───────────────────────────────────
        # In a 10-frame window centered around the key action, frame index 5
        # is the central keyframe from B1.
        self.key_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.ReLU(),
        )

        # ── Classification Head ──────────────────────────────────────────────
        total_features = hidden_dim * 4  # (context: 512) + (keyframe: 512) = 1024
        self.head = nn.Sequential(
            nn.LayerNorm(total_features),
            nn.Dropout(p=dropout),
            nn.Linear(total_features, 128),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        """
        Args:
            x: (B, T, 2048) sequence of frame features

        Returns:
            logits: (B, num_classes)
            (optional) weights: (B, T) attention weights
        """
        # Feature normalisation
        norm_x = self.norm(x)

        # Keyframe representation (central frame, index 5 of 10)
        mid_idx = norm_x.shape[1] // 2
        key_feat = norm_x[:, mid_idx]
        key_emb = self.key_proj(key_feat)

        # Temporal sequence encoding
        dropped_x = self.input_drop(norm_x)
        out, _ = self.lstm(dropped_x)  # (B, T, hidden_dim * 2)

        # Attention weights over time steps
        scores = self.attn(out).squeeze(-1)  # (B, T)
        weights = F.softmax(scores, dim=-1)  # (B, T)
        context = torch.sum(out * weights.unsqueeze(-1), dim=1)  # (B, hidden_dim * 2)

        # Fusion of temporal context and keyframe semantics
        combined = torch.cat([context, key_emb], dim=-1)  # (B, hidden_dim * 4)
        logits = self.head(combined)

        if return_attention:
            return logits, weights
        return logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─── Quick smoke-test ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    model = B4SceneLSTM(in_dim=2048, hidden_dim=256, num_classes=8, dropout=0.4).to(device)
    print(f"Trainable params: {model.count_parameters():,}")

    dummy = torch.randn(4, 10, 2048, device=device)
    logits, attn = model(dummy, return_attention=True)
    print(f"Logits shape : {logits.shape}")  # (4, 8)
    print(f"Attn shape   : {attn.shape}")    # (4, 10)
    print("Attn sums    :", attn.sum(dim=-1).tolist())

    print("\n✅ B4SceneLSTM smoke-test passed!")
