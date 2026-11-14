"""
B4 Direct Scene-Level LSTM Model — src/models/b4_direct_lstm.py

Baseline B4 — Implementation #2 (Unified / Direct Architecture).
Directly extends the B1-tuned ResNet-50 classifier network with an LSTM layer
and classification head.

Unlike Implementation #1 (which requires offline feature extraction to .pt files),
Implementation #2 is an end-to-end network that accepts raw video frames directly:
  Input: (B, T, 3, 224, 224)
    │
    ▼
  ResNet-50 Backbone (B1 pretrained, GAP) -> (B, T, 2048)
    │
    ▼
  LayerNorm + Bidirectional LSTM (hidden_dim) -> (B, T, hidden_dim * 2)
    │
    ▼
  Temporal Attention Pooling + Keyframe Residual Conditioning
    │
    ▼
  Classification Head -> Logits (B, num_classes)
"""

import os
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm


class B4DirectLSTM(nn.Module):
    """
    Baseline B4 — Implementation #2:
    Directly combines ResNet-50 backbone with temporal LSTM for end-to-end inference
    and training without requiring explicit offline feature extraction.

    Args:
        num_classes    : number of group activity classes (default 8)
        num_frames     : number of frames per clip (default 10)
        hidden_dim     : LSTM hidden state dimension per direction (default 128)
        dropout        : dropout probability for regularization (default 0.5)
        freeze_backbone: whether to freeze ResNet-50 backbone weights (default True)
        b1_checkpoint  : path to B1 checkpoint to load backbone weights from
    """

    def __init__(
        self,
        num_classes: int = 8,
        num_frames: int = 10,
        hidden_dim: int = 128,
        dropout: float = 0.5,
        freeze_backbone: bool = True,
        b1_checkpoint: Optional[str] = None,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.num_frames = num_frames
        self.hidden_dim = hidden_dim
        self.freeze_backbone = freeze_backbone
        self.feature_dim = 2048

        # ── 1. CNN Backbone (ResNet-50 without fc head) ─────────────────────
        weights = tvm.ResNet50_Weights.DEFAULT if b1_checkpoint is None else None
        backbone_base = tvm.resnet50(weights=weights)
        self.backbone = nn.Sequential(*list(backbone_base.children())[:-1])  # (B, 2048, 1, 1)

        # Load weights from B1-tuned model if provided
        if b1_checkpoint is not None and os.path.exists(b1_checkpoint):
            self._load_b1_weights(b1_checkpoint)

        # Freeze backbone parameters if requested
        if self.freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        # ── 2. Normalisation & Input Regularisation ─────────────────────────
        self.norm = nn.LayerNorm(self.feature_dim)
        self.input_drop = nn.Dropout(p=0.2)

        # ── 3. Bidirectional Temporal LSTM ──────────────────────────────────
        self.lstm = nn.LSTM(
            input_size=self.feature_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=True,
        )

        # ── 4. Temporal Attention Pooling ───────────────────────────────────
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

        # ── 5. Keyframe Residual Conditioning ───────────────────────────────
        self.key_proj = nn.Sequential(
            nn.Linear(self.feature_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.ReLU(),
        )

        # ── 6. Classification Head ──────────────────────────────────────────
        total_features = hidden_dim * 4  # (context: 2*H) + (keyframe: 2*H)
        self.head = nn.Sequential(
            nn.LayerNorm(total_features),
            nn.Dropout(p=dropout),
            nn.Linear(total_features, 128),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )

    def _load_b1_weights(self, checkpoint_path: str):
        """Loads weights from B1-tuned ResNet-50 checkpoint."""
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = ckpt.get("model_state", ckpt)

        # Extract only backbone keys
        backbone_state = {}
        for k, v in state.items():
            if k.startswith("backbone."):
                backbone_state[k[len("backbone."):]] = v

        missing, unexpected = self.backbone.load_state_dict(backbone_state, strict=False)
        print(f"  [B4DirectLSTM] Loaded B1 backbone from {checkpoint_path}")
        if missing:
            print(f"    Missing keys count: {len(missing)}")
        if unexpected:
            print(f"    Unexpected keys count: {len(unexpected)}")

    def extract_frame_features(self, x_frames: torch.Tensor) -> torch.Tensor:
        """
        Extracts 2048-d feature vectors from a batch of frames.
        x_frames: (N, 3, H, W)
        Returns : (N, 2048)
        """
        if self.freeze_backbone:
            with torch.no_grad():
                feat = self.backbone(x_frames)
        else:
            feat = self.backbone(x_frames)

        feat = feat.view(feat.size(0), -1)  # (N, 2048)
        return feat

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, T, 3, H, W) raw image frame tensor
            return_attention: if True, returns (logits, weights)

        Returns:
            logits: (B, num_classes)
        """
        B, T, C, H, W = x.shape

        # Flatten batch and temporal dimensions to pass through CNN backbone
        x_flat = x.view(B * T, C, H, W)
        feats_flat = self.extract_frame_features(x_flat)  # (B*T, 2048)
        feats = feats_flat.view(B, T, self.feature_dim)   # (B, T, 2048)

        # Temporal forward pass
        norm_feats = self.norm(feats)

        # Keyframe representation (central frame, index T//2)
        mid_idx = T // 2
        key_feat = norm_feats[:, mid_idx]
        key_emb = self.key_proj(key_feat)

        # Temporal encoding via BiLSTM
        dropped_feats = self.input_drop(norm_feats)
        out, _ = self.lstm(dropped_feats)  # (B, T, hidden_dim * 2)

        # Attention weights over frames
        scores = self.attn(out).squeeze(-1)           # (B, T)
        weights = F.softmax(scores, dim=-1)           # (B, T)
        context = torch.sum(out * weights.unsqueeze(-1), dim=1)  # (B, hidden_dim * 2)

        # Fusion & Classification Head
        combined = torch.cat([context, key_emb], dim=-1)  # (B, hidden_dim * 4)
        logits = self.head(combined)

        if return_attention:
            return logits, weights
        return logits

    def count_parameters(self) -> Tuple[int, int]:
        """Returns (trainable_params, total_params)."""
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return trainable, total


# ─── Quick smoke-test ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    b1_ckpt = "checkpoints/b1_resnet50_best.pth"
    model = B4DirectLSTM(
        num_classes=8,
        num_frames=10,
        hidden_dim=128,
        dropout=0.5,
        freeze_backbone=True,
        b1_checkpoint=b1_ckpt if os.path.exists(b1_ckpt) else None,
    ).to(device)

    trainable, total = model.count_parameters()
    print(f"Trainable params: {trainable:,} | Total params: {total:,}")

    # Forward pass test with dummy video batch: (B=2, T=10, C=3, H=224, W=224)
    dummy_video = torch.randn(2, 10, 3, 224, 224, device=device)
    logits, attn = model(dummy_video, return_attention=True)

    print(f"Logits shape : {logits.shape}")   # (2, 8)
    print(f"Attn shape   : {attn.shape}")     # (2, 10)
    print("Attn sums    :", attn.sum(dim=-1).tolist())

    print("\n✅ B4DirectLSTM smoke-test passed successfully!")
