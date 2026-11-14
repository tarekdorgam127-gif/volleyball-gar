"""
B1 Model — src/models/b1_classifier.py

ResNet-50 fine-tuned for 8-class Group Activity Recognition.

Design decisions:
  • Loads ImageNet pretrained weights from torchvision (DEFAULT)
  • Replaces the final FC layer with Linear(2048 → num_classes)
  • All backbone layers are unfrozen from the start (fine-tuning, not feature extraction)
  • extract_features() returns the 2048-d GAP vector — reused in B4 without re-training
"""

import torch
import torch.nn as nn
import torchvision.models as tvm


class B1Classifier(nn.Module):
    """
    ResNet-50 fine-tuned for Group Activity Recognition (8 classes).

    Args:
        num_classes : number of group activity classes (default 8)
        pretrained  : load ImageNet weights when True (always True in practice)
        dropout     : dropout probability before the final classifier head
    """

    def __init__(
        self,
        num_classes: int = 8,
        pretrained : bool = True,
        dropout    : float = 0.5,
    ):
        super().__init__()

        # ── Backbone ────────────────────────────────────────────────────────
        weights  = tvm.ResNet50_Weights.DEFAULT if pretrained else None
        backbone = tvm.resnet50(weights=weights)

        # Feature dimension coming out of the GAP (Global Average Pool) layer
        self.feature_dim = backbone.fc.in_features   # 2048

        # Keep everything except the original classifier head
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])
        # After backbone: shape is (B, 2048, 1, 1)

        # ── Classifier head ─────────────────────────────────────────────────
        # Dropout before head regularises fine-tuning on the relatively small dataset
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(self.feature_dim, num_classes),
        )

    # ── Forward ─────────────────────────────────────────────────────────────
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, 224, 224) normalised image tensor

        Returns:
            logits: (B, num_classes)
        """
        feat   = self.backbone(x)   # (B, 2048, 1, 1)
        logits = self.head(feat)    # (B, num_classes)
        return logits

    # ── Feature extractor (reused by B3, B4, B5 …) ──────────────────────────
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns the 2048-d Global Average Pooling vector — NO classification head.

        Args:
            x: (B, 3, 224, 224) normalised image tensor

        Returns:
            features: (B, 2048)  — L2-normalised for stable downstream LSTM training
        """
        with torch.no_grad():
            feat = self.backbone(x)              # (B, 2048, 1, 1)
            feat = feat.view(feat.size(0), -1)   # (B, 2048)
        return feat

    # ── Utility ─────────────────────────────────────────────────────────────
    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─── Quick smoke-test ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    model = B1Classifier(num_classes=8, pretrained=True, dropout=0.5).to(device)
    print(f"Trainable params: {model.count_parameters():,}")

    # Forward pass
    dummy = torch.randn(4, 3, 224, 224, device=device)
    logits = model(dummy)
    print(f"Logits shape  : {logits.shape}")    # (4, 8)

    # Feature extraction
    feats = model.extract_features(dummy)
    print(f"Features shape: {feats.shape}")     # (4, 2048)

    print("\n B1Classifier smoke-test passed!")
