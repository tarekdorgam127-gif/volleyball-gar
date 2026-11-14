"""
B3 Person Action Classifier — src/models/b3_person_classifier.py

ResNet-50 classifier for 9 atomic player actions (Part A of Baseline B3).
Also exposes `extract_features()` for Part B (Max-Pooling player representations).
"""

import torch
import torch.nn as nn
import torchvision.models as tvm


class B3PersonClassifier(nn.Module):
    """
    ResNet-50 classifier for individual player actions.
    Input: (B, 3, 224, 224) cropped player image
    Output: (B, 9) logits for atomic actions
    """

    def __init__(self, num_actions: int = 9, pretrained: bool = True, dropout: float = 0.5):
        super().__init__()

        weights = tvm.ResNet50_Weights.DEFAULT if pretrained else None
        backbone = tvm.resnet50(weights=weights)

        self.feature_dim = backbone.fc.in_features  # 2048
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])  # Output: (B, 2048, 1, 1)

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(self.feature_dim, num_actions)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        logits = self.head(feat)
        return logits

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extracts 2048-dim Global Average Pooled features.
        Used in B3 Part B and B5/B7/B8.
        """
        feat = self.backbone(x)
        return feat.view(feat.size(0), -1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = B3PersonClassifier(num_actions=9, pretrained=True)
    dummy = torch.randn(4, 3, 224, 224)
    out = model(dummy)
    feats = model.extract_features(dummy)
    print("B3PersonClassifier smoke-test:")
    print(f"  Trainable params: {model.count_parameters():,}")
    print(f"  Logits shape    : {out.shape}")
    print(f"  Features shape  : {feats.shape}")
    print("✅ Smoke test passed!")
