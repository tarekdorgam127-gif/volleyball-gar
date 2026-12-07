"""Smoke tests for volleyball-gar models and repository artifacts."""

import json
from pathlib import Path
import torch

from src.models.b1_classifier import B1Classifier
from src.models.b3_person_classifier import B3PersonClassifier
from src.models.b4_scene_lstm import B4SceneLSTM
from src.models.b5_player_lstm import B5HierarchicalModel
from src.models.b7_hierarchical_lstm import B7HierarchicalModel
from src.models.b8_team_hierarchical_lstm import B8TeamHierarchicalModel


def test_b8_forward_smoke():
    model = B8TeamHierarchicalModel(in_dim=2061, person_hidden=128, scene_hidden=128, num_classes=8, dropout=0.5)
    model.eval()
    batch_feats = [torch.randn(12, 16, 2061), torch.randn(10, 16, 2061)]
    batch_cxs = [torch.linspace(0.1, 0.9, 12), torch.linspace(0.1, 0.9, 10)]
    with torch.no_grad():
        logits = model(batch_feats, batch_cxs)
    assert logits.shape == (2, 8)
    assert torch.isfinite(logits).all()


def test_b7_forward_smoke():
    model = B7HierarchicalModel(in_dim=2061, person_hidden=128, scene_hidden=128, num_classes=8, dropout=0.5)
    model.eval()
    batch_feats = [torch.randn(12, 16, 2061), torch.randn(12, 16, 2061)]
    with torch.no_grad():
        logits = model(batch_feats)
    assert logits.shape == (2, 8)
    assert torch.isfinite(logits).all()


def test_model_imports_smoke():
    for cls in (B1Classifier, B3PersonClassifier, B4SceneLSTM, B5HierarchicalModel):
        assert cls is not None


def test_saved_statistics_json():
    root = Path(__file__).resolve().parents[1]
    b8 = json.loads((root / "outputs/statistics/b8_results.json").read_text())
    assert b8["baseline"] == "B8"
    assert b8["test_acc"] == 0.9073
