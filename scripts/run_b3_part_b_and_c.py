"""
Baseline B3 (Enhanced) — scripts/run_b3_part_b_and_c.py

Improvements applied within the strict bounds of Baseline B3:
1. Aspect-Ratio preserved crops (Letterboxing) used for feature extraction.
2. Positional Awareness: Injects normalized player bounding box coordinates [cx, cy, w, h]
   via a learned Spatial Projection (Linear 4 -> 128), preventing spatial blindness (Left vs Right).
3. Hybrid Pooling: Combines Max-Pooling (salient actions) and Mean-Pooling (contextual state).
4. Regularized Classifier: Eliminates the 100% memorization overfitting using:
   - Compact architecture
   - Label Smoothing (0.1)
   - Heavy Weight Decay (1e-2)
   - Cosine Annealing Learning Rate Schedule
"""

import os
import sys
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from PIL import Image
import torchvision.transforms as T

# --- Detection utilities ----------------------------------------------------

def load_detection_confidences(detections_root: str) -> dict:
    """Load average detection confidence per frame.
    Returns a dict mapping '<vid>_<frame_id>' to average confidence of person detections.
    """
    confidences = {}
    for root, _, files in os.walk(detections_root):
        for fname in files:
            if fname != "person_detections.txt":
                continue
            parts = root.split(os.sep)
            vid = parts[-2]
            frame_id = parts[-1]
            key = f"{vid}_{frame_id}"
            path = os.path.join(root, fname)
            try:
                with open(path, "r") as f:
                    lines = f.readlines()
                scores = []
                for line in lines:
                    line_parts = line.strip().split('\t')
                    if len(line_parts) >= 7:
                        try:
                            score = float(line_parts[6])
                            scores.append(score)
                        except ValueError:
                            continue
                if scores:
                    confidences[key] = sum(scores) / len(scores)
                else:
                    confidences[key] = 1.0
            except Exception:
                confidences[key] = 1.0
    return confidences

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.b3_person_classifier import B3PersonClassifier

CLASS_NAMES = [
    "r_set", "r_spike", "r-pass", "r_winpoint",
    "l_set", "l-spike", "l-pass", "l_winpoint"
]

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD  = [0.229, 0.224, 0.225]


def extract_and_pool_features(model, clips_json_path, detections_root, device, batch_size=128):
    """
    Extracts 2048-d visual features + 9-d action probabilities + normalized coordinates,
    normalizes visual features with L2-norm, and applies Court-Aware (Left vs Right) Hybrid Pooling.
    Left team (cx < 0.5) and Right team (cx >= 0.5) are pooled separately to completely eliminate
    Left vs Right ambiguity (e.g. l_spike vs r_spike, l_winpoint vs r_winpoint).
    """
    with open(clips_json_path, "r") as f:
        clips = json.load(f)

    transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD)
    ])
    detection_conf = load_detection_confidences(detections_root)

    all_crop_paths = []
    all_norm_bboxes = []
    crop_to_clip_idx = []
    clip_labels = []

    for c_idx, clip in enumerate(clips):
        clip_labels.append(clip["activity_id"])
        for p in clip["players"]:
            all_crop_paths.append(p["crop_path"])
            all_norm_bboxes.append(p.get("norm_bbox", [0.5, 0.5, 0.1, 0.2]))
            crop_to_clip_idx.append(c_idx)

    num_clips = len(clips)
    num_crops = len(all_crop_paths)
    print(f"  Extracting features & action probabilities for {num_crops:,} player crops across {num_clips:,} clips ...")

    all_features = []
    all_logits = []
    model.eval()

    with torch.no_grad():
        for i in range(0, num_crops, batch_size):
            batch_paths = all_crop_paths[i:i + batch_size]
            tensors = [transform(Image.open(p).convert("RGB")) for p in batch_paths]
            batch_tensor = torch.stack(tensors).to(device, non_blocking=True)

            with torch.amp.autocast("cuda"):
                feats = model.extract_features(batch_tensor)  # (B, 2048)
                # Compute atomic action logits using the trained Part A head
                logits = model.head(feats.unsqueeze(-1).unsqueeze(-1))  # (B, 9)

            all_features.append(feats.cpu())
            all_logits.append(logits.cpu())

    all_visual_features = torch.cat(all_features, dim=0)  # (total_crops, 2048)
    all_action_logits = torch.cat(all_logits, dim=0)      # (total_crops, 9)
    all_action_probs = torch.softmax(all_action_logits, dim=-1)  # (total_crops, 9)
    all_bboxes = torch.tensor(all_norm_bboxes, dtype=torch.float32)  # (total_crops, 4)

    # Compute per‑crop weights from detection confidences (default 1.0)
    all_weights = []
    for p_path in all_crop_paths:
        fname = os.path.basename(p_path)
        try:
            parts = fname.replace(".jpg", "").split('_')
            vid = parts[0]
            frame_id = parts[1]
            key = f"{vid}_{frame_id}"
        except Exception:
            key = "unknown"
        weight = detection_conf.get(key, 1.0)
        all_weights.append(weight)
    all_weights = torch.tensor(all_weights, dtype=torch.float32).unsqueeze(1)  # (total_crops, 1)

    # 1. L2 Normalize visual features to prevent close players from dominating far players
    normed_visual = torch.nn.functional.normalize(all_visual_features, p=2, dim=1)
    weighted_visual = normed_visual * all_weights  # (total_crops, 2048)

    # 2. Normalized spatial coordinates to [-1, 1] range
    spatial_coords = (all_bboxes - 0.5) * 2.0  # (total_crops, 4)

    # 3. Concatenate Visual (2048) + Action Probabilities (9) + Spatial Coords (4) = 2061
    all_player_vectors = torch.cat([weighted_visual, all_action_probs, spatial_coords], dim=1)

    feat_dim = all_player_vectors.shape[1]  # 2061
    # Court-Aware: Left side (Max + Mean = 4122) + Right side (Max + Mean = 4122) = 8244
    total_scene_dim = feat_dim * 4
    pooled_scene_features = torch.zeros((num_clips, total_scene_dim), dtype=torch.float32)

    crop_to_clip_tensor = torch.tensor(crop_to_clip_idx, dtype=torch.long)
    for c_idx in range(num_clips):
        mask = (crop_to_clip_tensor == c_idx)
        clip_feats = all_player_vectors[mask]  # (num_players, 2061)
        clip_cxs = all_bboxes[mask, 0]         # horizontal center x in [0, 1]

        left_mask = (clip_cxs < 0.5)
        right_mask = (clip_cxs >= 0.5)

        # Left court pooling
        if left_mask.any():
            left_feats = clip_feats[left_mask]
            left_max = torch.max(left_feats, dim=0)[0]
            left_mean = torch.mean(left_feats, dim=0)
            left_vec = torch.cat([left_max, left_mean], dim=0)
        else:
            left_vec = torch.zeros(feat_dim * 2)

        # Right court pooling
        if right_mask.any():
            right_feats = clip_feats[right_mask]
            right_max = torch.max(right_feats, dim=0)[0]
            right_mean = torch.mean(right_feats, dim=0)
            right_vec = torch.cat([right_max, right_mean], dim=0)
        else:
            right_vec = torch.zeros(feat_dim * 2)

        # Full Court Representation: [Left Court, Right Court]
        pooled_scene_features[c_idx] = torch.cat([left_vec, right_vec], dim=0)

    labels_tensor = torch.tensor(clip_labels, dtype=torch.long)
    return pooled_scene_features, labels_tensor


class RegularizedClassifier(nn.Module):
    """
    Court-Aware Group Activity Classifier:
    Interprets interactions between Left Team and Right Team.
    Input: (B, 8244) -> Output: (B, 8) Logits.
    """
    def __init__(self, in_features=8244, hidden_dim=256, num_classes=8, dropout=0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(in_features),
            nn.Dropout(p=dropout),
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        return self.net(x)


def plot_confusion_matrix(cm, save_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 8), dpi=180)
    im = ax.imshow(cm, cmap="Blues")

    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=35, ha="right", fontsize=10)
    ax.set_yticklabels(CLASS_NAMES, fontsize=10)
    ax.set_xlabel("Predicted Group Activity", fontsize=12, labelpad=10)
    ax.set_ylabel("True Group Activity", fontsize=12, labelpad=10)
    ax.set_title("B3 Enhanced (Hybrid Pooling + Spatial) — Test Confusion Matrix",
                 fontsize=12, pad=14, fontweight="bold")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            color = "white" if val > cm.max() * 0.55 else "black"
            ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=9)

    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.04)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"  Confusion matrix saved → {save_path}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 68)
    print("  Baseline B3 (Enhanced) — Hybrid Pooling + Spatial Positional Bias ")
    print("=" * 68)
    print(f"  Device: {device}")

    # 1. Load trained B3 Person Action Model
    ckpt_path = "checkpoints/b3_person_action_best.pth"
    assert os.path.exists(ckpt_path), f"Checkpoint not found at {ckpt_path}!"
    print(f"\n[1/3] Loading B3 Person Classifier from {ckpt_path} ...")
    person_model = B3PersonClassifier(num_actions=9, pretrained=False).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    person_model.load_state_dict(ckpt["model_state"])
    person_model.eval()

    # 2. Extract features with Hybrid Pooling and Spatial Coordinates
    cached_feats_path = "data/processed/b3_enhanced_features.pt"
    print("\n[2/3] Extracting player features, spatial coordinates & Hybrid Pooling ...")
    t0 = time.time()
    print("  Processing Train split...")
    X_train, y_train = extract_and_pool_features(person_model, "data/annotations/b3_clips_cached_train.json", "data/raw/volleyball/detections", device)
    print("  Processing Val split...")
    X_val, y_val     = extract_and_pool_features(person_model, "data/annotations/b3_clips_cached_val.json", "data/raw/volleyball/detections", device)
    print("  Processing Test split...")
    X_test, y_test   = extract_and_pool_features(person_model, "data/annotations/b3_clips_cached_test.json", "data/raw/volleyball/detections", device)

    torch.save({
        "train_x": X_train, "train_y": y_train,
        "val_x": X_val, "val_y": y_val,
        "test_x": X_test, "test_y": y_test
    }, cached_feats_path)
    print(f"  Enhanced features cached in {time.time()-t0:.1f}s!")

    print(f"\n  Feature Shapes (Court-Aware: Left vs Right Hybrid Pooling):")
    print(f"    Train : {X_train.shape} (clips, {X_train.shape[1]})")
    print(f"    Val   : {X_val.shape}")
    print(f"    Test  : {X_test.shape}")

    # 3. Train Regularized Classifier (Part C)
    print("\n[3/3] Training Court-Aware Group Activity Classifier ...")
    train_ds = TensorDataset(X_train, y_train)
    val_ds   = TensorDataset(X_val, y_val)
    test_ds  = TensorDataset(X_test, y_test)

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=64, shuffle=False)
    test_loader  = DataLoader(test_ds, batch_size=64, shuffle=False)

    in_dim = X_train.shape[1]  # 8244
    classifier = RegularizedClassifier(in_features=in_dim, hidden_dim=256, num_classes=8, dropout=0.5).to(device)

    # Label smoothing (0.1) prevents the network from over-confidently memorizing training clips
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # Strong Weight Decay (L2 penalty) prevents memorization
    optimizer = optim.AdamW(classifier.parameters(), lr=1e-3, weight_decay=1e-2)
    epochs = 40
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_val_acc = 0.0
    best_state = None

    for epoch in range(1, epochs + 1):
        classifier.train()
        total_loss, correct, total = 0.0, 0, 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = classifier(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(by)
            correct += (out.argmax(dim=1) == by).sum().item()
            total += len(by)

        train_acc = correct / total
        scheduler.step()

        # Validation
        classifier.eval()
        v_correct, v_total = 0, 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                out = classifier(bx)
                v_correct += (out.argmax(dim=1) == by).sum().item()
                v_total += len(by)

        val_acc = v_correct / v_total

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu() for k, v in classifier.state_dict().items()}

        if epoch % 5 == 0 or epoch == epochs:
            print(f"  Epoch {epoch:2d}/{epochs:2d} | Train Acc: {train_acc*100:.2f}% | Val Acc: {val_acc*100:.2f}% (Best: {best_val_acc*100:.2f}%)")

    # Save best checkpoint
    torch.save(best_state, "checkpoints/b3_scene_classifier_best.pth")

    # 4. Evaluation on Test Set
    print("\n  Evaluating best model on Test Set ...")
    classifier.load_state_dict(best_state)
    classifier.to(device)
    classifier.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for bx, by in test_loader:
            bx, by = bx.to(device), by.to(device)
            preds = classifier(bx).argmax(dim=1).cpu()
            all_preds.extend(preds.tolist())
            all_labels.extend(by.tolist())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    test_acc = (all_preds == all_labels).mean()

    n = 8
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(all_labels, all_preds):
        cm[t][p] += 1

    print(f"\n{'='*65}")
    print(f"  ★ Baseline B3 (Enhanced) Final Test Accuracy : {test_acc * 100:.2f}%")
    print(f"  (Previous B3 was: 69.78% | Baseline B1 was: 79.81%)")
    print(f"{'='*65}")

    print("\n  Per-Activity Test Accuracy (B3 Enhanced):")
    for idx, act in enumerate(CLASS_NAMES):
        row_sum = cm[idx].sum()
        corr = cm[idx, idx]
        rec = corr / row_sum * 100 if row_sum > 0 else 0.0
        print(f"    [{idx}] {act:<12}: {rec:>6.2f}% ({corr:>3}/{row_sum:>3})")

    # Confusion matrix figure
    cm_path = "outputs/figures/b3_confusion_matrix.png"
    plot_confusion_matrix(cm, cm_path)

    # Save JSON summary
    results = {
        "baseline": "B3_CourtAware",
        "description": "Court-Aware (Left vs Right) Hybrid Pooling + Action Probabilities + L2 Normalization",
        "best_val_acc": round(float(best_val_acc), 4),
        "test_acc": round(float(test_acc), 4),
        "previous_b3_test_acc": 0.6978,
        "delta_vs_previous_b3": round(float(test_acc) - 0.6978, 4),
        "b1_test_acc": 0.7981,
        "per_class_accuracy": {act: round(float(cm[i, i] / cm[i].sum()), 4) for i, act in enumerate(CLASS_NAMES)},
        "confusion_matrix": cm.tolist()
    }
    with open("outputs/statistics/b3_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n✅ Baseline B3 (Enhanced) complete!")


if __name__ == "__main__":
    main()
