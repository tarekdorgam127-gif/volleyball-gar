"""
Baseline B5 Training & Evaluation Script — scripts/train_b5.py

Hierarchical Temporal GAR Model:
Player-Level Temporal BiLSTM with Court-Aware Spatial Pooling.

Usage:
    /home/t-dorgam/ml-env/bin/python scripts/train_b5.py

Outputs:
    checkpoints/b5_player_lstm_best.pth
    outputs/figures/b5_confusion_matrix.png
    outputs/statistics/b5_results.json
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import List, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.b5_player_lstm import B5HierarchicalModel

CLASS_NAMES = [
    "r_set", "r_spike", "r-pass", "r_winpoint",
    "l_set",  "l-spike", "l-pass",  "l_winpoint",
]

CFG = {
    "num_classes"    : 8,
    "num_frames"     : 9,
    "in_dim"         : 2061,
    "lstm_hidden"    : 128,
    "dropout"        : 0.5,
    "batch_size"     : 32,
    "epochs"         : 30,
    "lr"             : 1e-3,
    "weight_decay"   : 1e-2,
    "label_smoothing": 0.1,
    "eta_min"        : 1e-6,
    "grad_clip"      : 1.0,
    "patience"       : 7,
    "seed"           : 42,

    # Paths
    "checkpoint_dir" : "checkpoints",
    "checkpoint_name": "b5_player_lstm_best.pth",
    "figures_dir"    : "outputs/figures",
    "stats_dir"      : "outputs/statistics",
}


def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class B5ClipDataset(Dataset):
    """
    Dataset wrapping extracted B5 tracklet features.
    """

    def __init__(self, pt_path: str):
        payload = torch.load(pt_path, map_location="cpu", weights_only=False)
        self.clips = payload["clips"]

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, idx: int):
        clip = self.clips[idx]
        feats = clip["features"].float()        # (K, 9, 2048)
        probs = clip["action_probs"].float()    # (K, 9, 9)
        boxes = clip["bboxes"].float()          # (K, 9, 4)
        cxs   = clip["key_cxs"].float()         # (K,)
        label = int(clip["label"])

        # L2-normalize visual features
        norm_feats = nn.functional.normalize(feats, p=2, dim=-1)

        # Concatenate: Visual (2048) + Action Probs (9) + Normalized Boxes (4) = 2061
        combined = torch.cat([norm_feats, probs, boxes], dim=-1)  # (K, 9, 2061)

        return combined, cxs, label, clip["clip_id"]


def collate_b5_clips(batch):
    """
    Collate variable number of players per clip.
    """
    batch_feats = [item[0] for item in batch]
    batch_cxs   = [item[1] for item in batch]
    labels      = torch.tensor([item[2] for item in batch], dtype=torch.long)
    clip_ids    = [item[3] for item in batch]
    return batch_feats, batch_cxs, labels, clip_ids


def compute_metrics(all_preds, all_labels, num_classes):
    """Computes comprehensive evaluation metrics."""
    precisions, recalls, f1s = [], [], []
    supports = []
    per_class = {}

    for c in range(num_classes):
        tp = int(((all_preds == c) & (all_labels == c)).sum())
        fp = int(((all_preds == c) & (all_labels != c)).sum())
        fn = int(((all_preds != c) & (all_labels == c)).sum())

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

        per_class[CLASS_NAMES[c]] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": tp + fn,
        }
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        supports.append(tp + fn)

    total = sum(supports)
    macro_prec = float(np.mean(precisions))
    macro_rec  = float(np.mean(recalls))
    macro_f1   = float(np.mean(f1s))

    weighted_prec = float(sum(p * s for p, s in zip(precisions, supports)) / total)
    weighted_rec  = float(sum(r * s for r, s in zip(recalls, supports)) / total)
    weighted_f1   = float(sum(f * s for f, s in zip(f1s, supports)) / total)

    return {
        "per_class": per_class,
        "macro_precision": round(macro_prec, 4),
        "macro_recall": round(macro_rec, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_precision": round(weighted_prec, 4),
        "weighted_recall": round(weighted_rec, 4),
        "weighted_f1": round(weighted_f1, 4),
    }


def plot_confusion_matrix(cm, save_path):
    """Renders high-res confusion matrix."""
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
    ax.set_title("Baseline B5 (Player Temporal LSTM + Court-Aware Pool) — Test Confusion Matrix",
                 fontsize=11, pad=14, fontweight="bold")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            color = "white" if val > cm.max() * 0.55 else "black"
            ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=9)

    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.04)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()


def main():
    set_seed(CFG["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 75)
    print("  Baseline B5 — Player Temporal LSTM with Court-Aware Spatial Pooling")
    print("=" * 75)
    print(f"  Device        : {device}")
    print(f"  Temporal span : {CFG['num_frames']} frames per player tracklet")
    print(f"  Input dim     : {CFG['in_dim']} (2048 visual + 9 action probs + 4 spatial)")
    print(f"  LSTM hidden   : {CFG['lstm_hidden']} (bidirectional -> {CFG['lstm_hidden'] * 2})")

    # Check that feature files exist
    feat_dir = PROJECT_ROOT / "data/features/b5"
    train_pt = feat_dir / "b5_train.pt"
    val_pt   = feat_dir / "b5_val.pt"
    test_pt  = feat_dir / "b5_test.pt"

    for p in [train_pt, val_pt, test_pt]:
        if not p.exists():
            raise FileNotFoundError(f"Feature file {p} does not exist. Run extract_b5_features.py first.")

    print("\n[1/3] Loading B5 datasets ...")
    train_ds = B5ClipDataset(str(train_pt))
    val_ds   = B5ClipDataset(str(val_pt))
    test_ds  = B5ClipDataset(str(test_pt))

    print(f"  Clips count -> Train: {len(train_ds):,} | Val: {len(val_ds):,} | Test: {len(test_ds):,}")

    train_loader = DataLoader(train_ds, batch_size=CFG["batch_size"], shuffle=True, collate_fn=collate_b5_clips)
    val_loader   = DataLoader(val_ds,   batch_size=CFG["batch_size"], shuffle=False, collate_fn=collate_b5_clips)
    test_loader  = DataLoader(test_ds,  batch_size=CFG["batch_size"], shuffle=False, collate_fn=collate_b5_clips)

    # 2. Instantiate Model
    model = B5HierarchicalModel(
        in_dim=CFG["in_dim"],
        lstm_hidden=CFG["lstm_hidden"],
        num_classes=CFG["num_classes"],
        dropout=CFG["dropout"],
    ).to(device)

    print(f"  Model parameters: {model.count_parameters():,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=CFG["label_smoothing"])
    optimizer = optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG["epochs"], eta_min=CFG["eta_min"])

    # 3. Training Loop
    print(f"\n[2/3] Training for {CFG['epochs']} epochs (patience={CFG['patience']}) ...")
    os.makedirs(CFG["checkpoint_dir"], exist_ok=True)
    checkpoint_path = os.path.join(CFG["checkpoint_dir"], CFG["checkpoint_name"])

    best_val_acc = 0.0
    best_epoch = 0
    best_state = None
    patience_counter = 0
    history = []

    print(f"{'Ep':>3} | {'Train Loss':>10} {'Train Acc':>9} | {'Val Loss':>9} {'Val Acc':>8} | {'Best Val':>8} | {'LR':>9}")
    print("-" * 65)

    for epoch in range(1, CFG["epochs"] + 1):
        # ── Train phase ──
        model.train()
        train_loss, train_corr, train_tot = 0.0, 0, 0

        for batch_feats, batch_cxs, by, _ in train_loader:
            batch_feats = [f.to(device, non_blocking=True) for f in batch_feats]
            batch_cxs   = [c.to(device, non_blocking=True) for c in batch_cxs]
            by          = by.to(device, non_blocking=True)

            optimizer.zero_grad()
            logits = model(batch_feats, batch_cxs)
            loss = criterion(logits, by)
            loss.backward()

            if CFG["grad_clip"] > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=CFG["grad_clip"])
            optimizer.step()

            train_loss += loss.item() * len(by)
            train_corr += (logits.argmax(dim=1) == by).sum().item()
            train_tot += len(by)

        train_loss /= train_tot
        train_acc = train_corr / train_tot
        scheduler.step()

        # ── Validation phase ──
        model.eval()
        val_loss, val_corr, val_tot = 0.0, 0, 0
        with torch.no_grad():
            for batch_feats, batch_cxs, by, _ in val_loader:
                batch_feats = [f.to(device, non_blocking=True) for f in batch_feats]
                batch_cxs   = [c.to(device, non_blocking=True) for c in batch_cxs]
                by          = by.to(device, non_blocking=True)

                logits = model(batch_feats, batch_cxs)
                loss = criterion(logits, by)
                val_loss += loss.item() * len(by)
                val_corr += (logits.argmax(dim=1) == by).sum().item()
                val_tot += len(by)

        val_loss /= val_tot
        val_acc = val_corr / val_tot
        current_lr = scheduler.get_last_lr()[0]

        history.append({
            "epoch"     : epoch,
            "train_loss": round(train_loss, 5),
            "train_acc" : round(train_acc, 5),
            "val_loss"  : round(val_loss, 5),
            "val_acc"   : round(val_acc, 5),
            "lr"        : current_lr,
        })

        improved = False
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            patience_counter = 0
            improved = True
            torch.save({
                "epoch"      : epoch,
                "val_acc"    : val_acc,
                "model_state": best_state,
                "cfg"        : CFG,
            }, checkpoint_path)
        else:
            patience_counter += 1

        star = " ★" if improved else ""
        print(f"{epoch:>3} | {train_loss:>10.4f} {train_acc*100:>8.2f}% | "
              f"{val_loss:>9.4f} {val_acc*100:>7.2f}% | {best_val_acc*100:>7.2f}%{star} | {current_lr:>9.2e}")

        if patience_counter >= CFG["patience"]:
            print(f"\n  ⚠️ Early stopping triggered at epoch {epoch} (no improvement for {CFG['patience']} epochs)")
            break

    print(f"\n  Training finished! Best checkpoint saved to {checkpoint_path}")
    print(f"  Best Val Accuracy: {best_val_acc * 100:.2f}% (Epoch {best_epoch})")

    # 4. Test Set Evaluation
    print(f"\n[3/3] Evaluating best checkpoint on Test Set ...")
    model.load_state_dict(best_state)
    model.to(device).eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch_feats, batch_cxs, by, _ in test_loader:
            batch_feats = [f.to(device, non_blocking=True) for f in batch_feats]
            batch_cxs   = [c.to(device, non_blocking=True) for c in batch_cxs]
            preds = model(batch_feats, batch_cxs).argmax(dim=1).cpu()
            all_preds.extend(preds.tolist())
            all_labels.extend(by.tolist())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    test_acc   = (all_preds == all_labels).mean()

    # Confusion matrix
    cm = np.zeros((CFG["num_classes"], CFG["num_classes"]), dtype=int)
    for t, p in zip(all_labels, all_preds):
        cm[t][p] += 1

    metrics = compute_metrics(all_preds, all_labels, CFG["num_classes"])

    print(f"\n{'='*75}")
    print(f"  ★ Baseline B5 (Player Temporal LSTM) Final Test Accuracy : {test_acc * 100:.2f}%")
    print(f"  - Baseline B1 (Single Scene ResNet-50)                   : 79.81%")
    print(f"  - Baseline B3 (Player Crops + Court-Aware Pool)          : 83.47%")
    print(f"  - Baseline B4 (Scene Temporal LSTM)                      : 82.65%")
    print(f"  Delta vs B1: {((test_acc - 0.7981) * 100):+.2f}% | Delta vs B3: {((test_acc - 0.8347) * 100):+.2f}% | Delta vs B4: {((test_acc - 0.8265) * 100):+.2f}%")
    print(f"{'='*75}")

    print(f"\n  Macro F1: {metrics['macro_f1']:.4f} | Weighted F1: {metrics['weighted_f1']:.4f}")
    print(f"\n  Per-Activity Test Breakdown:")
    print(f"  {'Class':<12} {'Precision':>9} {'Recall':>8} {'F1':>8} {'Support':>8}")
    print(f"  {'-'*48}")
    for act in CLASS_NAMES:
        m = metrics["per_class"][act]
        print(f"  {act:<12} {m['precision']:>9.4f} {m['recall']:>8.4f} {m['f1']:>8.4f} {m['support']:>8}")

    cm_path = os.path.join(CFG["figures_dir"], "b5_confusion_matrix.png")
    plot_confusion_matrix(cm, cm_path)
    print(f"\n  Confusion matrix saved → {cm_path}")

    # Save structured results JSON
    os.makedirs(CFG["stats_dir"], exist_ok=True)
    results = {
        "baseline"          : "B5",
        "model"             : "Player Temporal LSTM with Court-Aware Spatial Pooling",
        "description"       : "Temporal modeling on player crops tracklets (T=9 frames) with Court-Aware Left/Right split pooling",
        "num_frames"        : CFG["num_frames"],
        "best_epoch"        : best_epoch,
        "best_val_acc"      : round(float(best_val_acc), 4),
        "test_acc"          : round(float(test_acc), 4),
        "b1_test_acc"       : 0.7981,
        "b3_test_acc"       : 0.8347,
        "b4_test_acc"       : 0.8265,
        "delta_vs_b1"       : round(float(test_acc) - 0.7981, 4),
        "delta_vs_b3"       : round(float(test_acc) - 0.8347, 4),
        "delta_vs_b4"       : round(float(test_acc) - 0.8265, 4),
        "metrics"           : metrics,
        "confusion_matrix"  : cm.tolist(),
        "history"           : history,
        "cfg"               : CFG,
    }

    results_path = os.path.join(CFG["stats_dir"], "b5_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Structured results saved → {results_path}")
    print("\n✅ Baseline B5 complete!")


if __name__ == "__main__":
    main()
