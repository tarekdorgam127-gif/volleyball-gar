"""
Baseline B4 Training & Evaluation Script — scripts/train_b4.py

Temporal Model with Image Features (Scene-Level LSTM).
Trains B4SceneLSTM on ResNet-50 feature sequences extracted by scripts/extract_b4_features.py.

Usage:
    /home/t-dorgam/ml-env/bin/python scripts/train_b4.py

Outputs:
    checkpoints/b4_scene_lstm_best.pth    ← best val-accuracy checkpoint
    outputs/figures/b4_confusion_matrix.png
    outputs/statistics/b4_results.json
"""

import os
import sys
import json
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np

# ── Project root setup ───────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.b4_scene_lstm import B4SceneLSTM


# ── Configuration ────────────────────────────────────────────────────────────
CFG = {
    # Data paths
    "features_dir"   : "data/features/b4",
    "num_classes"    : 8,
    "num_frames"     : 10,
    "feature_dim"    : 2048,

    # Architecture
    "hidden_dim"     : 256,
    "dropout"        : 0.4,

    # Training hyperparameters
    "epochs"         : 40,
    "batch_size"     : 64,
    "lr"             : 1e-3,
    "weight_decay"   : 1e-2,
    "label_smoothing": 0.1,
    "eta_min"        : 1e-6,
    "grad_clip"      : 1.0,
    "seed"           : 42,

    # Output paths
    "checkpoint_dir" : "checkpoints",
    "checkpoint_name": "b4_scene_lstm_best.pth",
    "figures_dir"    : "outputs/figures",
    "stats_dir"      : "outputs/statistics",
}

CLASS_NAMES = [
    "r_set", "r_spike", "r-pass", "r_winpoint",
    "l_set",  "l-spike", "l-pass",  "l_winpoint",
]


def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_b4_data(features_dir: str):
    """
    Loads pre-extracted float16 features and converts to float32 tensors.
    """
    splits = {}
    for split in ["train", "val", "test"]:
        path = os.path.join(features_dir, f"b4_{split}.pt")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing feature file: {path}. Run extract_b4_features.py first.")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        splits[split] = {
            "features": payload["features"].float(),  # [N, 10, 2048]
            "labels": payload["labels"].long(),       # [N]
            "clip_ids": payload["clip_ids"],
        }
    return splits


def plot_confusion_matrix(cm: np.ndarray, save_path: str):
    """
    Renders and saves a high-resolution confusion matrix for B4.
    """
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
    ax.set_title("Baseline B4 (Scene-Level LSTM) — Test Confusion Matrix",
                 fontsize=12, pad=14, fontweight="bold")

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
    print(f"  Confusion matrix saved → {save_path}")


def main():
    set_seed(CFG["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 70)
    print("  Baseline B4 — Temporal Scene-Level LSTM (Scene Frame Sequence)")
    print("=" * 70)
    print(f"  Device           : {device}")
    print(f"  Temporal frames  : {CFG['num_frames']} frames per clip")
    print(f"  Feature dim      : {CFG['feature_dim']}")
    print(f"  Hidden dim       : {CFG['hidden_dim']} (bidirectional -> {CFG['hidden_dim'] * 2})")

    # ── 1. Load cached features ──────────────────────────────────────────────
    print(f"\n[1/3] Loading B4 features from {CFG['features_dir']} ...")
    t0 = time.time()
    splits = load_b4_data(CFG["features_dir"])

    train_x, train_y = splits["train"]["features"], splits["train"]["labels"]
    val_x,   val_y   = splits["val"]["features"],   splits["val"]["labels"]
    test_x,  test_y  = splits["test"]["features"],  splits["test"]["labels"]

    print(f"  Features loaded in {time.time() - t0:.2f}s:")
    print(f"    Train : {tuple(train_x.shape)} ({len(train_y):,} clips)")
    print(f"    Val   : {tuple(val_x.shape)} ({len(val_y):,} clips)")
    print(f"    Test  : {tuple(test_x.shape)} ({len(test_y):,} clips)")

    train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=CFG["batch_size"], shuffle=True)
    val_loader   = DataLoader(TensorDataset(val_x,   val_y),   batch_size=CFG["batch_size"], shuffle=False)
    test_loader  = DataLoader(TensorDataset(test_x,  test_y),  batch_size=CFG["batch_size"], shuffle=False)

    # ── 2. Instantiate Model, Loss & Optimizer ───────────────────────────────
    model = B4SceneLSTM(
        in_dim=CFG["feature_dim"],
        hidden_dim=CFG["hidden_dim"],
        num_classes=CFG["num_classes"],
        dropout=CFG["dropout"],
    ).to(device)

    print(f"\n  Model parameters : {model.count_parameters():,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=CFG["label_smoothing"])
    optimizer = optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG["epochs"], eta_min=CFG["eta_min"])

    # ── 3. Training Loop ─────────────────────────────────────────────────────
    print(f"\n[2/3] Training B4 Scene-Level LSTM for {CFG['epochs']} epochs ...")
    os.makedirs(CFG["checkpoint_dir"], exist_ok=True)
    checkpoint_path = os.path.join(CFG["checkpoint_dir"], CFG["checkpoint_name"])

    best_val_acc = 0.0
    best_epoch = 0
    best_state = None
    history = []

    print(f"{'Ep':>3} | {'Train Loss':>10} {'Train Acc':>9} | {'Val Loss':>9} {'Val Acc':>8} | {'Best Val':>8} | {'LR':>9}")
    print("-" * 68)

    for epoch in range(1, CFG["epochs"] + 1):
        # ── Train phase ──
        model.train()
        train_loss, train_corr, train_tot = 0.0, 0, 0
        for bx, by in train_loader:
            bx, by = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(bx)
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
            for bx, by in val_loader:
                bx, by = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
                logits = model(bx)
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

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            torch.save({
                "epoch"      : epoch,
                "val_acc"    : val_acc,
                "model_state": best_state,
                "cfg"        : CFG,
            }, checkpoint_path)

        if epoch % 5 == 0 or epoch == CFG["epochs"] or epoch == best_epoch:
            star = " ★" if epoch == best_epoch else ""
            print(f"{epoch:>3} | {train_loss:>10.4f} {train_acc*100:>8.2f}% | "
                  f"{val_loss:>9.4f} {val_acc*100:>7.2f}% | {best_val_acc*100:>7.2f}%{star} | {current_lr:>9.2e}")

    print(f"\n  Training finished! Best checkpoint saved to {checkpoint_path}")
    print(f"  Best Val Accuracy: {best_val_acc * 100:.2f}% (Epoch {best_epoch})")

    # ── 4. Test Set Evaluation ───────────────────────────────────────────────
    print(f"\n[3/3] Evaluating best model checkpoint on Test Set ...")
    model.load_state_dict(best_state)
    model.to(device).eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for bx, by in test_loader:
            bx = bx.to(device, non_blocking=True)
            preds = model(bx).argmax(dim=1).cpu()
            all_preds.extend(preds.tolist())
            all_labels.extend(by.tolist())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    test_acc   = (all_preds == all_labels).mean()

    cm = np.zeros((CFG["num_classes"], CFG["num_classes"]), dtype=int)
    for t, p in zip(all_labels, all_preds):
        cm[t][p] += 1

    print(f"\n{'='*70}")
    print(f"  ★ Baseline B4 (Scene LSTM) Final Test Accuracy : {test_acc * 100:.2f}%")
    print(f"  (Baseline B1: 79.81%  |  Baseline B3: 83.47%)")
    print(f"  Delta vs B1: {((test_acc - 0.79806) * 100):+.2f}%")
    print(f"{'='*70}")

    print("\n  Per-Activity Test Accuracy (B4):")
    per_class_dict = {}
    for idx, act in enumerate(CLASS_NAMES):
        row_sum = cm[idx].sum()
        corr    = cm[idx, idx]
        rec     = corr / row_sum * 100 if row_sum > 0 else 0.0
        per_class_dict[act] = round(float(corr / row_sum), 4)
        print(f"    [{idx}] {act:<12}: {rec:>6.2f}%  ({corr:>3}/{row_sum:>3})")

    # Save confusion matrix figure
    cm_path = os.path.join(CFG["figures_dir"], "b4_confusion_matrix.png")
    plot_confusion_matrix(cm, cm_path)

    # Save structured results JSON
    os.makedirs(CFG["stats_dir"], exist_ok=True)
    results = {
        "baseline"          : "B4",
        "model"             : "Temporal Scene-Level LSTM (BiLSTM + Temporal Attention)",
        "description"       : "10-frame temporal model over B1 ResNet-50 features with temporal attention & residual keyframe conditioning",
        "num_frames"        : CFG["num_frames"],
        "best_epoch"        : best_epoch,
        "best_val_acc"      : round(float(best_val_acc), 4),
        "test_acc"          : round(float(test_acc), 4),
        "b1_test_acc"       : 0.7981,
        "b3_test_acc"       : 0.8347,
        "delta_vs_b1"       : round(float(test_acc) - 0.7981, 4),
        "delta_vs_b3"       : round(float(test_acc) - 0.8347, 4),
        "per_class_accuracy": per_class_dict,
        "confusion_matrix"  : cm.tolist(),
        "history"           : history,
        "cfg"               : CFG,
    }

    results_path = os.path.join(CFG["stats_dir"], "b4_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Results saved → {results_path}")

    print("\n✅ Baseline B4 complete!")


if __name__ == "__main__":
    main()
