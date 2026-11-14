"""
Baseline B4 (Implementation #2) Training & Evaluation Script
scripts/train_b4_direct.py

Temporal Model with Direct End-to-End Image-to-Class Architecture.
Extends B1 ResNet-50 directly with an LSTM layer and classification head,
eliminating the need for explicit offline feature extraction.

Usage:
    /home/t-dorgam/ml-env/bin/python scripts/train_b4_direct.py

Outputs:
    checkpoints/b4_direct_lstm_best.pth
    outputs/figures/b4_direct_confusion_matrix.png
    outputs/statistics/b4_direct_results.json
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.b4_direct_lstm import B4DirectLSTM
from src.data.b4_direct_dataset import (
    B4DirectDataset,
    collate_video_clips,
    get_direct_transforms,
    CLASS_NAMES,
)


# ── Configuration ────────────────────────────────────────────────────────────
CFG = {
    "num_classes"    : 8,
    "num_frames"     : 10,
    "hidden_dim"     : 128,
    "dropout"        : 0.5,
    "freeze_backbone": True,
    "b1_checkpoint"  : "checkpoints/b1_resnet50_best.pth",

    # Training
    "epochs"         : 15,
    "batch_size"     : 8,
    "grad_accum"     : 2,       # Effective batch size = 16
    "lr"             : 1e-3,
    "weight_decay"   : 0.02,
    "label_smoothing": 0.1,
    "eta_min"        : 1e-6,
    "grad_clip"      : 1.0,
    "patience"       : 5,
    "num_workers"    : 4,
    "seed"           : 42,

    # Paths
    "checkpoint_dir" : "checkpoints",
    "checkpoint_name": "b4_direct_lstm_best.pth",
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
    """Renders and saves high-resolution confusion matrix."""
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
    ax.set_title("Baseline B4 (Implementation #2: Direct LSTM) — Test Confusion Matrix",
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=CFG["epochs"])
    parser.add_argument("--batch-size", type=int, default=CFG["batch_size"])
    parser.add_argument("--workers", type=int, default=CFG["num_workers"])
    args = parser.parse_args()

    CFG["epochs"] = args.epochs
    CFG["batch_size"] = args.batch_size
    CFG["num_workers"] = args.workers

    set_seed(CFG["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 75)
    print("  Baseline B4 — Implementation #2: Direct Unified Network")
    print("  Direct Raw Video Frames -> ResNet-50 -> Temporal LSTM -> 8 Activities")
    print("  (No explicit offline feature extraction needed)")
    print("=" * 75)
    print(f"  Device           : {device}")
    print(f"  Temporal frames  : {CFG['num_frames']} frames per clip")
    print(f"  Backbone         : ResNet-50 (frozen={CFG['freeze_backbone']})")
    print(f"  Hidden dim       : {CFG['hidden_dim']} (bidirectional -> {CFG['hidden_dim'] * 2})")
    print(f"  Batch size       : {CFG['batch_size']} (grad accum: {CFG['grad_accum']} -> eff: {CFG['batch_size'] * CFG['grad_accum']})")
    print(f"  Workers          : {CFG['num_workers']}")

    # ── 1. Create Datasets and DataLoaders ────────────────────────────────────
    print(f"\n[1/3] Setting up Direct Video Clip DataLoaders ...")
    train_ds = B4DirectDataset(
        annotation_path=str(PROJECT_ROOT / "data/annotations/b1_train.json"),
        project_root=str(PROJECT_ROOT),
        num_frames=CFG["num_frames"],
        transform=get_direct_transforms(is_train=True),
    )
    val_ds = B4DirectDataset(
        annotation_path=str(PROJECT_ROOT / "data/annotations/b1_val.json"),
        project_root=str(PROJECT_ROOT),
        num_frames=CFG["num_frames"],
        transform=get_direct_transforms(is_train=False),
    )
    test_ds = B4DirectDataset(
        annotation_path=str(PROJECT_ROOT / "data/annotations/b1_test.json"),
        project_root=str(PROJECT_ROOT),
        num_frames=CFG["num_frames"],
        transform=get_direct_transforms(is_train=False),
    )

    print(f"  Clips count -> Train: {len(train_ds):,} | Val: {len(val_ds):,} | Test: {len(test_ds):,}")

    train_loader = DataLoader(
        train_ds,
        batch_size=CFG["batch_size"],
        shuffle=True,
        num_workers=CFG["num_workers"],
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_video_clips,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=CFG["batch_size"],
        shuffle=False,
        num_workers=CFG["num_workers"],
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_video_clips,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=CFG["batch_size"],
        shuffle=False,
        num_workers=CFG["num_workers"],
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_video_clips,
    )

    # ── 2. Instantiate Direct Model ──────────────────────────────────────────
    b1_ckpt_path = str(PROJECT_ROOT / CFG["b1_checkpoint"])
    model = B4DirectLSTM(
        num_classes=CFG["num_classes"],
        num_frames=CFG["num_frames"],
        hidden_dim=CFG["hidden_dim"],
        dropout=CFG["dropout"],
        freeze_backbone=CFG["freeze_backbone"],
        b1_checkpoint=b1_ckpt_path if os.path.exists(b1_ckpt_path) else None,
    ).to(device)

    trainable_p, total_p = model.count_parameters()
    print(f"  Model parameters : Trainable={trainable_p:,} | Total={total_p:,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=CFG["label_smoothing"])
    optimizer = optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=CFG["lr"],
        weight_decay=CFG["weight_decay"],
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG["epochs"], eta_min=CFG["eta_min"])
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == "cuda"))

    # ── 3. Training Loop ─────────────────────────────────────────────────────
    print(f"\n[2/3] Training Direct Model for up to {CFG['epochs']} epochs (patience={CFG['patience']}) ...")
    os.makedirs(CFG["checkpoint_dir"], exist_ok=True)
    checkpoint_path = os.path.join(CFG["checkpoint_dir"], CFG["checkpoint_name"])

    best_val_acc = 0.0
    best_epoch = 0
    best_state = None
    patience_counter = 0
    history = []

    print(f"{'Ep':>3} | {'Train Loss':>10} {'Train Acc':>9} | {'Val Loss':>9} {'Val Acc':>8} | {'Best Val':>8} | {'Time':>6} | {'LR':>9}")
    print("-" * 75)

    for epoch in range(1, CFG["epochs"] + 1):
        t0 = time.time()
        # ── Train phase ──
        model.train()
        # Ensure backbone stays in eval mode when frozen to keep BN stats deterministic
        if CFG["freeze_backbone"]:
            model.backbone.eval()

        train_loss, train_corr, train_tot = 0.0, 0, 0
        optimizer.zero_grad()

        for step, (bx, by, _) in enumerate(train_loader):
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)

            with torch.amp.autocast('cuda', enabled=(device.type == "cuda")):
                logits = model(bx)
                loss = criterion(logits, by)
                loss_scaled = loss / CFG["grad_accum"]

            scaler.scale(loss_scaled).backward()

            if (step + 1) % CFG["grad_accum"] == 0 or (step + 1) == len(train_loader):
                if CFG["grad_clip"] > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad],
                        max_norm=CFG["grad_clip"],
                    )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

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
            for bx, by, _ in val_loader:
                bx = bx.to(device, non_blocking=True)
                by = by.to(device, non_blocking=True)
                with torch.amp.autocast('cuda', enabled=(device.type == "cuda")):
                    logits = model(bx)
                    loss = criterion(logits, by)
                val_loss += loss.item() * len(by)
                val_corr += (logits.argmax(dim=1) == by).sum().item()
                val_tot += len(by)

        val_loss /= val_tot
        val_acc = val_corr / val_tot
        ep_time = time.time() - t0
        current_lr = scheduler.get_last_lr()[0]

        history.append({
            "epoch"     : epoch,
            "train_loss": round(train_loss, 5),
            "train_acc" : round(train_acc, 5),
            "val_loss"  : round(val_loss, 5),
            "val_acc"   : round(val_acc, 5),
            "time_sec"  : round(ep_time, 1),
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
              f"{val_loss:>9.4f} {val_acc*100:>7.2f}% | {best_val_acc*100:>7.2f}%{star} | {ep_time:>5.1f}s | {current_lr:>9.2e}")

        if patience_counter >= CFG["patience"]:
            print(f"\n  ⚠️ Early stopping triggered at epoch {epoch} (no improvement for {CFG['patience']} epochs)")
            break

    stopped_epoch = epoch
    print(f"\n  Training finished! Best checkpoint saved to {checkpoint_path}")
    print(f"  Best Val Accuracy: {best_val_acc * 100:.2f}% (Epoch {best_epoch})")

    # ── 4. Test Set Evaluation ───────────────────────────────────────────────
    print(f"\n[3/3] Evaluating best checkpoint on Test Set ...")
    model.load_state_dict(best_state)
    model.to(device).eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for bx, by, _ in test_loader:
            bx = bx.to(device, non_blocking=True)
            with torch.amp.autocast('cuda', enabled=(device.type == "cuda")):
                preds = model(bx).argmax(dim=1).cpu()
            all_preds.extend(preds.tolist())
            all_labels.extend(by.tolist())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    test_acc   = (all_preds == all_labels).mean()

    # Confusion matrix
    cm = np.zeros((CFG["num_classes"], CFG["num_classes"]), dtype=int)
    for t, p in zip(all_labels, all_preds):
        cm[t][p] += 1

    # Comprehensive metrics
    metrics = compute_metrics(all_preds, all_labels, CFG["num_classes"])

    print(f"\n{'='*75}")
    print(f"  ★ Baseline B4 (Implementation #2: Direct LSTM) Final Test Accuracy : {test_acc * 100:.2f}%")
    print(f"  - Baseline B1 (Single Scene ResNet-50)              : 79.81%")
    print(f"  - Baseline B3 (Player Crops + Court-Aware Pool)     : 83.47%")
    print(f"  - Baseline B4 Impl #1 (Offline Features + LSTM)    : 82.27%")
    print(f"  Delta vs B1: {((test_acc - 0.7981) * 100):+.2f}% | Delta vs B4 Impl #1: {((test_acc - 0.8227) * 100):+.2f}%")
    print(f"{'='*75}")

    print(f"\n  Macro F1: {metrics['macro_f1']:.4f} | Weighted F1: {metrics['weighted_f1']:.4f}")
    print(f"\n  Per-Activity Test Breakdown:")
    print(f"  {'Class':<12} {'Precision':>9} {'Recall':>8} {'F1':>8} {'Support':>8}")
    print(f"  {'-'*48}")
    for act in CLASS_NAMES:
        m = metrics["per_class"][act]
        print(f"  {act:<12} {m['precision']:>9.4f} {m['recall']:>8.4f} {m['f1']:>8.4f} {m['support']:>8}")

    # Save confusion matrix figure
    cm_path = os.path.join(CFG["figures_dir"], "b4_direct_confusion_matrix.png")
    plot_confusion_matrix(cm, cm_path)
    print(f"\n  Confusion matrix saved → {cm_path}")

    # Save structured results JSON
    os.makedirs(CFG["stats_dir"], exist_ok=True)
    results = {
        "baseline"           : "B4",
        "implementation"     : "Implementation #2 (Direct Unified Network)",
        "model"              : "Direct End-to-End Scene LSTM (ResNet-50 + BiLSTM + Attention)",
        "description"        : "Raw video frames directly fed through ResNet-50 backbone into temporal BiLSTM without offline feature extraction",
        "num_frames"         : CFG["num_frames"],
        "freeze_backbone"    : CFG["freeze_backbone"],
        "trainable_params"   : trainable_p,
        "total_params"       : total_p,
        "best_epoch"         : best_epoch,
        "stopped_epoch"      : stopped_epoch,
        "best_val_acc"       : round(float(best_val_acc), 4),
        "test_acc"           : round(float(test_acc), 4),
        "b1_test_acc"        : 0.7981,
        "b3_test_acc"        : 0.8347,
        "b4_impl1_test_acc"  : 0.8227,
        "delta_vs_b1"        : round(float(test_acc) - 0.7981, 4),
        "delta_vs_b4_impl1"  : round(float(test_acc) - 0.8227, 4),
        "metrics"            : metrics,
        "confusion_matrix"   : cm.tolist(),
        "history"            : history,
        "cfg"                : CFG,
    }

    results_path = os.path.join(CFG["stats_dir"], "b4_direct_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Structured results saved → {results_path}")
    print("\n✅ Baseline B4 (Implementation #2) complete!")


if __name__ == "__main__":
    main()
