"""
B1 Training Script — scripts/train_b1.py

Fine-tunes ResNet-50 on 8-class Group Activity Recognition (scene-level).
Logs train/val metrics each epoch, saves best checkpoint, evaluates on test set.

Usage:
    /home/t-dorgam/ml-env/bin/python scripts/train_b1.py

Outputs:
    checkpoints/b1_resnet50_best.pth    ← best val-accuracy checkpoint
    outputs/figures/b1_confusion_matrix.png
    outputs/statistics/b1_results.json
"""

import os
import sys
import json
import time

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# ── local imports ─────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data.b1_dataset   import build_dataloader
from src.models.b1_classifier import B1Classifier


# ─── Hyperparameters ──────────────────────────────────────────────────────────
CFG = {
    # Data
    "ann_root"     : "data/annotations",
    "num_classes"  : 8,

    # Training
    "epochs"       : 30,
    "batch_size"   : 32,
    "num_workers"  : 4,

    # Optimiser — two-group LR: lower LR for pretrained backbone, higher for new head
    "lr_backbone"  : 1e-4,
    "lr_head"      : 5e-4,
    "weight_decay" : 1e-4,

    # Scheduler — ReduceLROnPlateau (halves LR if val accuracy stalls)
    "lr_patience"  : 4,
    "lr_factor"    : 0.5,
    "lr_min"       : 1e-6,

    # Regularisation
    "dropout"      : 0.5,

    # Outputs
    "checkpoint_dir"  : "checkpoints",
    "checkpoint_name" : "b1_resnet50_best.pth",
    "figures_dir"     : "outputs/figures",
    "stats_dir"       : "outputs/statistics",
}

CLASS_NAMES = [
    "r_set", "r_spike", "r-pass", "r_winpoint",
    "l_set",  "l-spike", "l-pass",  "l_winpoint",
]


# ─── Helpers ──────────────────────────────────────────────────────────────────
def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == labels).float().mean().item()


def run_epoch(model, loader, criterion, optimizer, device, training: bool):
    model.train() if training else model.eval()

    total_loss = 0.0
    total_acc  = 0.0
    n_batches  = 0

    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for imgs, labels in loader:
            imgs   = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(imgs)
            loss   = criterion(logits, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item()
            total_acc  += accuracy(logits, labels)
            n_batches  += 1

    return total_loss / n_batches, total_acc / n_batches


def evaluate_test(model, loader, device):
    """Full evaluation: per-class accuracy + confusion matrix."""
    model.eval()
    all_preds  = []
    all_labels = []

    with torch.no_grad():
        for imgs, labels in loader:
            imgs   = imgs.to(device, non_blocking=True)
            preds  = model(imgs).argmax(dim=1).cpu()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    top1_acc   = (all_preds == all_labels).mean()

    # Confusion matrix (rows = true, cols = predicted)
    n = CFG["num_classes"]
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(all_labels, all_preds):
        cm[t][p] += 1

    return top1_acc, cm


def plot_confusion_matrix(cm: np.ndarray, save_path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 8), dpi=180)
    im = ax.imshow(cm, cmap="Blues")

    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=35, ha="right", fontsize=10)
    ax.set_yticklabels(CLASS_NAMES, fontsize=10)
    ax.set_xlabel("Predicted", fontsize=12, labelpad=10)
    ax.set_ylabel("True",      fontsize=12, labelpad=10)
    ax.set_title("B1 (ResNet-50 Scene Classifier) — Test Confusion Matrix",
                 fontsize=12, pad=14, fontweight="bold")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val   = cm[i, j]
            color = "white" if val > cm.max() * 0.55 else "black"
            ax.text(j, i, str(val), ha="center", va="center",
                    color=color, fontsize=9)

    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.04)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"  Confusion matrix saved → {save_path}")


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 58)
    print("  Baseline B1 — ResNet-50 Scene-Level Group Activity")
    print("=" * 58)
    print(f"  Device : {device}")
    if device.type == "cuda":
        print(f"  GPU    : {torch.cuda.get_device_name(0)}")
    print()

    os.makedirs(CFG["checkpoint_dir"], exist_ok=True)
    os.makedirs(CFG["figures_dir"],    exist_ok=True)
    os.makedirs(CFG["stats_dir"],      exist_ok=True)

    # ── Data ────────────────────────────────────────────────────────────────
    ann = CFG["ann_root"]
    train_loader = build_dataloader(f"{ann}/b1_train.json", "train",
                                    CFG["batch_size"], CFG["num_workers"])
    val_loader   = build_dataloader(f"{ann}/b1_val.json",   "val",
                                    CFG["batch_size"], CFG["num_workers"])
    test_loader  = build_dataloader(f"{ann}/b1_test.json",  "test",
                                    CFG["batch_size"], CFG["num_workers"])

    print(f"  Train batches : {len(train_loader)}  "
          f"({len(train_loader.dataset)} clips)")
    print(f"  Val   batches : {len(val_loader)}  "
          f"({len(val_loader.dataset)} clips)")
    print(f"  Test  batches : {len(test_loader)}  "
          f"({len(test_loader.dataset)} clips)\n")

    # ── Model ───────────────────────────────────────────────────────────────
    model = B1Classifier(
        num_classes=CFG["num_classes"],
        pretrained=True,
        dropout=CFG["dropout"],
    ).to(device)
    print(f"  Trainable params: {model.count_parameters():,}\n")

    # ── Loss ────────────────────────────────────────────────────────────────
    # Standard CE — no class weighting needed (distribution is already balanced
    # for the 8 Group Activities, as confirmed in EDA)
    criterion = nn.CrossEntropyLoss()

    # ── Optimiser — two learning-rate groups ─────────────────────────────
    # Lower LR for the pretrained backbone, higher LR for the new head
    optimizer = optim.AdamW([
        {"params": model.backbone.parameters(), "lr": CFG["lr_backbone"]},
        {"params": model.head.parameters(),     "lr": CFG["lr_head"]},
    ], weight_decay=CFG["weight_decay"])

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",           # we maximise val accuracy
        patience=CFG["lr_patience"],
        factor=CFG["lr_factor"],
        min_lr=CFG["lr_min"],
    )

    # ── Training loop ───────────────────────────────────────────────────────
    best_val_acc   = 0.0
    best_epoch     = 0
    history        = []
    checkpoint_path = os.path.join(CFG["checkpoint_dir"], CFG["checkpoint_name"])

    print(f"{'Ep':>3} | {'Train Loss':>10} {'Train Acc':>9} | "
          f"{'Val Loss':>9} {'Val Acc':>8} | {'LR (head)':>10} | {'Time':>6}")
    print("-" * 72)

    for epoch in range(1, CFG["epochs"] + 1):
        t0 = time.time()

        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer, device, training=True)
        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, optimizer, device, training=False)

        scheduler.step(val_acc)

        current_lr = optimizer.param_groups[1]["lr"]   # head LR
        elapsed    = time.time() - t0

        print(f"{epoch:>3} | {train_loss:>10.4f} {train_acc:>8.4f} | "
              f"{val_loss:>9.4f} {val_acc:>7.4f} | "
              f"{current_lr:>10.1e} | {elapsed:>5.1f}s")

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "train_acc" : round(train_acc,  5),
            "val_loss"  : round(val_loss,   5),
            "val_acc"   : round(val_acc,    5),
            "lr_head"   : current_lr,
        })

        # Save best checkpoint
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch   = epoch
            torch.save({
                "epoch"     : epoch,
                "val_acc"   : val_acc,
                "model_state": model.state_dict(),
                "cfg"       : CFG,
            }, checkpoint_path)
            print(f"    New best val acc = {val_acc:.4f} — checkpoint saved")

    print(f"\n  Training complete. Best val acc: {best_val_acc:.4f} at epoch {best_epoch}")

    # ── Test evaluation (load best checkpoint) ───────────────────────────────
    print("\n  Loading best checkpoint for Test evaluation ...")
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])

    test_acc, cm = evaluate_test(model, test_loader, device)
    print(f"\n  ★ B1 Test Accuracy : {test_acc * 100:.2f}%")

    # Per-class accuracy from diagonal of CM
    print("\n  Per-class accuracy:")
    for i, cls in enumerate(CLASS_NAMES):
        row_total = cm[i].sum()
        cls_acc   = cm[i, i] / row_total if row_total > 0 else 0.0
        print(f"    [{i}] {cls:<12} : {cls_acc * 100:>6.2f}%  ({cm[i,i]}/{row_total})")

    # ── Save confusion matrix figure ─────────────────────────────────────────
    cm_path = os.path.join(CFG["figures_dir"], "b1_confusion_matrix.png")
    plot_confusion_matrix(cm, cm_path)

    # ── Save JSON results ────────────────────────────────────────────────────
    results = {
        "baseline"      : "B1",
        "model"         : "ResNet-50 fine-tuned (scene-level)",
        "best_val_acc"  : round(best_val_acc, 5),
        "best_epoch"    : best_epoch,
        "test_acc"      : round(float(test_acc), 5),
        "confusion_matrix": cm.tolist(),
        "history"       : history,
        "cfg"           : CFG,
    }
    results_path = os.path.join(CFG["stats_dir"], "b1_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Results saved → {results_path}")
    print("\n B1 complete!")


if __name__ == "__main__":
    main()
