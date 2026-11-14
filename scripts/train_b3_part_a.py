"""
Train B3 Part A — scripts/train_b3_part_a.py

Fine-tunes ResNet-50 on the 9 individual player actions (player crops).
Uses smoothed class weights to handle the severe 68.7% standing imbalance.
Uses Mixed Precision (AMP) and batch size 32 to fit comfortably in 6GB GPU (Peak VRAM ~1.5GB).
Saves the best checkpoint to: checkpoints/b3_person_action_best.pth
"""

import os
import sys
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data.b3_crop_dataset import build_crop_dataloader
from src.models.b3_person_classifier import B3PersonClassifier

ACTIONS_ORDER = [
    "standing", "moving", "waiting", "blocking", "digging",
    "setting", "falling", "spiking", "jumping"
]

CFG = {
    "num_actions": 9,
    "epochs": 15,
    "batch_size": 32,
    "num_workers": 4,
    "lr_backbone": 1e-4,
    "lr_head": 5e-4,
    "weight_decay": 1e-4,
    "lr_patience": 2,
    "lr_factor": 0.5,
    "lr_min": 1e-6,
    "dropout": 0.5,
    "checkpoint_dir": "checkpoints",
    "checkpoint_name": "b3_person_action_best.pth",
    "figures_dir": "outputs/figures",
    "stats_dir": "outputs/statistics"
}


def accuracy(logits, labels):
    preds = logits.argmax(dim=1)
    return (preds == labels).float().mean().item()


def run_epoch(model, loader, criterion, optimizer, scaler, device, training=True):
    model.train() if training else model.eval()
    total_loss = 0.0
    total_acc = 0.0
    n_batches = 0

    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for imgs, labels in loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if training:
                optimizer.zero_grad()
                with torch.amp.autocast("cuda"):
                    logits = model(imgs)
                    loss = criterion(logits, labels)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                with torch.amp.autocast("cuda"):
                    logits = model(imgs)
                    loss = criterion(logits, labels)

            total_loss += loss.item()
            total_acc += accuracy(logits, labels)
            n_batches += 1

    return total_loss / n_batches, total_acc / n_batches


def evaluate_test(model, loader, device):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device, non_blocking=True)
            with torch.amp.autocast("cuda"):
                logits = model(imgs)
            preds = logits.argmax(dim=1).cpu()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    acc = (all_preds == all_labels).mean()

    n = CFG["num_actions"]
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(all_labels, all_preds):
        cm[t][p] += 1

    recalls = [cm[i, i] / cm[i].sum() if cm[i].sum() > 0 else 0.0 for i in range(n)]
    bal_acc = float(np.mean(recalls))

    return acc, bal_acc, cm


def plot_confusion_matrix(cm, save_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 8), dpi=180)
    im = ax.imshow(cm, cmap="Greens")

    ax.set_xticks(range(len(ACTIONS_ORDER)))
    ax.set_yticks(range(len(ACTIONS_ORDER)))
    ax.set_xticklabels(ACTIONS_ORDER, rotation=35, ha="right", fontsize=10)
    ax.set_yticklabels(ACTIONS_ORDER, fontsize=10)
    ax.set_xlabel("Predicted Action", fontsize=12, labelpad=10)
    ax.set_ylabel("True Action", fontsize=12, labelpad=10)
    ax.set_title("B3 Part A (Person Action Classifier) — Test Confusion Matrix",
                 fontsize=12, pad=14, fontweight="bold")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            color = "white" if val > cm.max() * 0.55 else "black"
            ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=8.5)

    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.04)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"  Confusion matrix saved → {save_path}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 65)
    print("  Baseline B3 (Part A) — Training Person Action Classifier (ResNet-50) ")
    print("=" * 65)
    print(f"  Device : {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    os.makedirs(CFG["checkpoint_dir"], exist_ok=True)
    os.makedirs(CFG["figures_dir"], exist_ok=True)
    os.makedirs(CFG["stats_dir"], exist_ok=True)

    # 1. Load weights
    with open("data/annotations/action_mapping.json", "r") as f:
        mapping_data = json.load(f)
    weights_list = mapping_data["class_weights"]["smooth_inverse_sqrt"]
    weights_tensor = torch.tensor(weights_list, dtype=torch.float32).to(device)

    print("\n  Class weights applied to CrossEntropyLoss:")
    for idx, act in enumerate(ACTIONS_ORDER):
        print(f"    [{idx}] {act:<10}: weight = {weights_list[idx]:.2f}")

    # 2. DataLoaders
    train_loader = build_crop_dataloader("data/annotations/b3_crops_cached_train.json", "train",
                                         CFG["batch_size"], CFG["num_workers"])
    val_loader   = build_crop_dataloader("data/annotations/b3_crops_cached_val.json", "val",
                                         CFG["batch_size"], CFG["num_workers"])
    test_loader  = build_crop_dataloader("data/annotations/b3_crops_cached_test.json", "test",
                                         CFG["batch_size"], CFG["num_workers"])

    print(f"\n  Train crops : {len(train_loader.dataset):,} ({len(train_loader)} batches)")
    print(f"  Val crops   : {len(val_loader.dataset):,} ({len(val_loader)} batches)")
    print(f"  Test crops  : {len(test_loader.dataset):,} ({len(test_loader)} batches)\n")

    # 3. Model & Loss & Optimizer
    model = B3PersonClassifier(num_actions=CFG["num_actions"], pretrained=True, dropout=CFG["dropout"]).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights_tensor)

    optimizer = optim.AdamW([
        {"params": model.backbone.parameters(), "lr": CFG["lr_backbone"]},
        {"params": model.head.parameters(),     "lr": CFG["lr_head"]}
    ], weight_decay=CFG["weight_decay"])

    scaler = torch.amp.GradScaler("cuda")

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=CFG["lr_patience"], factor=CFG["lr_factor"], min_lr=CFG["lr_min"]
    )

    # 4. Training Loop
    best_val_acc = 0.0
    best_epoch = 0
    history = []
    checkpoint_path = os.path.join(CFG["checkpoint_dir"], CFG["checkpoint_name"])

    print(f"{'Ep':>3} | {'Train Loss':>10} {'Train Acc':>9} | {'Val Loss':>9} {'Val Acc':>8} | {'LR (head)':>10} | {'Time':>6}")
    print("-" * 72)

    for epoch in range(1, CFG["epochs"] + 1):
        t0 = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, scaler, device, training=True)
        val_loss, val_acc     = run_epoch(model, val_loader, criterion, optimizer, scaler, device, training=False)

        scheduler.step(val_acc)
        head_lr = optimizer.param_groups[1]["lr"]
        elapsed = time.time() - t0

        print(f"{epoch:>3} | {train_loss:>10.4f} {train_acc:>8.4f} | {val_loss:>9.4f} {val_acc:>7.4f} | {head_lr:>10.1e} | {elapsed:>5.1f}s")

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
            "lr_head": head_lr
        })

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "val_acc": val_acc,
                "model_state": model.state_dict(),
                "cfg": CFG
            }, checkpoint_path)
            print(f"     ✅ New best val acc = {val_acc:.4f} — checkpoint saved")

    print(f"\n  Training complete. Best val acc = {best_val_acc:.4f} at epoch {best_epoch}")

    # 5. Test Evaluation
    print("\n  Evaluating best checkpoint on Test set ...")
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])

    test_acc, test_bal_acc, cm = evaluate_test(model, test_loader, device)
    print(f"\n  ★ Test Overall Accuracy  : {test_acc * 100:.2f}%")
    print(f"  ★ Test Balanced Accuracy : {test_bal_acc * 100:.2f}%")

    print("\n  Per-Action Test Accuracy:")
    for idx, act in enumerate(ACTIONS_ORDER):
        row_sum = cm[idx].sum()
        corr = cm[idx, idx]
        rec = corr / row_sum * 100 if row_sum > 0 else 0.0
        print(f"    [{idx}] {act:<10}: {rec:>6.2f}% ({corr:>4}/{row_sum:>4})")

    cm_path = os.path.join(CFG["figures_dir"], "b3_action_confusion_matrix.png")
    plot_confusion_matrix(cm, cm_path)

    results = {
        "baseline": "B3_Part_A",
        "description": "Person Action Classifier (ResNet-50) over 9 atomic actions",
        "best_val_acc": round(best_val_acc, 4),
        "best_epoch": best_epoch,
        "test_acc": round(float(test_acc), 4),
        "test_balanced_acc": round(float(test_bal_acc), 4),
        "confusion_matrix": cm.tolist(),
        "history": history
    }
    with open(os.path.join(CFG["stats_dir"], "b3_part_a_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("\n✅ Baseline B3 (Part A) successfully finished!")


if __name__ == "__main__":
    main()
