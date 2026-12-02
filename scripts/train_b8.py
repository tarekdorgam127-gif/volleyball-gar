"""
Baseline B8 Training & Evaluation Script — scripts/train_b8.py

Team-Wise Hierarchical Deep Temporal Model (inspired by Ibrahim et al., CVPR 2016).
Combines Person-Level BiLSTM + Team-Wise (Court-Aware) Pooling per frame + Scene-Level BiLSTM.

Usage:
    python scripts/train_b8.py

Outputs:
    checkpoints/b8_team_hierarchical_lstm_best.pth
    outputs/figures/b8_confusion_matrix.png
    outputs/statistics/b8_results.json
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
from torch.utils.data import Dataset, DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.b8_team_hierarchical_lstm import B8TeamHierarchicalModel

CLASS_NAMES = [
    "r_set", "r_spike", "r-pass", "r_winpoint",
    "l_set",  "l-spike", "l-pass",  "l_winpoint",
]

CFG = {
    "num_classes"    : 8,
    "num_frames"     : 16,
    "in_dim"         : 2061,
    "person_hidden"  : 128,
    "scene_hidden"   : 128,
    "dropout"        : 0.5,
    "batch_size"     : 32,
    "epochs"         : 30,
    "lr"             : 1e-3,
    "weight_decay"   : 1e-2,
    "label_smoothing": 0.1,
    "eta_min"        : 1e-6,
    "grad_clip"      : 1.0,
    "patience"       : 10,
    "seed"           : 42,

    # Paths
    "checkpoint_dir" : "checkpoints",
    "checkpoint_name": "b8_team_hierarchical_lstm_best.pth",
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


class B8ClipDataset(Dataset):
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

        # Concatenate: Visual (2048) + Action Probs (9) + Boxes (4) = 2061
        combined = torch.cat([norm_feats, probs, boxes], dim=-1)  # (K, 9, 2061)
        return combined, cxs, label, clip["clip_id"]


def collate_b8_clips(batch):
    batch_feats = [item[0] for item in batch]
    batch_cxs   = [item[1] for item in batch]
    labels      = torch.tensor([item[2] for item in batch], dtype=torch.long)
    clip_ids    = [item[3] for item in batch]
    return batch_feats, batch_cxs, labels, clip_ids


def compute_metrics(all_preds, all_labels, num_classes):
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
    ax.set_title("Baseline B8 (Team-Wise Hierarchical Model) — Test Confusion Matrix",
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
    parser = argparse.ArgumentParser(description="Baseline B8 Training & Evaluation")
    parser.add_argument("--eval_only", action="store_true", help="Evaluate existing checkpoint on test set without training")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint")
    args = parser.parse_args()

    set_seed(CFG["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 75)
    print(f"  Baseline B8 — Team-Wise Hierarchical Deep Temporal Model ({'Evaluation Only' if args.eval_only else 'Training'})")
    print("  (Person BiLSTM + Court-Aware Team-wise Pooling per Frame + Scene BiLSTM)")
    print("=" * 75)
    print(f"  Device        : {device}")
    print(f"  Temporal span : {CFG['num_frames']} frames per tracklet")
    print(f"  Person hidden : {CFG['person_hidden']} | Scene hidden: {CFG['scene_hidden']}")

    feat_dir = PROJECT_ROOT / "data/features/b5"
    train_pt = feat_dir / "b5_train.pt"
    val_pt   = feat_dir / "b5_val.pt"
    test_pt  = feat_dir / "b5_test.pt"

    print("\n[1/3] Loading datasets ...")
    test_ds  = B8ClipDataset(str(test_pt))
    test_loader  = DataLoader(test_ds,  batch_size=CFG["batch_size"], shuffle=False, collate_fn=collate_b8_clips)

    model = B8TeamHierarchicalModel(
        in_dim=CFG["in_dim"],
        person_hidden=CFG["person_hidden"],
        scene_hidden=CFG["scene_hidden"],
        num_classes=CFG["num_classes"],
        dropout=CFG["dropout"],
    ).to(device)

    checkpoint_path = args.checkpoint or os.path.join(CFG["checkpoint_dir"], CFG["checkpoint_name"])
    best_val_acc = 0.0
    best_epoch = 0
    best_state = None
    history = []

    if args.eval_only:
        print(f"\n[2/3] Skipping training (--eval_only specified). Loading checkpoint:")
        print(f"  → {checkpoint_path}")
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if isinstance(ckpt, dict):
            best_state = ckpt.get("model_state", ckpt)
            best_val_acc = ckpt.get("val_acc")
            best_epoch = ckpt.get("epoch")
        else:
            best_state = ckpt
            best_val_acc = None
            best_epoch = None

        if best_val_acc is None or best_epoch is None:
            results_json = os.path.join(CFG["stats_dir"], "b8_results.json")
            if os.path.exists(results_json):
                with open(results_json) as f_res:
                    res_data = json.load(f_res)
                    if best_val_acc is None:
                        best_val_acc = res_data.get("best_val_acc")
                    if best_epoch is None:
                        best_epoch = res_data.get("best_epoch")

        if best_val_acc is None or best_epoch is None:
            raise ValueError(
                f"Missing 'val_acc' or 'epoch' in both checkpoint ({checkpoint_path}) "
                f"and results JSON ({os.path.join(CFG['stats_dir'], 'b8_results.json')})."
            )

        print(f"  Loaded model from epoch {best_epoch} with Val Acc: {best_val_acc*100:.2f}%")
    else:
        train_ds = B8ClipDataset(str(train_pt))
        val_ds   = B8ClipDataset(str(val_pt))
        print(f"  Clips count -> Train: {len(train_ds):,} | Val: {len(val_ds):,} | Test: {len(test_ds):,}")

        train_loader = DataLoader(train_ds, batch_size=CFG["batch_size"], shuffle=True, collate_fn=collate_b8_clips)
        val_loader   = DataLoader(val_ds,   batch_size=CFG["batch_size"], shuffle=False, collate_fn=collate_b8_clips)

        print(f"  Trainable parameters: {model.count_parameters():,}")

        criterion = nn.CrossEntropyLoss(label_smoothing=CFG["label_smoothing"])
        optimizer = optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG["epochs"], eta_min=CFG["eta_min"])

        print(f"\n[2/3] Training for {CFG['epochs']} epochs (patience={CFG['patience']}) ...")
        os.makedirs(CFG["checkpoint_dir"], exist_ok=True)

        patience_counter = 0

        print(f"{'Ep':>3} | {'Train Loss':>10} {'Train Acc':>9} | {'Val Loss':>9} {'Val Acc':>8} | {'Best Val':>8} | {'LR':>9}")
        print("-" * 65)

        for epoch in range(1, CFG["epochs"] + 1):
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

    # 3. Test Evaluation
    print(f"\n[3/3] Evaluating on Test Set ...")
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

    cm = np.zeros((CFG["num_classes"], CFG["num_classes"]), dtype=int)
    for t, p in zip(all_labels, all_preds):
        cm[t][p] += 1

    metrics = compute_metrics(all_preds, all_labels, CFG["num_classes"])

    # Load b7 results dynamically if available
    b7_results_path = os.path.join(CFG["stats_dir"], "b7_results.json")
    b7_test_acc = 0.8945
    if os.path.exists(b7_results_path):
        try:
            with open(b7_results_path) as f_b7:
                b7_data = json.load(f_b7)
                b7_test_acc = float(b7_data.get("test_acc", 0.8945))
        except Exception:
            pass

    delta_b7 = round(float(test_acc) - b7_test_acc, 4)

    print(f"\n{'='*75}")
    print(f"  ★ Baseline B8 (Team-Wise Hierarchical Model) Final Test Accuracy : {test_acc * 100:.2f}%")
    print(f"  - Baseline B1 (Single Scene ResNet-50)                           : 79.81%")
    print(f"  - Baseline B3 (Player Crops + Court-Aware Pool)                  : 83.47%")
    print(f"  - Baseline B4 (Scene Temporal LSTM)                              : 82.65%")
    print(f"  - Baseline B5 (Player Temporal LSTM)                             : 84.82%")
    print(f"  - Baseline B7 (Global Hierarchical LSTM)                         : {b7_test_acc * 100:.2f}%")
    print(f"  Delta vs B1: {((test_acc - 0.7981) * 100):+.2f}% | Delta vs B7: {(delta_b7 * 100):+.2f}%")
    print(f"{'='*75}")

    print(f"\n  Macro F1: {metrics['macro_f1']:.4f} | Weighted F1: {metrics['weighted_f1']:.4f}")
    print(f"\n  Per-Activity Test Breakdown:")
    print(f"  {'Class':<12} {'Precision':>9} {'Recall':>8} {'F1':>8} {'Support':>8}")
    print(f"  {'-'*48}")
    for act in CLASS_NAMES:
        m = metrics["per_class"][act]
        print(f"  {act:<12} {m['precision']:>9.4f} {m['recall']:>8.4f} {m['f1']:>8.4f} {m['support']:>8}")

    cm_path = os.path.join(CFG["figures_dir"], "b8_confusion_matrix.png")
    plot_confusion_matrix(cm, cm_path)
    print(f"\n  Confusion matrix saved → {cm_path}")

    os.makedirs(CFG["stats_dir"], exist_ok=True)
    results = {
        "baseline"          : "B8",
        "model"             : "Team-Wise Hierarchical Deep Temporal Model (Person LSTM + Team Pooling + Scene LSTM)",
        "num_frames"        : CFG["num_frames"],
        "best_epoch"        : best_epoch,
        "best_val_acc"      : round(float(best_val_acc), 4),
        "test_acc"          : round(float(test_acc), 4),
        "b1_test_acc"       : 0.7981,
        "b3_test_acc"       : 0.8347,
        "b4_test_acc"       : 0.8265,
        "b5_test_acc"       : 0.8482,
        "b7_test_acc"       : round(b7_test_acc, 4),
        "delta_vs_b1"       : round(float(test_acc) - 0.7981, 4),
        "delta_vs_b7"       : delta_b7,
        "metrics"           : metrics,
        "confusion_matrix"  : cm.tolist(),
        "history"           : history,
        "cfg"               : CFG,
    }

    results_path = os.path.join(CFG["stats_dir"], "b8_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Structured results saved → {results_path}")
    print("\n✅ Baseline B8 complete!")


if __name__ == "__main__":
    main()
