"""
scripts/run_multi_seed_experiments.py

Train and evaluate Baseline B7 and Baseline B8 across 3 distinct random seeds (42, 123, 456)
to report publication-grade Mean ± Std metrics on the Volleyball test benchmark.
"""

import os
import sys
import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.b7_hierarchical_lstm import B7HierarchicalModel
from src.models.b8_team_hierarchical_lstm import B8TeamHierarchicalModel
from scripts.train_b7 import B7ClipDataset, collate_b7_clips
from scripts.train_b8 import B8ClipDataset, collate_b8_clips

SEEDS = [42, 123, 456]
EPOCHS = 28
BATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_eval_b8_seed(seed: int, train_ds, val_ds, test_ds):
    print(f"\n==========================================")
    print(f"  Training Baseline B8 with Seed: {seed}")
    print(f"==========================================")
    set_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_b8_clips)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_b8_clips)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_b8_clips)

    model = B8TeamHierarchicalModel(
        in_dim=2061,
        person_hidden=128,
        scene_hidden=128,
        num_classes=8,
        dropout=0.5,
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    best_val_acc = 0.0
    best_state = None
    best_epoch = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_corr, train_tot = 0, 0
        for b_feats, b_cxs, by, _ in train_loader:
            b_feats = [f.to(DEVICE, non_blocking=True) for f in b_feats]
            b_cxs   = [c.to(DEVICE, non_blocking=True) for c in b_cxs]
            by      = by.to(DEVICE, non_blocking=True)

            optimizer.zero_grad()
            logits = model(b_feats, b_cxs)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_corr += (logits.argmax(dim=1) == by).sum().item()
            train_tot += len(by)

        scheduler.step()

        model.eval()
        val_corr, val_tot = 0, 0
        with torch.no_grad():
            for b_feats, b_cxs, by, _ in val_loader:
                b_feats = [f.to(DEVICE, non_blocking=True) for f in b_feats]
                b_cxs   = [c.to(DEVICE, non_blocking=True) for c in b_cxs]
                by      = by.to(DEVICE, non_blocking=True)
                logits = model(b_feats, b_cxs)
                val_corr += (logits.argmax(dim=1) == by).sum().item()
                val_tot += len(by)

        val_acc = val_corr / val_tot
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 5 == 0 or epoch == EPOCHS:
            print(f"Ep {epoch:02d} | Train Acc: {train_corr/train_tot*100:.2f}% | Val Acc: {val_acc*100:.2f}% | Best Val: {best_val_acc*100:.2f}% (Ep {best_epoch})")

    # Evaluate on Test Set with Best Model
    model.load_state_dict(best_state)
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for b_feats, b_cxs, by, _ in test_loader:
            b_feats = [f.to(DEVICE, non_blocking=True) for f in b_feats]
            b_cxs   = [c.to(DEVICE, non_blocking=True) for c in b_cxs]
            logits = model(b_feats, b_cxs)
            all_preds.extend(logits.argmax(dim=1).cpu().tolist())
            all_targets.extend(by.tolist())

    test_acc = (np.array(all_preds) == np.array(all_targets)).mean()
    rep = classification_report(all_targets, all_preds, output_dict=True, zero_division=0)
    macro_f1 = rep["macro avg"]["f1-score"]
    print(f"--> B8 (Seed {seed}) Test Accuracy: {test_acc*100:.2f}% | Macro F1: {macro_f1:.4f}")
    return {"seed": seed, "best_val_acc": float(best_val_acc), "test_acc": float(test_acc), "macro_f1": float(macro_f1), "best_epoch": best_epoch}


def train_eval_b7_seed(seed: int, train_ds, val_ds, test_ds):
    print(f"\n==========================================")
    print(f"  Training Baseline B7 with Seed: {seed}")
    print(f"==========================================")
    set_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_b7_clips)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_b7_clips)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_b7_clips)

    model = B7HierarchicalModel(
        in_dim=2061,
        person_hidden=128,
        scene_hidden=128,
        num_classes=8,
        dropout=0.5,
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    best_val_acc = 0.0
    best_state = None
    best_epoch = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_corr, train_tot = 0, 0
        for b_feats, by, _ in train_loader:
            b_feats = [f.to(DEVICE, non_blocking=True) for f in b_feats]
            by      = by.to(DEVICE, non_blocking=True)

            optimizer.zero_grad()
            logits = model(b_feats)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_corr += (logits.argmax(dim=1) == by).sum().item()
            train_tot += len(by)

        scheduler.step()

        model.eval()
        val_corr, val_tot = 0, 0
        with torch.no_grad():
            for b_feats, by, _ in val_loader:
                b_feats = [f.to(DEVICE, non_blocking=True) for f in b_feats]
                by      = by.to(DEVICE, non_blocking=True)
                logits = model(b_feats)
                val_corr += (logits.argmax(dim=1) == by).sum().item()
                val_tot += len(by)

        val_acc = val_corr / val_tot
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 5 == 0 or epoch == EPOCHS:
            print(f"Ep {epoch:02d} | Train Acc: {train_corr/train_tot*100:.2f}% | Val Acc: {val_acc*100:.2f}% | Best Val: {best_val_acc*100:.2f}% (Ep {best_epoch})")

    # Evaluate on Test Set with Best Model
    model.load_state_dict(best_state)
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for b_feats, by, _ in test_loader:
            b_feats = [f.to(DEVICE, non_blocking=True) for f in b_feats]
            logits = model(b_feats)
            all_preds.extend(logits.argmax(dim=1).cpu().tolist())
            all_targets.extend(by.tolist())

    test_acc = (np.array(all_preds) == np.array(all_targets)).mean()
    rep = classification_report(all_targets, all_preds, output_dict=True, zero_division=0)
    macro_f1 = rep["macro avg"]["f1-score"]
    print(f"--> B7 (Seed {seed}) Test Accuracy: {test_acc*100:.2f}% | Macro F1: {macro_f1:.4f}")
    return {"seed": seed, "best_val_acc": float(best_val_acc), "test_acc": float(test_acc), "macro_f1": float(macro_f1), "best_epoch": best_epoch}


def main():
    print(f"Running Multi-Seed Evaluation on device: {DEVICE}")
    train_pt = PROJECT_ROOT / "data/features/b5/b5_train.pt"
    val_pt   = PROJECT_ROOT / "data/features/b5/b5_val.pt"
    test_pt  = PROJECT_ROOT / "data/features/b5/b5_test.pt"

    # Datasets for B8
    print("Loading B8 datasets...")
    b8_train = B8ClipDataset(str(train_pt))
    b8_val   = B8ClipDataset(str(val_pt))
    b8_test  = B8ClipDataset(str(test_pt))

    # Datasets for B7
    print("Loading B7 datasets...")
    b7_train = B7ClipDataset(str(train_pt))
    b7_val   = B7ClipDataset(str(val_pt))
    b7_test  = B7ClipDataset(str(test_pt))

    b8_runs = []
    b7_runs = []

    for seed in SEEDS:
        res_b8 = train_eval_b8_seed(seed, b8_train, b8_val, b8_test)
        b8_runs.append(res_b8)

    for seed in SEEDS:
        res_b7 = train_eval_b7_seed(seed, b7_train, b7_val, b7_test)
        b7_runs.append(res_b7)

    # Compute Statistics
    b8_accs = [r["test_acc"] * 100 for r in b8_runs]
    b8_f1s  = [r["macro_f1"] for r in b8_runs]
    b7_accs = [r["test_acc"] * 100 for r in b7_runs]
    b7_f1s  = [r["macro_f1"] for r in b7_runs]

    summary = {
        "seeds": SEEDS,
        "epochs_per_run": EPOCHS,
        "B8": {
            "runs": b8_runs,
            "test_acc_mean": float(np.mean(b8_accs)),
            "test_acc_std": float(np.std(b8_accs)),
            "macro_f1_mean": float(np.mean(b8_f1s)),
            "macro_f1_std": float(np.std(b8_f1s)),
        },
        "B7": {
            "runs": b7_runs,
            "test_acc_mean": float(np.mean(b7_accs)),
            "test_acc_std": float(np.std(b7_accs)),
            "macro_f1_mean": float(np.mean(b7_f1s)),
            "macro_f1_std": float(np.std(b7_f1s)),
        },
        "mean_delta_b8_vs_b7": float(np.mean(b8_accs) - np.mean(b7_accs)),
    }

    print("\n==========================================================================")
    print("  MULTI-SEED BENCHMARK SUMMARY (Seeds: 42, 123, 456)")
    print("==========================================================================")
    print(f"  Baseline B7 (Global Hierarchical): Test Acc = {summary['B7']['test_acc_mean']:.2f}% ± {summary['B7']['test_acc_std']:.2f}% | F1 = {summary['B7']['macro_f1_mean']:.4f} ± {summary['B7']['macro_f1_std']:.4f}")
    print(f"  Baseline B8 (Team Hierarchical)  : Test Acc = {summary['B8']['test_acc_mean']:.2f}% ± {summary['B8']['test_acc_std']:.2f}% | F1 = {summary['B8']['macro_f1_mean']:.4f} ± {summary['B8']['macro_f1_std']:.4f}")
    print(f"  Net Delta (B8 vs B7)            : +{summary['mean_delta_b8_vs_b7']:.2f}%")
    print("==========================================================================")

    out_file = PROJECT_ROOT / "outputs/statistics/multi_seed_results.json"
    with open(out_file, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Results saved to: {out_file}")


if __name__ == "__main__":
    main()
