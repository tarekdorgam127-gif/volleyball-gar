"""
Statistical Comparison Utility for Volleyball GAR Baselines — scripts/compare_baselines.py

Supports:
  1. McNemar's test on paired per-clip correctness (discordant pairs).
  2. Video-level paired bootstrap confidence interval for accuracy difference.

Expected input JSON format (list of dicts or dict keyed by clip_id):
  [{"clip_id": "4_94540", "video_id": "4", "pred": 1, "target": 1}, ...]

Status: Not yet executed on saved per-clip predictions (outputs/predictions/ is empty).
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
import numpy as np


def load_predictions(path: str) -> dict:
    with open(path, "r") as f:
        raw = json.load(f)

    records = {}
    if isinstance(raw, list):
        for row in raw:
            cid = str(row["clip_id"])
            vid = str(row.get("video_id", cid.split("_")[0]))
            correct = int(row["correct"]) if "correct" in row else int(row["pred"] == row["target"])
            records[cid] = {"video_id": vid, "correct": correct}
    elif isinstance(raw, dict):
        for cid, row in raw.items():
            vid = str(row.get("video_id", str(cid).split("_")[0]))
            correct = int(row["correct"]) if "correct" in row else int(row["pred"] == row["target"])
            records[str(cid)] = {"video_id": vid, "correct": correct}
    else:
        raise ValueError(f"Unsupported predictions format in {path}")
    return records


def mcnemar_test(p1: dict, p2: dict, common_ids: list) -> dict:
    from scipy.stats import binomtest

    both_correct = sum(1 for k in common_ids if p1[k]["correct"] == 1 and p2[k]["correct"] == 1)
    only_1_correct = sum(1 for k in common_ids if p1[k]["correct"] == 1 and p2[k]["correct"] == 0)
    only_2_correct = sum(1 for k in common_ids if p1[k]["correct"] == 0 and p2[k]["correct"] == 1)
    both_wrong = sum(1 for k in common_ids if p1[k]["correct"] == 0 and p2[k]["correct"] == 0)

    n_discordant = only_1_correct + only_2_correct
    if n_discordant == 0:
        p_value = 1.0
    else:
        p_value = float(binomtest(only_2_correct, n_discordant, 0.5, alternative="two-sided").pvalue)

    return {
        "both_correct": both_correct,
        "only_baseline1_correct": only_1_correct,
        "only_baseline2_correct": only_2_correct,
        "both_wrong": both_wrong,
        "p_value": p_value,
    }


def video_bootstrap(p1: dict, p2: dict, common_ids: list, n_boot: int = 10000, seed: int = 42) -> dict:
    by_video = defaultdict(list)
    for k in common_ids:
        vid = p1[k]["video_id"]
        by_video[vid].append((p1[k]["correct"], p2[k]["correct"]))

    video_ids = sorted(by_video.keys())
    rng = np.random.default_rng(seed)

    deltas = []
    for _ in range(n_boot):
        sampled_vids = rng.choice(video_ids, size=len(video_ids), replace=True)
        c1, c2, total = 0, 0, 0
        for vid in sampled_vids:
            items = by_video[vid]
            c1 += sum(x[0] for x in items)
            c2 += sum(x[1] for x in items)
            total += len(items)
        deltas.append((c2 - c1) / total)

    ci_low, ci_high = np.percentile(deltas, [2.5, 97.5])
    return {
        "num_videos": len(video_ids),
        "num_clips": len(common_ids),
        "mean_delta": float(np.mean(deltas)),
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
    }


def main():
    parser = argparse.ArgumentParser(description="Compare two baselines via McNemar & video-level bootstrap")
    parser.add_argument("--pred1", required=True, help="Path to baseline 1 predictions JSON")
    parser.add_argument("--pred2", required=True, help="Path to baseline 2 predictions JSON")
    parser.add_argument("--n-boot", type=int, default=10000, help="Bootstrap iterations")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    p1 = load_predictions(args.pred1)
    p2 = load_predictions(args.pred2)
    common_ids = sorted(set(p1) & set(p2))
    if not common_ids:
        raise ValueError("No overlapping clip_ids between prediction files.")

    mcnemar_res = mcnemar_test(p1, p2, common_ids)
    boot_res = video_bootstrap(p1, p2, common_ids, n_boot=args.n_boot, seed=args.seed)

    print(f"Common clips: {len(common_ids)} | Videos: {boot_res['num_videos']}")
    print(f"McNemar exact two-sided p-value: {mcnemar_res['p_value']:.6f} "
          f"(b1_only={mcnemar_res['only_baseline1_correct']}, b2_only={mcnemar_res['only_baseline2_correct']})")
    print(f"Video-level bootstrap 95% CI (B2 - B1): "
          f"[{boot_res['ci95_low']*100:+.2f}%, {boot_res['ci95_high']*100:+.2f}%]")


if __name__ == "__main__":
    main()
