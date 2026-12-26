"""Prepare Stage B2: mine semantic hard negatives from b_full_sft validation probabilities."""

import json
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORK / "src"))

import numpy as np
from trainer import mine_hard_negatives_from_probs


def main() -> None:
    out = WORK / "stage_b2_results"
    out.mkdir(parents=True, exist_ok=True)

    full_val = np.load(WORK / "stage_b_results" / "b_full_sft_val_probs.npz")
    probs = full_val["probs"].astype(np.float64)
    y_val = full_val["y"]
    assert probs.shape == (1000, 77) and len(y_val) == 1000
    print(f"b_full_sft val_acc: {float((probs.argmax(1) == y_val).mean()):.4f}")

    hard_full = mine_hard_negatives_from_probs(probs, y_val, 77, 15)
    out_path = out / "hard_neg_map_full_sft.json"
    out_path.write_text(json.dumps({str(k): v for k, v in hard_full.items()}), encoding="utf-8")

    old_zero = json.loads((WORK / "results" / "baselines_metrics.json").read_text(encoding="utf-8"))["hard_neg_map"]
    sft_path = WORK / "stage_b_results" / "hard_neg_map_sft.json"
    assert sft_path.exists(), f"Missing {sft_path}"
    sft_map = json.loads(sft_path.read_text(encoding="utf-8"))

    ov_zero_sft = [len(set(old_zero[str(c)]) & set(sft_map[str(c)])) for c in range(77)]
    ov_zero_full = [len(set(old_zero[str(c)]) & set(hard_full[c])) for c in range(77)]
    ov_sft_full = [len(set(sft_map[str(c)]) & set(hard_full[c])) for c in range(77)]

    stats = {
        "b_full_sft_val_acc": round(float((probs.argmax(1) == y_val).mean()), 4),
        "mean_overlap_zero_vs_sft_of15": round(float(np.mean(ov_zero_sft)), 2),
        "mean_overlap_zero_vs_full_sft_of15": round(float(np.mean(ov_zero_full)), 2),
        "mean_overlap_sft_vs_full_sft_of15": round(float(np.mean(ov_sft_full)), 2),
    }
    print("Hard-negative overlap summary:", json.dumps(stats, indent=2))
    (out / "prepare_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
