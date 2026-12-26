"""Prepare Stage B: audit Stage A validation reference and mine SFT-based hard negatives."""
import json
import sys
from pathlib import Path

WORK = Path("/home/chilia/nlp/code/test/stage_b_work")
sys.path.insert(0, str(WORK / "src"))
import numpy as np
from trainer import mine_hard_negatives_from_probs

out = WORK / "stage_b_results"
out.mkdir(parents=True, exist_ok=True)
p = np.load(WORK / "results/post_train_predictions.npz")
y = p["y_val"]
ckpts = [
    "sft", "listwise_beta0", "listwise_kl_005", "listwise_kl_020",
    "listwise_random_neg", "listwise_hard_neg", "listwise_order_perturb",
]
val_acc = {k: float((p[k + "_val_probs"].argmax(1) == y).mean()) for k in ckpts}
print("Stage A validation Acc:", {k: round(v, 4) for k, v in val_acc.items()})
(out / "stage_a_val_accuracy.json").write_text(json.dumps(val_acc, indent=2), encoding="utf-8")

hard_map = mine_hard_negatives_from_probs(p["sft_val_probs"], y, 77, 15)
old = json.loads((WORK / "results/baselines_metrics.json").read_text())["hard_neg_map"]
overlap = []
for k in map(str, range(77)):
    old_set = set(old[k])
    new_set = set(hard_map[int(k)])
    overlap.append(len(old_set & new_set))
print("SFT-mined hard negatives vs old zero-shot map: mean overlap", round(float(np.mean(overlap)), 2), "of 15")
(out / "hard_neg_map_sft.json").write_text(json.dumps({str(k): v for k, v in hard_map.items()}), encoding="utf-8")
print("saved", out / "hard_neg_map_sft.json")
