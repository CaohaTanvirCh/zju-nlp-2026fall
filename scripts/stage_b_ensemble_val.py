"""Validation-only candidate table / simple ensemble check. Test is never loaded here."""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

WORK = Path("/home/chilia/nlp/code/test/stage_b_work")
OUT = WORK / "stage_b_results"
old = np.load(WORK / "results/stage_a_reference/post_train_predictions.npz")
y = old["y_val"]
old_names = ["sft", "listwise_beta0", "listwise_kl_005", "listwise_kl_020", "listwise_random_neg", "listwise_hard_neg", "listwise_order_perturb"]
probs = {n: old[n + "_val_probs"].astype(np.float64) for n in old_names}
new_names = []
for n in ["b_kl_anchor3_4556", "b_full_sft", "b_hardneg_sft_4556", "b_full_sft_mlp", "b_full_tree_kl_anchor3", "b_full_tree_kl_anchor3_mlp", "b_sft_mlp_4556"]:
    f = OUT / f"{n}_val_probs.npz"
    if f.exists():
        z = np.load(f)
        if "probs" in z.files:
            probs[n] = z["probs"].astype(np.float64)
        else:
            probs[n] = z[z.files[0]].astype(np.float64)
        new_names.append(n)
print("Validation accuracy of individual models:")
for n, p in probs.items():
    print(f"  {n:32s} {float((p.argmax(1)==y).mean()):.4f}")

cands = {}
for n, p in probs.items():
    cands[n] = p
# Natural simple ensembles, all evaluated on validation only.
if new_names:
    for n in new_names:
        cands[f"oldall+{n}"] = np.mean([probs[o] for o in old_names] + [probs[n]], axis=0)
        cands[f"sft+{n}"] = np.mean([probs["sft"], probs[n]], axis=0)
        cands[f"sft+random_neg+{n}"] = np.mean([probs["sft"], probs["listwise_random_neg"], probs[n]], axis=0)
cands["oldall_equal"] = np.mean([probs[o] for o in old_names], axis=0)
cands["oldall_equal_geom"] = np.exp(np.mean([np.log(np.clip(probs[o], 1e-12, 1.0)) for o in old_names], axis=0)); cands["oldall_equal_geom"] /= cands["oldall_equal_geom"].sum(1, keepdims=True)
# all available models, equal probability average
cands["all_available_equal"] = np.mean(list(probs.values()), axis=0)

print("\nValidation candidate ensembles:")
for n, p in sorted(cands.items(), key=lambda kv: -float((kv[1].argmax(1)==y).mean())):
    print(f"  {n:45s} {float((p.argmax(1)==y).mean()):.4f}")

(OUT / "val_ensemble_table.json").write_text(
    json.dumps({n: round(float((p.argmax(1)==y).mean()),4) for n,p in cands.items()}, ensure_ascii=False, indent=2)
)
print("Saved", OUT / "val_ensemble_table.json")
