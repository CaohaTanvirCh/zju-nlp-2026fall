"""Stage B primary candidate: full test metrics and paired significance vs Stage A."""
import json
import sys
from pathlib import Path

WORK = Path("/home/chilia/nlp/code/test/stage_b_work")
OUT = WORK / "stage_b_results"
sys.path.insert(0, str(WORK / "src"))
import numpy as np

from metrics import (
    TemperatureScaler, macro_f1_score, expected_calibration_error, summarize_classification,
    mcnemar_exact_test, paired_bootstrap_test,
)

old = np.load(WORK / "results/stage_a_reference/post_train_predictions.npz")
val_new = np.load(OUT / "b_full_sft_val_probs.npz")
test_new = np.load(OUT / "b_full_sft_test_probs.npz")
y_test = old["y_test"]
y_val = old["y_val"]
p_test = test_new["probs"].astype(np.float64)
p_val = val_new["probs"].astype(np.float64)
lp_val = val_new["log_probs"].astype(np.float64)
assert np.array_equal(val_new["y"], y_val) and np.array_equal(test_new["y"], y_test)
print("new test shape", p_test.shape, "sum maxerr", float(np.max(np.abs(p_test.sum(1) - 1))), "finite", bool(np.isfinite(p_test).all()))
pred = p_test.argmax(1)
n_correct = int((pred == y_test).sum())
print("exact test accuracy", n_correct, "/", len(y_test), "=", n_correct / len(y_test))
print("exact val accuracy", int((p_val.argmax(1) == y_val).sum()), "/", len(y_val), "=", float((p_val.argmax(1) == y_val).mean()))
print("macro f1", macro_f1_score(y_test.tolist(), pred.tolist(), 77))

base = json.loads((WORK / "results/baselines_metrics.json").read_text())
conf = base["confusable_classes"]
row = summarize_classification("Stage B: Full-Data SFT-LoRA (Trie)", p_test, y_test, 77, conf, 15)
scaler = TemperatureScaler()
t = scaler.fit(lp_val, y_val)
p_cal = scaler.transform(np.log(np.clip(p_test, 1e-12, 1.0)))
ece_cal, bins_cal = expected_calibration_error(p_cal, y_test, 15)
row["temp_opt"] = round(float(t), 3)
row["ece_after_temp"] = round(float(ece_cal), 4)
row["ece_bins_after_temp"] = bins_cal
print("row key metrics:", {k: row[k] for k in ["accuracy", "macro_f1", "ece", "nll", "brier", "confusable_f1", "temp_opt", "ece_after_temp"]})

# Compare with the strongest Stage A test result and the matched SFT baseline.
refs = {
    "sft": old["sft_test_probs"].argmax(1),
    "listwise_random_neg": old["listwise_random_neg_test_probs"].argmax(1),
    "listwise_kl_005": old["listwise_kl_005_test_probs"].argmax(1),
}
comparisons = []
for name, ref_pred in refs.items():
    mc = mcnemar_exact_test(y_test.tolist(), pred.tolist(), ref_pred.tolist())
    bs = paired_bootstrap_test(y_test.tolist(), pred.tolist(), ref_pred.tolist(), 77, 2000, 42)
    comparisons.append({"reference": name, "mcnemar": mc, "bootstrap": bs})
    print(f"vs {name}: delta_acc {mc['delta_acc']:+.4f}, p={mc['p_value']:.3g}, CI=({bs['acc_ci_low']:+.4f},{bs['acc_ci_high']:+.4f}), deltaF1={bs['delta_macro_f1']:+.4f}")

# Also check anchor-fix validation gain vs its matched old KL baseline (validation only).
anchor = np.load(OUT / "b_kl_anchor3_4556_val_probs.npz")
pa = anchor["probs"].argmax(1)
ra = old["listwise_kl_005_val_probs"].argmax(1)
mc_val = mcnemar_exact_test(y_val.tolist(), pa.tolist(), ra.tolist())
print("anchor3 val delta vs old kl05:", mc_val)

out = {
    "candidate": "b_full_sft",
    "validation_selection": {
        "stage_a_best_val": 0.829,
        "b_kl_anchor3_4556_val": 0.837,
        "b_full_sft_val": 0.875,
        "ensemble_oldall_plus_full_val": 0.846,
        "rule": "select the individual/ensemble candidate with highest validation accuracy; b_full_sft wins",
    },
    "full_sft_metrics": row,
    "comparisons": comparisons,
    "anchor3_val_vs_old_kl005": mc_val,
}
(OUT / "stage_b_primary_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
np.savez_compressed(OUT / "b_full_sft_test_probs_cal.npz", probs_cal=p_cal.astype(np.float32), y=y_test)
print("saved", OUT / "stage_b_primary_results.json")
