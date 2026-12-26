"""Evaluate the two new attribution cells and build the 2x2 decomposition.

New: b2c_attn3 (attention-only, 3 epochs), b2c_mlp2 (attention+MLP, 2 epochs)
Existing B2 cells reused from stage_b2_results/stage_b2_summary.json:
  b2_full_allbranch_hardneg_kl (attention-only, 2 epochs) and
  b2_full_allbranch_hardneg_kl_mlp (attention+MLP, 3 epochs).
All four share the same 9,003 data, allbranch_hard_neg objective, hard-neg map, KL .10,
micro_batch=8, seed=42.
"""
import json
import sys
import time
from pathlib import Path

WORK = Path(__file__).resolve().parent.parent
OUT = WORK / "stage_b2_results"
ATTRIB = OUT / "attrib"
sys.path.insert(0, str(WORK / "src"))

import numpy as np
from peft import PeftModel
from transformers import AutoTokenizer

from config import CHECKPOINTS_DIR, ExperimentConfig
from data import BANKING77_TO_TOOL_ID, load_banking77_splits, load_boolq_val
from device_utils import empty_device_cache, get_device_and_dtype, load_causal_lm, sync_device
from engine import ParallelTrieEngine, evaluate_boolq_jev, evaluate_general_ppl
from metrics import (
    TemperatureScaler, expected_calibration_error, mcnemar_exact_test,
    paired_bootstrap_test, summarize_classification,
)
from trie import CandidateTrie

NEW = ["b2c_attn3", "b2c_mlp2"]
CELLS = {
    "attn2": "b2_full_allbranch_hardneg_kl",
    "attn3": "b2c_attn3",
    "mlp2": "b2c_mlp2",
    "mlp3": "b2_full_allbranch_hardneg_kl_mlp",
}


def main():
    ATTRIB.mkdir(parents=True, exist_ok=True)
    cfg = ExperimentConfig()
    device, dtype = get_device_and_dtype()
    cfg.configure_for_device(device.type)
    tok = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    _, val_s, test_s, labels = load_banking77_splits(cfg.val_size, cfg.seed)
    boolq_s = load_boolq_val(cfg.boolq_eval_limit)
    trie = CandidateTrie.from_tokenizer(tok, [f"{i:02d}]" for i in range(cfg.num_classes)])
    y_val = np.asarray([s.label_id for s in val_s], dtype=np.int64)
    y_test = np.asarray([s.label_id for s in test_s], dtype=np.int64)
    y_boolq = np.asarray([s.label_id for s in boolq_s], dtype=np.int64)
    base_info = json.loads((WORK / "results" / "baselines_metrics.json").read_text())
    confusable_classes = base_info["confusable_classes"]
    stage_b2_summary = json.loads((OUT / "stage_b2_summary.json").read_text())
    old_rows = {r["ckpt"]: r for r in stage_b2_summary["b2_metrics"]}

    rows = {}
    # Evaluate only the two new cells (existing cells are already in Stage B2 summary).
    for name in NEW:
        print(f"\n=== Evaluating attribution cell {name} ===", flush=True)
        base = load_causal_lm(cfg.model_name, dtype, device)
        model = PeftModel.from_pretrained(base, str(CHECKPOINTS_DIR / name)).to(device)
        model.eval()
        eng = ParallelTrieEngine(model, tok, labels, trie, device, cfg.max_query_tokens)
        eng._get_prefix_state()
        vp, vlp = eng.predict_probs(val_s, batch_size=cfg.eval_batch_size)
        val_acc = float((vp.argmax(1) == y_val).mean())
        np.savez_compressed(ATTRIB / f"{name}_val_probs.npz", probs=vp.astype(np.float32), log_probs=vlp.astype(np.float32), y=y_val)
        sync_device(device)
        t0 = time.perf_counter()
        tp, tlp = eng.predict_probs(test_s, batch_size=cfg.eval_batch_size)
        sync_device(device)
        lat_ms = (time.perf_counter() - t0) * 1000.0 / len(test_s)
        scaler = TemperatureScaler()
        t_opt = scaler.fit(vlp, y_val.tolist())
        tp_cal = scaler.transform(tlp)
        ece_cal, bins_cal = expected_calibration_error(tp_cal, y_test.tolist(), n_bins=cfg.n_bins)
        gen_ppl = evaluate_general_ppl(model, tok, device)
        bq_p, _ = evaluate_boolq_jev(model, tok, boolq_s, device, batch_size=cfg.eval_batch_size)
        bq_pred = bq_p.argmax(1)
        bq_acc = float((bq_pred == y_boolq).mean())
        row = summarize_classification(name, tp, y_test.tolist(), cfg.num_classes, confusable_classes, cfg.n_bins)
        row.update({
            "ckpt": name, "val_acc": round(val_acc, 4), "latency_ms": round(lat_ms, 2),
            "temp_opt": round(float(t_opt), 3), "ece_after_temp": round(float(ece_cal), 4),
            "ece_bins_after_temp": bins_cal, "general_ppl": round(float(gen_ppl), 4),
            "boolq_acc": round(bq_acc, 4), "boolq_pred_1_rate": round(float(bq_pred.mean()), 4),
            "boolq_mean_p1": round(float(bq_p[:, 1].mean()), 4),
        })
        rows[name] = row
        np.savez_compressed(
            ATTRIB / f"{name}_test_probs.npz",
            probs=tp.astype(np.float32), probs_cal=tp_cal.astype(np.float32),
            log_probs=tlp.astype(np.float32), y=y_test,
        )
        print(name, {k: row[k] for k in ["val_acc", "accuracy", "macro_f1", "confusable_f1", "ece", "ece_after_temp", "nll", "general_ppl", "boolq_acc", "boolq_pred_1_rate", "latency_ms"]})
        del model, base, eng
        empty_device_cache(device)

    # 2x2 cells: reuse old row + new rows.
    cell_rows = {key: (rows[name] if name in rows else old_rows[name]) for key, name in CELLS.items()}
    # Paired attribution comparisons. All predictions are on the same test ordering.
    preds = {}
    for name in CELLS.values():
        if name in rows:
            preds[name] = np.load(ATTRIB / f"{name}_test_probs.npz")["probs"].argmax(1)
        else:
            preds[name] = np.load(OUT / f"{name}_test_probs.npz")["probs"].argmax(1)
    pairs = [
        ("mlp_effect_at_2ep", "mlp2", "attn2"),
        ("mlp_effect_at_3ep", "mlp3", "attn3"),
        ("epoch_effect_attn", "attn3", "attn2"),
        ("epoch_effect_mlp", "mlp3", "mlp2"),
        ("mlp2_vs_attn3", "mlp2", "attn3"),
        ("champion_vs_attn3", "mlp3", "attn3"),
    ]
    effects = {}
    for label, ak, bk in pairs:
        a, b = CELLS[ak], CELLS[bk]
        mc = mcnemar_exact_test(y_test.tolist(), preds[a].tolist(), preds[b].tolist())
        bs = paired_bootstrap_test(y_test.tolist(), preds[a].tolist(), preds[b].tolist(), 77, 2000, 42)
        effects[label] = {"a": ak, "b": bk, "a_ckpt": a, "b_ckpt": b, "mcnemar": mc, "bootstrap": bs}
        print(f"{label}: {ak} {cell_rows[ak]['accuracy']*100:.2f}% vs {bk} {cell_rows[bk]['accuracy']*100:.2f}% | d={mc['delta_acc']*100:+.2f}pp p={mc['p_value']:.4g} CI=[{bs['acc_ci_low']*100:+.2f},{bs['acc_ci_high']*100:+.2f}]")

    # 2x2 interaction (difference-in-differences of accuracy; percentage points):
    # (MLP3 - ATTN3) - (MLP2 - ATTN2)
    d_mlp3 = cell_rows["mlp3"]["accuracy"] - cell_rows["attn3"]["accuracy"]
    d_mlp2 = cell_rows["mlp2"]["accuracy"] - cell_rows["attn2"]["accuracy"]
    interaction = (d_mlp3 - d_mlp2) * 100.0
    summary = {
        "design": {
            "data": "BANKING77 9003 train / 1000 val / 3080 test, seed42",
            "fixed": "allbranch_hard_neg, full_sft hard-neg map, Query-Context KL beta=0.10, micro_batch=8, effective_bs=16",
            "2x2": "LoRA targets {attention, attention+MLP} x epochs {2,3}",
        },
        "cells": cell_rows,
        "effects": effects,
        "interaction_pp": round(float(interaction), 4),
        "interaction_formula": "(MLP3 - ATTN3) - (MLP2 - ATTN2)",
        "new_rows": rows,
    }
    (ATTRIB / "attribution_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Short markdown report
    lines = [
        "# B2 归因对照：LoRA 容量 × 训练 epochs（2×2）", "",
        "固定条件：9003 条 train、allbranch_hard_neg、full-SFT hard-negative map、Query-Context KL β=0.10、micro_batch=8（等效 bs=16）、seed=42。",
        "仅改变：LoRA 目标模块（attention vs attention+MLP）与 epochs（2 vs 3）。", "",
        "| 单元 | LoRA | Epochs | Val Acc | Test Acc | Macro-F1 | ECE (原→校) | NLL | PPL | BoolQ | 延迟 ms |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |",
    ]
    for key in ["attn2", "attn3", "mlp2", "mlp3"]:
        r = cell_rows[key]
        lines.append(
            f"| {key} | {'attention' if key.startswith('attn') else 'attention+MLP'} | {2 if key.endswith('2') else 3} | "
            f"{r['val_acc']*100:.2f}% | **{r['accuracy']*100:.2f}%** | {r['macro_f1']:.4f} | "
            f"{r['ece']:.4f}→{r['ece_after_temp']:.4f} | {r['nll']:.4f} | {r['general_ppl']:.2f} | "
            f"{r['boolq_acc']*100:.1f}% | {r['latency_ms']:.2f} |"
        )
    lines += ["", "## 主效应与交互（配对 McNemar；2,000 次配对 Bootstrap）", "",
              "| 对比 | ΔAcc | 95% CI | n10/n01 | McNemar p |", "| :--- | ---: | :---: | :---: | ---: |"]
    for label, e in effects.items():
        mc, bs = e["mcnemar"], e["bootstrap"]
        lines.append(f"| {e['a']} - {e['b']} | {mc['delta_acc']*100:+.2f}pp | [{bs['acc_ci_low']*100:+.2f}, {bs['acc_ci_high']*100:+.2f}] | {mc['n_a_only_correct']}/{mc['n_b_only_correct']} | {mc['p_value']:.4g} |")
    lines += ["", f"2×2 交互项：**{interaction:+.2f}pp** = (MLP3−ATTN3) − (MLP2−ATTN2)。", ""]
    (WORK / "STAGE_B2_ATTRIBUTION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("saved", ATTRIB / "attribution_summary.json", "and", WORK / "STAGE_B2_ATTRIBUTION_REPORT.md")


if __name__ == "__main__":
    main()
