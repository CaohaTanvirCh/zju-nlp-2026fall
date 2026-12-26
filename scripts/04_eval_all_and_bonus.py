"""Step 4: Evaluate all trained LoRA variants on 3,080 BANKING77 test, BoolQ, PPL, Order Perturb, and Agent Routing."""

import json
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
from peft import PeftModel
from transformers import AutoTokenizer

from config import CHECKPOINTS_DIR, ExperimentConfig, RESULTS_DIR
from data import (
    AGENT_TOOLS,
    BANKING77_TO_TOOL_ID,
    load_banking77_splits,
    load_boolq_val,
)
from device_utils import (
    empty_device_cache,
    get_device_and_dtype,
    load_causal_lm,
    sync_device,
)
from engine import (
    ParallelTrieEngine,
    TextGenerativeEngine,
    evaluate_boolq_jev,
    evaluate_general_ppl,
)
from metrics import (
    TemperatureScaler,
    accuracy_score,
    expected_calibration_error,
    macro_f1_score,
    mcnemar_exact_test,
    paired_bootstrap_test,
    per_class_f1,
    risk_coverage_curve,
    summarize_classification,
)
from trie import CandidateTrie


def _load_peft_model(base_name: str, ckpt_dir: Path, dtype, device):
    base = load_causal_lm(base_name, dtype, device)
    model = PeftModel.from_pretrained(base, str(ckpt_dir)).to(device)
    model.eval()
    return model


def _map_77_probs_to_12_tools(probs_77: np.ndarray) -> np.ndarray:
    n = probs_77.shape[0]
    tool_probs = np.zeros((n, len(AGENT_TOOLS)), dtype=np.float64)
    for cid, tid in BANKING77_TO_TOOL_ID.items():
        tool_probs[:, tid] += probs_77[:, cid]
    tool_probs /= np.sum(tool_probs, axis=1, keepdims=True)
    return tool_probs


def main() -> None:
    cfg = ExperimentConfig()
    device, dtype = get_device_and_dtype()
    cfg.configure_for_device(device.type)

    base_info = json.loads((RESULTS_DIR / "baselines_metrics.json").read_text(encoding="utf-8"))
    confusable_classes = base_info["confusable_classes"]

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    _, val_s, test_s, labels = load_banking77_splits(cfg.val_size, cfg.seed)
    boolq_s = load_boolq_val(cfg.boolq_eval_limit)
    trie = CandidateTrie.from_tokenizer(tokenizer, [f"{i:02d}]" for i in range(cfg.num_classes)])

    y_val = [s.label_id for s in val_s]
    y_test = [s.label_id for s in test_s]
    y_boolq = [s.label_id for s in boolq_s]
    y_tool_test = [BANKING77_TO_TOOL_ID[y] for y in y_test]

    variant_specs = [
        ("sft", "SFT-LoRA (Trie Eval)"),
        ("listwise_beta0", "Tree-Listwise (beta=0)"),
        ("listwise_kl_005", "Tree-Listwise + KL (beta=0.05)"),
        ("listwise_kl_020", "Tree-Listwise + KL (beta=0.20)"),
        ("listwise_random_neg", "Tree + RandomNeg + KL"),
        ("listwise_hard_neg", "Tree + HardNeg + KL"),
        ("listwise_order_perturb", "Tree + OrderPerturb + KL"),
    ]

    post_rows = []
    saved_probs = {}
    saved_val_probs = {}
    sft_gen_row = None
    sft_gen_preds = None

    print(f"Running Step 4 with ParallelTrieEngine (eval_batch_size={cfg.eval_batch_size}) on {device} ({dtype})")
    for ckpt_name, display_name in variant_specs:
        ckpt_dir = CHECKPOINTS_DIR / ckpt_name
        print(f"\nEvaluating {display_name} from {ckpt_dir}...")
        model = _load_peft_model(cfg.model_name, ckpt_dir, dtype, device)
        engine = ParallelTrieEngine(model, tokenizer, labels, trie, device, cfg.max_query_tokens)
        engine._get_prefix_state()

        val_p, val_lp = engine.predict_probs(val_s, batch_size=cfg.eval_batch_size)
        sync_device(device)
        t0 = time.perf_counter()
        test_p, test_lp = engine.predict_probs(test_s, batch_size=cfg.eval_batch_size)
        sync_device(device)
        lat_ms = (time.perf_counter() - t0) * 1000.0 / len(test_s)

        scaler = TemperatureScaler()
        t_opt = scaler.fit(val_lp, y_val)
        test_p_cal = scaler.transform(test_lp)
        ece_cal, bins_cal = expected_calibration_error(test_p_cal, y_test, n_bins=cfg.n_bins)

        gen_ppl = evaluate_general_ppl(model, tokenizer, device)
        bq_p, _ = evaluate_boolq_jev(model, tokenizer, boolq_s, device, batch_size=cfg.eval_batch_size)
        bq_acc = accuracy_score(y_boolq, np.argmax(bq_p, axis=1).tolist())

        row = summarize_classification(
            display_name, test_p, y_test, cfg.num_classes, confusable_classes, cfg.n_bins
        )
        row.update(
            {
                "ckpt": ckpt_name,
                "latency_batch32_ms": round(lat_ms, 2),
                "eval_batch_size": cfg.eval_batch_size,
                "temp_opt": round(t_opt, 3),
                "ece_after_temp": round(ece_cal, 4),
                "ece_bins_after_temp": bins_cal,
                "general_ppl": round(gen_ppl, 4),
                "boolq_acc": round(bq_acc, 4),
            }
        )
        post_rows.append(row)
        saved_probs[ckpt_name] = (test_p, test_p_cal)
        saved_val_probs[ckpt_name] = val_p
        print(
            f"  -> Acc={row['accuracy']:.2%}, MacF1={row['macro_f1']:.4f}, "
            f"ConfF1={row['confusable_f1']:.4f}, ECE={row['ece']:.4f}->{ece_cal:.4f} (T*={t_opt:.2f}), "
            f"Lat={lat_ms:.2f} ms, PPL={gen_ppl:.3f}, BoolQ={bq_acc:.2%}"
        )

        if ckpt_name == "sft":
            gen_eng = TextGenerativeEngine(model, tokenizer, labels, device, cfg.max_query_tokens)
            gen_eng._get_prefix_state()
            sync_device(device)
            tg = time.perf_counter()
            sft_gen_preds, sft_gen_stats = gen_eng.predict(test_s, batch_size=cfg.eval_batch_size, max_new_tokens=8)
            sync_device(device)
            sft_gen_lat = (time.perf_counter() - tg) * 1000.0 / len(test_s)
            sft_gen_row = {
                "method": "SFT-LoRA (Generative AR)",
                "accuracy": round(accuracy_score(y_test, sft_gen_preds), 4),
                "macro_f1": round(macro_f1_score(y_test, sft_gen_preds, cfg.num_classes), 4),
                "confusable_f1": round(
                    float(np.mean(per_class_f1(y_test, sft_gen_preds, cfg.num_classes)[confusable_classes])), 4
                ),
                "latency_batch32_ms": round(sft_gen_lat, 2),
                "gen_stats": sft_gen_stats,
            }
            print(
                f"  -> SFT Generative AR: Acc={sft_gen_row['accuracy']:.2%}, "
                f"Lat={sft_gen_lat:.2f} ms, Invalid={sft_gen_stats['invalid_or_oob_rate']:.2%}"
            )

        del model
        empty_device_cache(device)

    (RESULTS_DIR / "post_train_metrics.json").write_text(
        json.dumps(
            {
                "eval_engine": "ParallelTrieEngine",
                "eval_batch_size": cfg.eval_batch_size,
                "sft_generative_ar": sft_gen_row,
                "post_train_rows": post_rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # Persist per-sample predictions & probabilities (float32 for compact storage)
    npz_payload = {
        "y_val": np.asarray(y_val, dtype=np.int64),
        "y_test": np.asarray(y_test, dtype=np.int64),
        "sft_gen_preds": np.asarray(sft_gen_preds, dtype=np.int64) if sft_gen_preds is not None else np.array([], dtype=np.int64),
    }
    for ckpt_name, _ in variant_specs:
        npz_payload[f"{ckpt_name}_test_probs"] = saved_probs[ckpt_name][0].astype(np.float32)
        npz_payload[f"{ckpt_name}_test_probs_cal"] = saved_probs[ckpt_name][1].astype(np.float32)
        npz_payload[f"{ckpt_name}_val_probs"] = saved_val_probs[ckpt_name].astype(np.float32)
    np.savez_compressed(RESULTS_DIR / "post_train_predictions.npz", **npz_payload)

    # Paired statistical significance tests (McNemar exact + paired bootstrap 95% CIs)
    print("\nRunning paired statistical significance tests (McNemar + Bootstrap n=2000)...")
    preds_map = {
        f"{ckpt_name}": np.argmax(saved_probs[ckpt_name][0], axis=1)
        for ckpt_name, _ in variant_specs
    }
    preds_map["sft_trie"] = preds_map["sft"]
    if sft_gen_preds is not None:
        preds_map["sft_gen"] = np.asarray(sft_gen_preds, dtype=np.int64)

    sig_pairs = [
        ("sft_trie", "sft_gen"),
        ("listwise_beta0", "sft_trie"),
        ("listwise_kl_005", "sft_trie"),
        ("listwise_kl_005", "listwise_beta0"),
        ("listwise_random_neg", "sft_trie"),
        ("listwise_random_neg", "listwise_kl_005"),
        ("listwise_random_neg", "listwise_hard_neg"),
        ("listwise_hard_neg", "sft_trie"),
        ("listwise_order_perturb", "listwise_kl_005"),
    ]
    sig_results = []
    for a_key, b_key in sig_pairs:
        if a_key not in preds_map or b_key not in preds_map:
            continue
        mc = mcnemar_exact_test(y_test, preds_map[a_key], preds_map[b_key])
        bs = paired_bootstrap_test(
            y_test, preds_map[a_key], preds_map[b_key], num_classes=cfg.num_classes, n_bootstrap=2000, seed=cfg.seed
        )
        sig_results.append(
            {
                "comparison": f"{a_key} vs {b_key}",
                "model_a": a_key,
                "model_b": b_key,
                "mcnemar": mc,
                "bootstrap": bs,
            }
        )
        print(
            f"  {a_key:>22} vs {b_key:<18} | ΔAcc={mc['delta_acc']:+.4f} "
            f"95%CI=[{bs['acc_ci_low']:+.4f}, {bs['acc_ci_high']:+.4f}] | "
            f"ΔF1={bs['delta_macro_f1']:+.4f} | p={mc['p_value']:.4g} "
            f"({'SIG' if mc['significant_005'] else 'n.s.'})"
        )
    (RESULTS_DIR / "significance_tests.json").write_text(
        json.dumps({"n_test": len(y_test), "comparisons": sig_results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nRunning category order perturbation robustness evaluation...")
    rng = random.Random(cfg.seed + 99)
    order_subset = test_s[: cfg.order_eval_limit]
    y_order = [s.label_id for s in order_subset]
    perms = [list(range(cfg.num_classes))]
    for _ in range(3):
        p_idx = list(range(cfg.num_classes))
        rng.shuffle(p_idx)
        perms.append(p_idx)

    order_models = [
        ("base", "Base-Trie (Zero-Shot)"),
        ("listwise_kl_005", "Tree-Listwise + KL (Fixed Order)"),
        ("listwise_order_perturb", "Tree + OrderPerturb + KL"),
    ]
    order_results = []
    for ckpt_name, disp in order_models:
        if ckpt_name == "base":
            m = load_causal_lm(cfg.model_name, dtype, device)
            m.eval()
        else:
            m = _load_peft_model(cfg.model_name, CHECKPOINTS_DIR / ckpt_name, dtype, device)
        eng = ParallelTrieEngine(m, tokenizer, labels, trie, device, cfg.max_query_tokens)
        accs = []
        preds_per_perm = []
        for perm in perms:
            pr, _ = eng.predict_probs(order_subset, batch_size=cfg.eval_batch_size, permutation=perm)
            yp = np.argmax(pr, axis=1)
            accs.append(accuracy_score(y_order, yp.tolist()))
            preds_per_perm.append(yp)
        flip_rates = [
            float(np.mean(preds_per_perm[j] != preds_per_perm[0])) for j in range(1, len(perms))
        ]
        order_results.append(
            {
                "model": disp,
                "accs_per_order": [round(a, 4) for a in accs],
                "mean_acc": round(float(np.mean(accs)), 4),
                "std_acc": round(float(np.std(accs)), 4),
                "mean_flip_rate": round(float(np.mean(flip_rates)), 4),
            }
        )
        print(f"  {disp}: MeanAcc={order_results[-1]['mean_acc']:.2%}, FlipRate={order_results[-1]['mean_flip_rate']:.2%}")
        del m
        empty_device_cache(device)

    base_npz = np.load(RESULTS_DIR / "base_predictions.npz")
    base_tool_p = _map_77_probs_to_12_tools(base_npz["trie_probs"])
    sft_tool_p = _map_77_probs_to_12_tools(saved_probs["sft"][0])
    hn_uncal_tool_p = _map_77_probs_to_12_tools(saved_probs["listwise_hard_neg"][0])
    hn_cal_tool_p = _map_77_probs_to_12_tools(saved_probs["listwise_hard_neg"][1])

    agent_routing = {
        "num_tools": len(AGENT_TOOLS),
        "base_trie_tool_acc": round(accuracy_score(y_tool_test, np.argmax(base_tool_p, axis=1).tolist()), 4),
        "sft_tool_acc": round(accuracy_score(y_tool_test, np.argmax(sft_tool_p, axis=1).tolist()), 4),
        "hardneg_tool_acc": round(accuracy_score(y_tool_test, np.argmax(hn_cal_tool_p, axis=1).tolist()), 4),
        "risk_coverage_base": risk_coverage_curve(base_tool_p, y_tool_test),
        "risk_coverage_hardneg_uncal": risk_coverage_curve(hn_uncal_tool_p, y_tool_test),
        "risk_coverage_hardneg_cal": risk_coverage_curve(hn_cal_tool_p, y_tool_test),
    }

    (RESULTS_DIR / "bonus_and_robustness.json").write_text(
        json.dumps(
            {
                "order_perturbation": order_results,
                "agent_tool_routing": agent_routing,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    sft_p = saved_probs["sft"][0]
    kl_p = saved_probs["listwise_kl_005"][0]
    hn_p, hn_cal_p = saved_probs["listwise_hard_neg"]
    gen_preds = base_npz["gen_preds"].tolist()
    base_trie_p = base_npz["trie_probs"]

    f1_base = per_class_f1(y_test, np.argmax(base_trie_p, axis=1).tolist(), cfg.num_classes)
    f1_sft = per_class_f1(y_test, np.argmax(sft_p, axis=1).tolist(), cfg.num_classes)
    f1_hn = per_class_f1(y_test, np.argmax(hn_p, axis=1).tolist(), cfg.num_classes)

    cases = []
    for idx, s in enumerate(test_s):
        g = s.label_id
        if gen_preds[idx] != g and int(np.argmax(kl_p[idx])) == g:
            cases.append(
                {
                    "type": "gen_fail_trie_kl_win",
                    "sample_id": s.sample_id,
                    "text": s.text,
                    "gold": labels[g],
                    "base_gen_pred": labels[gen_preds[idx]],
                    "base_trie_top1": labels[int(np.argmax(base_trie_p[idx]))],
                    "kl_top1": labels[g],
                    "kl_conf": round(float(np.max(kl_p[idx])), 4),
                }
            )
            if len(cases) >= 2:
                break

    for idx, s in enumerate(test_s):
        g = s.label_id
        sft_pred = int(np.argmax(sft_p[idx]))
        hn_pred = int(np.argmax(hn_p[idx]))
        if sft_pred != g and hn_pred == g and g in confusable_classes:
            cases.append(
                {
                    "type": "sft_confused_hardneg_fixed",
                    "sample_id": s.sample_id,
                    "text": s.text,
                    "gold": labels[g],
                    "sft_pred": labels[sft_pred],
                    "sft_conf": round(float(np.max(sft_p[idx])), 4),
                    "hardneg_pred": labels[hn_pred],
                    "hardneg_conf": round(float(np.max(hn_p[idx])), 4),
                }
            )
            if len([c for c in cases if c["type"] == "sft_confused_hardneg_fixed"]) >= 2:
                break

    for idx, s in enumerate(test_s):
        top2 = np.argsort(-hn_cal_p[idx])[:2]
        p1, p2 = float(hn_cal_p[idx, top2[0]]), float(hn_cal_p[idx, top2[1]])
        if 0.35 <= p1 <= 0.65 and p2 >= 0.22 and s.label_id in (int(top2[0]), int(top2[1])):
            cases.append(
                {
                    "type": "calibrated_ambiguous_top2",
                    "sample_id": s.sample_id,
                    "text": s.text,
                    "gold": labels[s.label_id],
                    "top1": f"{labels[int(top2[0])]} ({p1:.3f})",
                    "top2": f"{labels[int(top2[1])]} ({p2:.3f})",
                }
            )
            if len([c for c in cases if c["type"] == "calibrated_ambiguous_top2"]) >= 2:
                break

    top12_conf = confusable_classes[:12]
    cm12 = np.zeros((12, 12), dtype=int)
    cm12_sft = np.zeros((12, 12), dtype=int)
    hn_preds_all = np.argmax(hn_p, axis=1)
    sft_preds_all = np.argmax(sft_p, axis=1)
    idx_map12 = {c: j for j, c in enumerate(top12_conf)}
    for yt_i, yp_hn, yp_sft in zip(y_test, hn_preds_all, sft_preds_all):
        if yt_i in idx_map12 and yp_hn in idx_map12:
            cm12[idx_map12[yt_i], idx_map12[int(yp_hn)]] += 1
        if yt_i in idx_map12 and yp_sft in idx_map12:
            cm12_sft[idx_map12[yt_i], idx_map12[int(yp_sft)]] += 1

    (RESULTS_DIR / "case_studies.json").write_text(
        json.dumps(
            {
                "cases": cases,
                "confusable_class_f1": [
                    {
                        "class_id": int(c),
                        "label": labels[int(c)],
                        "base_f1": round(float(f1_base[c]), 4),
                        "sft_f1": round(float(f1_sft[c]), 4),
                        "hardneg_f1": round(float(f1_hn[c]), 4),
                    }
                    for c in confusable_classes
                ],
                "top12_confusable_labels": [labels[int(c)] for c in top12_conf],
                "cm12_sft": cm12_sft.tolist(),
                "cm12_hardneg": cm12.tolist(),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print("\nSaved post_train_metrics.json, bonus_and_robustness.json, and case_studies.json.")


if __name__ == "__main__":
    main()
