"""Stage B2 comprehensive evaluation, validation selection, ablations, significance & report."""

import json
import random
import sys
import time
from pathlib import Path

WORK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORK / "src"))

import numpy as np
from peft import PeftModel
from transformers import AutoTokenizer

from config import CHECKPOINTS_DIR, ExperimentConfig
from data import (
    AGENT_TOOLS,
    BANKING77_TO_TOOL_ID,
    build_shared_prefix_text,
    load_banking77_splits,
    load_boolq_val,
)
from device_utils import empty_device_cache, get_device_and_dtype, load_causal_lm, sync_device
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
    mcnemar_exact_test,
    paired_bootstrap_test,
    risk_coverage_curve,
    summarize_classification,
)
from trie import CandidateTrie

OUT = WORK / "stage_b2_results"
B2_MODELS = [
    ("b2_allbranch_hardneg_4556", "B2: AllBranch HardNeg+KL (4,556)"),
    ("b2_full_tree_kl", "B2: Full Tree-Listwise+KL (9,003)"),
    ("b2_full_allbranch_hardneg_kl", "B2: Full AllBranch HardNeg+KL (9,003)"),
    ("b2_full_allbranch_hardneg_kl_mlp", "B2: Full AllBranch HardNeg+KL+MLP (9,003, 3ep)"),
    ("b2_order_curriculum_kl", "B2: Full OrderCurriculum+KL (9,003)"),
]


def _load_peft(base_name: str, ckpt_dir: Path, dtype, device):
    base = load_causal_lm(base_name, dtype, device)
    model = PeftModel.from_pretrained(base, str(ckpt_dir)).to(device)
    model.eval()
    return model


def _map_77_to_12(probs_77: np.ndarray) -> np.ndarray:
    tp = np.zeros((probs_77.shape[0], len(AGENT_TOOLS)), dtype=np.float64)
    for cid, tid in BANKING77_TO_TOOL_ID.items():
        tp[:, tid] += probs_77[:, cid]
    tp /= np.sum(tp, axis=1, keepdims=True)
    return tp


def _cyclic_predict_probs(engine: ParallelTrieEngine, samples, num_rotations: int, batch_size: int, base_perm=None):
    k = len(engine.labels)
    order = list(base_perm) if base_perm is not None else list(range(k))
    step = max(1, k // num_rotations)
    acc_p = np.zeros((len(samples), k), dtype=np.float64)
    for r in range(num_rotations):
        shift = (r * step) % k
        perm = [order[(i + shift) % k] for i in range(k)]
        p, _ = engine.predict_probs(samples, batch_size=batch_size, permutation=perm)
        acc_p += p
    acc_p /= num_rotations
    acc_p /= np.sum(acc_p, axis=1, keepdims=True)
    return acc_p


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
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
    y_tool_test = np.asarray([BANKING77_TO_TOOL_ID[int(y)] for y in y_test], dtype=np.int64)

    base_info = json.loads((WORK / "results" / "baselines_metrics.json").read_text(encoding="utf-8"))
    confusable_classes = base_info["confusable_classes"]

    # Load Stage A & Stage B1 references
    stage_a = np.load(WORK / "results" / "stage_a_reference" / "post_train_predictions.npz")
    b1_val = np.load(WORK / "stage_b_results" / "b_full_sft_val_probs.npz")
    b1_test = np.load(WORK / "stage_b_results" / "b_full_sft_test_probs.npz")
    b1_test_cal = np.load(WORK / "stage_b_results" / "b_full_sft_test_probs_cal.npz")
    b1_extra = json.loads((WORK / "stage_b_results" / "stage_b_extra_metrics.json").read_text(encoding="utf-8"))
    b1_primary = json.loads((WORK / "stage_b_results" / "stage_b_primary_results.json").read_text(encoding="utf-8"))

    # Phase 1: Validation Leaderboard (strictly 1,000 val)
    print(f"=== Phase 1: Validation Evaluation (n=1,000, bs={cfg.eval_batch_size}) ===", flush=True)
    val_probs = {
        "stage_a_sft": stage_a["sft_val_probs"].astype(np.float64),
        "stage_a_kl005": stage_a["listwise_kl_005_val_probs"].astype(np.float64),
        "stage_a_randneg": stage_a["listwise_random_neg_val_probs"].astype(np.float64),
        "stage_a_hardneg": stage_a["listwise_hard_neg_val_probs"].astype(np.float64),
        "stage_a_order_perturb": stage_a["listwise_order_perturb_val_probs"].astype(np.float64),
        "b_full_sft": b1_val["probs"].astype(np.float64),
    }
    b2_val_raw = {}
    b2_metrics = []
    b2_test_probs = {}
    b2_test_probs_cal = {}

    for ckpt, disp in B2_MODELS:
        ckpt_dir = CHECKPOINTS_DIR / ckpt
        if not (ckpt_dir / "adapter_config.json").exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_dir}")
        print(f"\nEvaluating {disp} ({ckpt})...", flush=True)
        model = _load_peft(cfg.model_name, ckpt_dir, dtype, device)
        eng = ParallelTrieEngine(model, tok, labels, trie, device, cfg.max_query_tokens)
        eng._get_prefix_state()

        vp, vlp = eng.predict_probs(val_s, batch_size=cfg.eval_batch_size)
        val_acc = float((vp.argmax(1) == y_val).mean())
        val_probs[ckpt] = vp
        b2_val_raw[ckpt] = (vp, vlp)
        np.savez_compressed(OUT / f"{ckpt}_val_probs.npz", probs=vp.astype(np.float32), log_probs=vlp.astype(np.float32), y=y_val)

        # Phase 2 metrics for pre-registered ablation table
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
        bq_pos_rate = float(bq_pred.mean())
        bq_mean_p1 = float(bq_p[:, 1].mean())

        row = summarize_classification(disp, tp, y_test.tolist(), cfg.num_classes, confusable_classes, cfg.n_bins)
        row.update(
            {
                "ckpt": ckpt,
                "val_acc": round(val_acc, 4),
                "latency_ms": round(lat_ms, 2),
                "temp_opt": round(float(t_opt), 3),
                "ece_after_temp": round(float(ece_cal), 4),
                "ece_bins_after_temp": bins_cal,
                "general_ppl": round(float(gen_ppl), 4),
                "boolq_acc": round(bq_acc, 4),
                "boolq_pred_1_rate": round(bq_pos_rate, 4),
                "boolq_mean_p1": round(bq_mean_p1, 4),
            }
        )
        b2_metrics.append(row)
        b2_test_probs[ckpt] = tp
        b2_test_probs_cal[ckpt] = tp_cal
        np.savez_compressed(
            OUT / f"{ckpt}_test_probs.npz",
            probs=tp.astype(np.float32),
            probs_cal=tp_cal.astype(np.float32),
            log_probs=tlp.astype(np.float32),
            y=y_test,
        )
        print(
            f"  -> Val={val_acc:.2%} | Test={row['accuracy']:.2%} | MacF1={row['macro_f1']:.4f} | "
            f"ConfF1={row['confusable_f1']:.4f} | ECE={row['ece']:.4f}->{ece_cal:.4f} (T*={t_opt:.2f}) | "
            f"PPL={gen_ppl:.3f} | BoolQ={bq_acc:.2%} (p1_pred={bq_pos_rate:.1%}) | Lat={lat_ms:.2f} ms",
            flush=True,
        )
        del model, eng
        empty_device_cache(device)

    # Validation leaderboard (single models + simple ensembles)
    val_board = {k: round(float((v.argmax(1) == y_val).mean()), 4) for k, v in val_probs.items()}
    ens_pair_val = 0.5 * val_probs["b2_full_allbranch_hardneg_kl_mlp"] + 0.5 * val_probs["b2_full_allbranch_hardneg_kl"]
    ens_tri_val = (
        val_probs["b2_full_allbranch_hardneg_kl_mlp"]
        + val_probs["b2_full_allbranch_hardneg_kl"]
        + val_probs["b2_full_tree_kl"]
    ) / 3.0
    val_board["ens_mlp+hn_kl"] = round(float((ens_pair_val.argmax(1) == y_val).mean()), 4)
    val_board["ens_mlp+hn_kl+tree_kl"] = round(float((ens_tri_val.argmax(1) == y_val).mean()), 4)
    (OUT / "val_leaderboard.json").write_text(json.dumps(val_board, indent=2), encoding="utf-8")

    single_b2_names = [m[0] for m in B2_MODELS]
    best_b2_single = max(single_b2_names, key=lambda k: val_board[k])
    print(f"\nValidation-selected best single B2 model: {best_b2_single} (val_acc={val_board[best_b2_single]:.2%})", flush=True)

    # Also compute test metric for simple B2 ensemble (reported clearly as Ensemble)
    ens_pair_test = 0.5 * b2_test_probs["b2_full_allbranch_hardneg_kl_mlp"] + 0.5 * b2_test_probs["b2_full_allbranch_hardneg_kl"]
    ens_tri_test = (
        b2_test_probs["b2_full_allbranch_hardneg_kl_mlp"]
        + b2_test_probs["b2_full_allbranch_hardneg_kl"]
        + b2_test_probs["b2_full_tree_kl"]
    ) / 3.0
    ens_pair_row = summarize_classification("B2 Ensemble: MLP+HardNegKL", ens_pair_test, y_test.tolist(), cfg.num_classes, confusable_classes, cfg.n_bins)
    ens_tri_row = summarize_classification("B2 Ensemble: MLP+HardNegKL+TreeKL", ens_tri_test, y_test.tolist(), cfg.num_classes, confusable_classes, cfg.n_bins)
    ens_pair_row["val_acc"] = val_board["ens_mlp+hn_kl"]
    ens_tri_row["val_acc"] = val_board["ens_mlp+hn_kl+tree_kl"]

    # Phase 3: 4-Permutation Order Perturbation Robustness (same seed+99 permutations as Stage A!)
    print("\n=== Phase 3: Category Order Perturbation Robustness (500 test x 4 perms) ===", flush=True)
    rng = random.Random(cfg.seed + 99)
    order_subset = test_s[: cfg.order_eval_limit]
    y_order = [s.label_id for s in order_subset]
    perms = [list(range(cfg.num_classes))]
    for _ in range(3):
        p_idx = list(range(cfg.num_classes))
        rng.shuffle(p_idx)
        perms.append(p_idx)

    order_results = []
    for ckpt_name, disp, use_cyclic in [
        ("b_full_sft", "B1: b_full_sft (Fixed Order)", False),
        ("b2_full_tree_kl", "B2: Full Tree-Listwise+KL (Fixed Order)", False),
        ("b2_order_curriculum_kl", "B2: OrderCurriculum+KL (Single Pass)", False),
        ("b2_order_curriculum_kl", "B2: OrderCurriculum+KL (Cyclic-4)", True),
    ]:
        model = _load_peft(cfg.model_name, CHECKPOINTS_DIR / ckpt_name, dtype, device)
        eng = ParallelTrieEngine(model, tok, labels, trie, device, cfg.max_query_tokens)
        accs, preds_per_perm = [], []
        for perm in perms:
            if use_cyclic:
                pr = _cyclic_predict_probs(eng, order_subset, num_rotations=4, batch_size=cfg.eval_batch_size, base_perm=perm)
            else:
                pr, _ = eng.predict_probs(order_subset, batch_size=cfg.eval_batch_size, permutation=perm)
            yp = np.argmax(pr, axis=1)
            accs.append(accuracy_score(y_order, yp.tolist()))
            preds_per_perm.append(yp)
        flips = [float(np.mean(preds_per_perm[j] != preds_per_perm[0])) for j in range(1, len(perms))]
        order_results.append(
            {
                "model": disp,
                "accs_per_order": [round(a, 4) for a in accs],
                "mean_acc": round(float(np.mean(accs)), 4),
                "std_acc": round(float(np.std(accs)), 4),
                "mean_flip_rate": round(float(np.mean(flips)), 4),
            }
        )
        print(
            f"  {disp:42s} | Perms={[round(a*100,1) for a in accs]} | "
            f"Mean={np.mean(accs):.2%} | Std={np.std(accs):.2%} | Flip={np.mean(flips):.2%}",
            flush=True,
        )
        del model, eng
        empty_device_cache(device)

    # Phase 4: 3-Level Prompt-Alignment Control (Generative AR vs ParallelTrie) on winning B2 single model
    print(f"\n=== Phase 4: 3-Level Prompt-Alignment Control on {best_b2_single} ===", flush=True)
    champ_model = _load_peft(cfg.model_name, CHECKPOINTS_DIR / best_b2_single, dtype, device)
    # Level 1: Original mismatched prompt (different system prompt + no 'Best answer: [')
    g_mis = TextGenerativeEngine(champ_model, tok, labels, device, cfg.max_query_tokens)
    p_mis, st_mis = g_mis.predict(test_s, batch_size=cfg.eval_batch_size, max_new_tokens=8)
    # Level 2: Trigger-matched suffix only (original mismatched system prompt + 'Best answer: [')
    g_trig = TextGenerativeEngine(champ_model, tok, labels, device, cfg.max_query_tokens)
    g_trig.gen_tail_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nBest answer: [", add_special_tokens=False)
    p_trig, st_trig = g_trig.predict(test_s, batch_size=cfg.eval_batch_size, max_new_tokens=4)
    # Level 3: 100% prompt-matched (exact shared prefix + exact 'Best answer: [' suffix)
    g_exact = TextGenerativeEngine(champ_model, tok, labels, device, cfg.max_query_tokens)
    g_exact.gen_prefix_text = build_shared_prefix_text(labels)
    g_exact.gen_tail_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nBest answer: [", add_special_tokens=False)
    g_exact._prefix_state = None
    sync_device(device)
    t_ar = time.perf_counter()
    p_exact, st_exact = g_exact.predict(test_s, batch_size=cfg.eval_batch_size, max_new_tokens=4)
    sync_device(device)
    ar_exact_ms = (time.perf_counter() - t_ar) * 1000.0 / len(test_s)
    del champ_model
    empty_device_cache(device)

    champ_trie_pred = b2_test_probs[best_b2_single].argmax(1)
    prompt_control = {
        "model": best_b2_single,
        "mismatched_gen_ar": {"acc": round(float((np.asarray(p_mis) == y_test).mean()), 4), "stats": st_mis},
        "trigger_only_gen_ar": {"acc": round(float((np.asarray(p_trig) == y_test).mean()), 4), "stats": st_trig},
        "exact_prompt_gen_ar": {
            "acc": round(float((np.asarray(p_exact) == y_test).mean()), 4),
            "latency_ms": round(ar_exact_ms, 2),
            "stats": st_exact,
        },
        "parallel_trie": {
            "acc": round(float((champ_trie_pred == y_test).mean()), 4),
            "diff_vs_exact_ar": int(np.sum(champ_trie_pred != np.asarray(p_exact))),
            "mcnemar_vs_exact_ar": mcnemar_exact_test(y_test.tolist(), champ_trie_pred.tolist(), p_exact),
        },
    }
    print("Prompt Control:", json.dumps(prompt_control, indent=2), flush=True)

    # Phase 5: 12-API Agent Tool Routing Risk-Coverage
    print("\n=== Phase 5: 12-API Agent Tool Routing Risk-Coverage ===", flush=True)
    sa_hn_cal_tool = _map_77_to_12(stage_a["listwise_hard_neg_test_probs_cal"])
    b1_cal_tool = _map_77_to_12(b1_test_cal["probs_cal"])
    b2_cal_tool = _map_77_to_12(b2_test_probs_cal[best_b2_single])
    agent_routing = {
        "champion_model": best_b2_single,
        "stage_a_hardneg_tool_acc": round(float((sa_hn_cal_tool.argmax(1) == y_tool_test).mean()), 4),
        "b_full_sft_tool_acc": round(float((b1_cal_tool.argmax(1) == y_tool_test).mean()), 4),
        "b2_champion_tool_acc": round(float((b2_cal_tool.argmax(1) == y_tool_test).mean()), 4),
        "rc_stage_a_hardneg_cal": risk_coverage_curve(sa_hn_cal_tool, y_tool_test.tolist()),
        "rc_b_full_sft_cal": risk_coverage_curve(b1_cal_tool, y_tool_test.tolist()),
        "rc_b2_champion_cal": risk_coverage_curve(b2_cal_tool, y_tool_test.tolist()),
    }
    print(
        f"  Tool Acc: Stage A HardNeg={agent_routing['stage_a_hardneg_tool_acc']:.2%} | "
        f"B1 b_full_sft={agent_routing['b_full_sft_tool_acc']:.2%} | "
        f"B2 {best_b2_single}={agent_routing['b2_champion_tool_acc']:.2%}",
        flush=True,
    )

    # Phase 6: Paired Statistical Significance Tests (n=3,080)
    print("\n=== Phase 6: Paired Significance Tests (McNemar + Bootstrap n=2000) ===", flush=True)
    preds = {
        "stage_a_sft": stage_a["sft_test_probs"].argmax(1),
        "stage_a_kl005": stage_a["listwise_kl_005_test_probs"].argmax(1),
        "stage_a_randneg": stage_a["listwise_random_neg_test_probs"].argmax(1),
        "stage_a_hardneg": stage_a["listwise_hard_neg_test_probs"].argmax(1),
        "stage_a_order_perturb": stage_a["listwise_order_perturb_test_probs"].argmax(1),
        "b_full_sft": b1_test["probs"].argmax(1),
        "b2_ens_pair": ens_pair_test.argmax(1),
        "b2_ens_tri": ens_tri_test.argmax(1),
    }
    for ckpt, _ in B2_MODELS:
        preds[ckpt] = b2_test_probs[ckpt].argmax(1)

    pairs = [
        ("b2_allbranch_hardneg_4556", "stage_a_sft"),
        ("b2_allbranch_hardneg_4556", "stage_a_hardneg"),
        ("b2_allbranch_hardneg_4556", "stage_a_randneg"),
        ("b2_full_tree_kl", "b_full_sft"),
        ("b2_full_tree_kl", "stage_a_kl005"),
        ("b2_full_allbranch_hardneg_kl", "b_full_sft"),
        ("b2_full_allbranch_hardneg_kl", "b2_full_tree_kl"),
        ("b2_full_allbranch_hardneg_kl_mlp", "b_full_sft"),
        ("b2_full_allbranch_hardneg_kl_mlp", "b2_full_allbranch_hardneg_kl"),
        ("b2_full_allbranch_hardneg_kl_mlp", "stage_a_sft"),
        ("b2_full_allbranch_hardneg_kl_mlp", "stage_a_randneg"),
        ("b2_order_curriculum_kl", "stage_a_order_perturb"),
        ("b2_order_curriculum_kl", "b_full_sft"),
        ("b2_ens_pair", "b_full_sft"),
        ("b2_ens_tri", "b_full_sft"),
    ]
    sig_list = []
    for a_k, b_k in pairs:
        mc = mcnemar_exact_test(y_test.tolist(), preds[a_k].tolist(), preds[b_k].tolist())
        bs = paired_bootstrap_test(y_test.tolist(), preds[a_k].tolist(), preds[b_k].tolist(), 77, 2000, cfg.seed)
        sig_list.append({"comparison": f"{a_k} vs {b_k}", "model_a": a_k, "model_b": b_k, "mcnemar": mc, "bootstrap": bs})
        print(
            f"  {a_k:>32} vs {b_k:<24} | ΔAcc={mc['delta_acc']*100:+.2f}pp "
            f"[{bs['acc_ci_low']*100:+.2f},{bs['acc_ci_high']*100:+.2f}] | p={mc['p_value']:.4g} "
            f"({'SIG' if mc['significant_005'] else 'n.s.'})",
            flush=True,
        )

    summary = {
        "best_b2_single": best_b2_single,
        "val_leaderboard": val_board,
        "b1_full_sft_ref": {
            "val_acc": b1_primary["validation_selection"]["b_full_sft_val"],
            "accuracy": b1_primary["full_sft_metrics"]["accuracy"],
            "macro_f1": b1_primary["full_sft_metrics"]["macro_f1"],
            "confusable_f1": b1_primary["full_sft_metrics"]["confusable_f1"],
            "ece": b1_primary["full_sft_metrics"]["ece"],
            "ece_after_temp": b1_primary["full_sft_metrics"]["ece_after_temp"],
            "nll": b1_primary["full_sft_metrics"]["nll"],
            "brier": b1_primary["full_sft_metrics"]["brier"],
            "general_ppl": round(b1_extra["general_ppl"], 4),
            "boolq_acc": round(b1_extra["boolq_acc"], 4),
            "boolq_pred_1_rate": 0.022,
            "latency_ms": round(b1_extra["parallel_test_ms_per_sample"], 2),
        },
        "b2_metrics": b2_metrics,
        "b2_ensembles": [ens_pair_row, ens_tri_row],
        "order_perturbation": order_results,
        "prompt_alignment_control": prompt_control,
        "agent_routing": agent_routing,
        "significance_tests": sig_list,
    }
    (OUT / "stage_b2_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write Markdown report
    _write_markdown_report(summary)
    print(f"\nSaved {OUT / 'stage_b2_summary.json'} and {WORK / 'STAGE_B2_REPORT.md'}", flush=True)


def _write_markdown_report(s: dict) -> None:
    b1 = s["b1_full_sft_ref"]
    lines = [
        "# 阶段 B2 实验报告：全分支单次前向树训练、Query-Context KL、二阶段语义困难负例与课程顺序鲁棒",
        "",
        "- **工作区**：`/home/chilia/nlp/code/test/stage_b2_work`（独立于 `git_src`、`stage_a_work`、`stage_b_work`）",
        "- **硬件**：NVIDIA GeForce RTX 4060 Laptop 8GB（`micro_batch_size=8 × grad_accum=2`，等效 `batch_size=16`，零 WDDM 换页）",
        "- **验证选型最优单模型**：`" + s["best_b2_single"] + "`（Val Acc = `" + f"{s['val_leaderboard'][s['best_b2_single']]*100:.2f}%" + "`）",
        "",
        "## 1. 核心算法修复",
        "",
        "1. **1-Pass 全分支 4D 树掩码训练**：将 Stage A 推理端验证的 4D 树注意力引入训练期（`src/trainer.py`），一次前向直接获得全部 77 类精确可微 $\\log P_{\\text{Trie}}(y \\mid x)$，彻底修复旧版 `sub_trie.path_loss` 对**跨十位桶困难负例**缺少 Depth-1 梯度及桶间计数畸变的问题。",
        "2. **Query-Context 预缓存 KL 正则化 + `eval()` 前缀刷新**：锚点扩展为 **最后 4 个真实客户查询 token + 3 个非决策模板 token**（严格排除决策根 `' ['`），并预先缓存冻结基座 Top-256 + 精确尾桶分布（实测误差 `0.0039`）；同时修复训练期 `model.train()` 下缓存前缀 KV 冻结随机 Dropout 掩码的 bug。",
        "3. **二阶段语义困难负例**：分别基于 4,556 SFT（`hard_neg_map_sft.json`，与零样本重合 `4.55/15`）和全量 `b_full_sft`（`hard_neg_map_full_sft.json`，与零样本重合 `4.44/15`）验证集概率挖掘真实语义混淆负例。",
        "4. **课程式顺序扰动训练（Curriculum OrderPerturb）**：Epoch 1 采用 60% 标准序 / 20% 循环移位 / 20% 全随机置换，Epoch 2 采用 40% / 20% / 40%，叠加全分支树损失与在线 Query-Context KL。",
        "",
        "## 2. BANKING77 3,080 测试集主结果（含通用 PPL 与 BoolQ 坍塌修复验证）",
        "",
        "| 模型 | Val | Test Acc | Mac-F1 | Conf-F1 | ECE (原→校) | NLL | PPL | BoolQ (p1预测率) | Lat (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: |",
        f"| B1 `b_full_sft` (9,003, 无KL) | {b1['val_acc']*100:.2f}% | {b1['accuracy']*100:.2f}% | {b1['macro_f1']:.4f} | {b1['confusable_f1']:.4f} | {b1['ece']:.4f}→{b1['ece_after_temp']:.4f} | {b1['nll']:.4f} | {b1['general_ppl']:.2f} | {b1['boolq_acc']*100:.1f}% ({b1['boolq_pred_1_rate']*100:.1f}%) | {b1['latency_ms']:.2f} |",
    ]
    for r in s["b2_metrics"]:
        lines.append(
            f"| `{r['ckpt']}` | {r['val_acc']*100:.2f}% | **{r['accuracy']*100:.2f}%** | {r['macro_f1']:.4f} | "
            f"{r['confusable_f1']:.4f} | {r['ece']:.4f}→{r['ece_after_temp']:.4f} | {r['nll']:.4f} | "
            f"{r['general_ppl']:.2f} | **{r['boolq_acc']*100:.1f}%** ({r['boolq_pred_1_rate']*100:.1f}%) | {r['latency_ms']:.2f} |"
        )
    for e in s["b2_ensembles"]:
        lines.append(
            f"| _{e['method']}_ | {e['val_acc']*100:.2f}% | **{e['accuracy']*100:.2f}%** | {e['macro_f1']:.4f} | "
            f"{e['confusable_f1']:.4f} | {e['ece']:.4f} | {e['nll']:.4f} | — | — | — |"
        )

    lines.extend([
        "",
        "## 3. 候选顺序扰动鲁棒性（500 测试样本 × 4 组置换）",
        "",
        "| 模型 | 各序 Acc (%) | 均值 Acc | 标准差 | 翻转率 |",
        "| :--- | :---: | ---: | ---: | ---: |",
    ])
    for o in s["order_perturbation"]:
        ps = " / ".join(f"{a*100:.1f}" for a in o["accs_per_order"])
        lines.append(
            f"| `{o['model']}` | {ps} | **{o['mean_acc']*100:.2f}%** | {o['std_acc']*100:.2f}% | **{o['mean_flip_rate']*100:.2f}%** |"
        )

    pc = s["prompt_alignment_control"]
    lines.extend([
        "",
        f"## 4. 三层 Prompt 对齐对照（`{pc['model']}`, n=3,080）",
        "",
        f"- 原始不对齐 Generative AR（无 trigger、不同 system prompt）：**`{pc['mismatched_gen_ar']['acc']*100:.2f}%`**",
        f"- 仅对齐后缀 trigger（`Best answer: [`）：**`{pc['trigger_only_gen_ar']['acc']*100:.2f}%`**",
        f"- 100% 严格对齐 Prompt 的 Greedy AR：**`{pc['exact_prompt_gen_ar']['acc']*100:.2f}%`**（`{pc['exact_prompt_gen_ar']['latency_ms']:.2f} ms/条`）",
        f"- `ParallelTrie` 精确路径联合概率：**`{pc['parallel_trie']['acc']*100:.2f}%`**（分歧 `{pc['parallel_trie']['diff_vs_exact_ar']}` 条，McNemar `p = {pc['parallel_trie']['mcnemar_vs_exact_ar']['p_value']:.4g}`）",
        "",
        "## 5. 12 类客服 API 工具路由 BONUS（校准后概率）",
        "",
        f"- Stage A `HardNeg`：`{s['agent_routing']['stage_a_hardneg_tool_acc']*100:.2f}%`",
        f"- Stage B1 `b_full_sft`：`{s['agent_routing']['b_full_sft_tool_acc']*100:.2f}%`",
        f"- **Stage B2 `{s['agent_routing']['champion_model']}`**：**`{s['agent_routing']['b2_champion_tool_acc']*100:.2f}%`**",
        "",
        "## 6. 配对统计显著性检验（McNemar + Bootstrap n=2000）",
        "",
        "| 对比 (A vs B) | ΔAcc | 95% Bootstrap CI | n10 / n01 | McNemar p | 显著 (α=0.05) |",
        "| :--- | ---: | :---: | :---: | ---: | :---: |",
    ])
    for c in s["significance_tests"]:
        mc, bs = c["mcnemar"], c["bootstrap"]
        lines.append(
            f"| `{c['comparison']}` | {mc['delta_acc']*100:+.2f} pp | "
            f"[{bs['acc_ci_low']*100:+.2f}, {bs['acc_ci_high']*100:+.2f}] | "
            f"{mc['n_a_only_correct']} / {mc['n_b_only_correct']} | `{mc['p_value']:.4g}` | "
            f"{'**YES**' if mc['significant_005'] else 'no'} |"
        )

    (WORK / "STAGE_B2_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
