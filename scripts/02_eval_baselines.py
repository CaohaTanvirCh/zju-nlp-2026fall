"""Step 2: Evaluate Base Qwen3-0.6B baselines (Generative vs Trie vs AnyJev + Latency Benchmark)."""

import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
from transformers import AutoTokenizer

from config import ExperimentConfig, RESULTS_DIR
from data import load_banking77_splits, load_boolq_val
from device_utils import get_device_and_dtype, load_causal_lm, sync_device
from engine import (
    AnyJevCalibrator,
    CachedTrieEngine,
    ParallelTrieEngine,
    TextGenerativeEngine,
    UncachedTrieEngine,
    evaluate_boolq_jev,
    evaluate_general_ppl,
)
from metrics import (
    TemperatureScaler,
    accuracy_score,
    macro_f1_score,
    summarize_classification,
)
from trainer import find_top_confusable_classes, mine_hard_negatives_from_probs
from trie import CandidateTrie


def main() -> None:
    cfg = ExperimentConfig()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device, dtype = get_device_and_dtype()
    cfg.configure_for_device(device.type)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = load_causal_lm(cfg.model_name, dtype, device)
    model.eval()

    _, val_s, test_s, labels = load_banking77_splits(cfg.val_size, cfg.seed)
    boolq_s = load_boolq_val(cfg.boolq_eval_limit)
    trie = CandidateTrie.from_tokenizer(tokenizer, [f"{i:02d}]" for i in range(cfg.num_classes)])

    y_val = [s.label_id for s in val_s]
    y_test = [s.label_id for s in test_s]

    parallel_engine = ParallelTrieEngine(model, tokenizer, labels, trie, device, cfg.max_query_tokens)
    parallel_engine._get_prefix_state()
    cached_engine = CachedTrieEngine(model, tokenizer, labels, trie, device, cfg.max_query_tokens)
    cached_engine._get_prefix_state()

    print(f"Using eval_batch_size={cfg.eval_batch_size} on {device} ({dtype})")
    print("Evaluating Base-Trie (ParallelTrieEngine) on validation split (1,000 samples)...")
    val_p, val_lp = parallel_engine.predict_probs(val_s, batch_size=cfg.eval_batch_size)
    confusable_classes = find_top_confusable_classes(val_p, y_val, cfg.num_classes, cfg.top_confusable_k)
    hard_neg_map = mine_hard_negatives_from_probs(val_p, y_val, cfg.num_classes, cfg.hard_neg_k)

    prior_vec = AnyJevCalibrator.estimate_prior(parallel_engine)
    best_alpha = AnyJevCalibrator.tune_prior_alpha(val_p, y_val, prior_vec)
    print(f"Tuned AnyJev prior alpha={best_alpha}, top confusable={confusable_classes[:8]}")

    print("Evaluating Base-Trie (ParallelTrieEngine) on full 3,080 test samples...")
    sync_device(device)
    t0 = time.perf_counter()
    test_p, test_lp = parallel_engine.predict_probs(test_s, batch_size=cfg.eval_batch_size)
    sync_device(device)
    parallel_batch_lat = (time.perf_counter() - t0) * 1000.0 / len(test_s)

    base_trie_row = summarize_classification(
        "Base-Trie (Zero-Shot)", test_p, y_test, cfg.num_classes, confusable_classes, cfg.n_bins
    )
    base_trie_row["latency_batch32_ms"] = round(parallel_batch_lat, 2)

    t_scaler = TemperatureScaler()
    t_opt = t_scaler.fit(val_lp, y_val)
    test_p_temp = t_scaler.transform(test_lp)
    base_temp_row = summarize_classification(
        "Base-Trie + TempCalib", test_p_temp, y_test, cfg.num_classes, confusable_classes, cfg.n_bins
    )
    base_temp_row["temperature"] = round(t_opt, 3)
    base_temp_row["latency_batch32_ms"] = round(parallel_batch_lat, 2)

    test_p_prior, _ = AnyJevCalibrator.apply_prior_division(test_p, prior_vec, best_alpha)
    base_prior_row = summarize_classification(
        f"Base-AnyJev (Prior a={best_alpha})", test_p_prior, y_test, cfg.num_classes, confusable_classes, cfg.n_bins
    )
    base_prior_row["latency_batch32_ms"] = round(parallel_batch_lat, 2)

    print("Evaluating AnyJev Cyclic-4 Rotation (ParallelTrieEngine) on full 3,080 test samples...")
    sync_device(device)
    t1 = time.perf_counter()
    test_p_cyc, _ = AnyJevCalibrator.predict_cyclic_rotation(
        parallel_engine, test_s, num_rotations=4, batch_size=cfg.eval_batch_size
    )
    sync_device(device)
    cyc_lat = (time.perf_counter() - t1) * 1000.0 / len(test_s)
    test_p_cyc_prior, _ = AnyJevCalibrator.apply_prior_division(test_p_cyc, prior_vec, best_alpha)
    base_cyc_row = summarize_classification(
        "Base-AnyJev (Cyclic-4 + Prior)", test_p_cyc_prior, y_test, cfg.num_classes, confusable_classes, cfg.n_bins
    )
    base_cyc_row["latency_batch32_ms"] = round(cyc_lat, 2)

    print("Evaluating Text-Generative baseline on full 3,080 test samples...")
    gen_engine = TextGenerativeEngine(model, tokenizer, labels, device, cfg.max_query_tokens)
    gen_engine._get_prefix_state()
    sync_device(device)
    t2 = time.perf_counter()
    gen_preds, gen_stats = gen_engine.predict(test_s, batch_size=cfg.eval_batch_size, max_new_tokens=8)
    sync_device(device)
    gen_batch_lat = (time.perf_counter() - t2) * 1000.0 / len(test_s)
    base_gen_row = {
        "method": "Base-Generative (AR)",
        "accuracy": round(accuracy_score(y_test, gen_preds), 4),
        "macro_f1": round(macro_f1_score(y_test, gen_preds, cfg.num_classes), 4),
        "ece": None,
        "nll": None,
        "brier": None,
        "latency_batch32_ms": round(gen_batch_lat, 2),
        "gen_stats": gen_stats,
    }

    print(f"Running fair online (bs=1) & batched (bs={cfg.eval_batch_size}) latency benchmark...")
    bench_samples = test_s[:128]
    uncached_engine = UncachedTrieEngine(model, tokenizer, labels, trie, device)

    # Warmup
    gen_engine.predict_uncached_single(bench_samples[:1], max_new_tokens=8)
    uncached_engine.predict_probs(bench_samples[:1], batch_size=1)
    cached_engine.predict_probs(bench_samples[:cfg.eval_batch_size], batch_size=cfg.eval_batch_size)
    parallel_engine.predict_probs(bench_samples[:1], batch_size=1)
    sync_device(device)

    t_b1_gen = time.perf_counter()
    gen_engine.predict_uncached_single(bench_samples[:20], max_new_tokens=8)
    sync_device(device)
    lat_b1_gen = (time.perf_counter() - t_b1_gen) * 1000.0 / 20

    t_b1_unc = time.perf_counter()
    uncached_engine.predict_probs(bench_samples[:20], batch_size=1)
    sync_device(device)
    lat_b1_unc = (time.perf_counter() - t_b1_unc) * 1000.0 / 20

    t_b1_cac = time.perf_counter()
    cached_engine.predict_probs(bench_samples[:50], batch_size=1)
    sync_device(device)
    lat_b1_cac = (time.perf_counter() - t_b1_cac) * 1000.0 / 50

    t_b1_par = time.perf_counter()
    parallel_engine.predict_probs(bench_samples[:50], batch_size=1)
    sync_device(device)
    lat_b1_par = (time.perf_counter() - t_b1_par) * 1000.0 / 50

    t_be_cac = time.perf_counter()
    cached_engine.predict_probs(bench_samples, batch_size=cfg.eval_batch_size)
    sync_device(device)
    cached_batch_lat = (time.perf_counter() - t_be_cac) * 1000.0 / len(bench_samples)

    print("Evaluating Base General PPL & BoolQ(500)...")
    base_ppl = evaluate_general_ppl(model, tokenizer, device)
    bq_p, _ = evaluate_boolq_jev(model, tokenizer, boolq_s, device, batch_size=cfg.eval_batch_size)
    bq_acc = accuracy_score([s.label_id for s in boolq_s], np.argmax(bq_p, axis=1).tolist())

    payload = {
        "eval_batch_size": cfg.eval_batch_size,
        "confusable_classes": confusable_classes,
        "hard_neg_map": {str(k): v for k, v in hard_neg_map.items()},
        "prior_alpha": best_alpha,
        "base_general_ppl": round(base_ppl, 4),
        "base_boolq_acc": round(bq_acc, 4),
        "latency_benchmark_ms_per_sample": {
            "bs1_generative_ar": round(lat_b1_gen, 2),
            "bs1_uncached_trie": round(lat_b1_unc, 2),
            "bs1_cached_trie": round(lat_b1_cac, 2),
            "bs1_parallel_trie": round(lat_b1_par, 2),
            "bs32_generative_ar": round(gen_batch_lat, 2),
            "bs32_cached_trie": round(cached_batch_lat, 2),
            "bs_eval_cached_trie": round(cached_batch_lat, 2),
            "bs_eval_parallel_trie": round(parallel_batch_lat, 2),
            "bs_eval_generative_ar": round(gen_batch_lat, 2),
            "bs_eval_size": cfg.eval_batch_size,
        },
        "baseline_rows": [
            base_gen_row,
            base_trie_row,
            base_temp_row,
            base_prior_row,
            base_cyc_row,
        ],
    }
    (RESULTS_DIR / "baselines_metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    np.savez(
        RESULTS_DIR / "base_predictions.npz",
        gen_preds=np.asarray(gen_preds, dtype=np.int64),
        trie_probs=test_p,
        val_probs=val_p,
    )
    print("\n=== Baseline Summary (BANKING77 3,080 Test Samples) ===")
    for r in payload["baseline_rows"]:
        print(
            f"  {r['method']:<30} | Acc={r['accuracy']:.2%} | MacF1={r['macro_f1']:.4f} | "
            f"ECE={r['ece']} | Lat(bs={cfg.eval_batch_size})={r['latency_batch32_ms']} ms"
        )
    print(f"Base General PPL={base_ppl:.3f}, Base BoolQ(n={len(boolq_s)}) Acc={bq_acc:.2%}")
    print("Latency Benchmark (ms/sample):", payload["latency_benchmark_ms_per_sample"])


if __name__ == "__main__":
    main()
