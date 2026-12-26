"""Step 1: Environment probe, Accelerator verification, Trie & Cached/Uncached equivalence."""

import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import torch
import transformers
from transformers import AutoTokenizer

from config import ExperimentConfig, RESULTS_DIR
from data import load_banking77_splits, load_boolq_val
from device_utils import empty_device_cache, get_device_and_dtype, load_causal_lm, sync_device
from engine import CachedTrieEngine, ParallelTrieEngine, UncachedTrieEngine
from kv_cache_utils import (
    compute_prefix_kv,
    forward_left_padded_with_prefix_kv,
    left_pad_sequences_with_offset,
)
from trainer import create_lora_qwen3
from trie import CandidateTrie


def main() -> None:
    cfg = ExperimentConfig()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device, dtype_to_use = get_device_and_dtype()
    cfg.configure_for_device(device.type)
    print(f"Using device: {device}, dtype: {dtype_to_use}, transformers={transformers.__version__}")

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    sample_toks = {
        s: tokenizer.encode(s, add_special_tokens=False)
        for s in ["00]", "07]", "42]", "76]", "0]", "1]"]
    }
    print("Candidate tokenizations:", sample_toks)

    trie = CandidateTrie.from_tokenizer(tokenizer, [f"{i:02d}]" for i in range(cfg.num_classes)])
    assert trie.leaf_count() == cfg.num_classes
    print(
        f"CandidateTrie built: classes={trie.num_candidates}, "
        f"non_trivial_nodes={len(trie.non_trivial_internal_nodes())}, max_len={trie.max_len}"
    )

    train_s, val_s, test_s, labels = load_banking77_splits(cfg.val_size, cfg.seed)
    boolq_s = load_boolq_val(cfg.boolq_eval_limit)
    print(f"BANKING77: train={len(train_s)}, val={len(val_s)}, test={len(test_s)} | BoolQ={len(boolq_s)}")

    model = load_causal_lm(cfg.model_name, dtype_to_use, device)
    model.eval()

    # 1. Verify 3-way equivalence: Uncached (bs=1) vs Cached (bs=4) vs Parallel (bs=4) in native dtype
    probe_samples = val_s[:16]
    uncached = UncachedTrieEngine(model, tokenizer, labels, trie, device)
    cached = CachedTrieEngine(model, tokenizer, labels, trie, device, cfg.max_query_tokens)
    parallel = ParallelTrieEngine(model, tokenizer, labels, trie, device, cfg.max_query_tokens)

    _ = uncached.predict_probs(probe_samples[:1], batch_size=1)
    cached._get_prefix_state()
    parallel._get_prefix_state()
    _ = parallel.predict_probs(probe_samples[:4], batch_size=4)
    sync_device(device)

    t0 = time.perf_counter()
    p_uncached, _ = uncached.predict_probs(probe_samples, batch_size=1)
    sync_device(device)
    uncached_ms = (time.perf_counter() - t0) * 1000.0 / len(probe_samples)

    t1 = time.perf_counter()
    p_cached, _ = cached.predict_probs(probe_samples, batch_size=4)
    sync_device(device)
    cached_ms = (time.perf_counter() - t1) * 1000.0 / len(probe_samples)

    t2 = time.perf_counter()
    p_parallel, _ = parallel.predict_probs(probe_samples, batch_size=4)
    sync_device(device)
    parallel_ms = (time.perf_counter() - t2) * 1000.0 / len(probe_samples)

    # Probe bs=1 and bs=eval_batch_size for Cached vs Parallel
    t_c1 = time.perf_counter()
    _ = cached.predict_probs(probe_samples, batch_size=1)
    sync_device(device)
    cached_bs1_ms = (time.perf_counter() - t_c1) * 1000.0 / len(probe_samples)

    t_p1 = time.perf_counter()
    _ = parallel.predict_probs(probe_samples, batch_size=1)
    sync_device(device)
    parallel_bs1_ms = (time.perf_counter() - t_p1) * 1000.0 / len(probe_samples)

    eval_bs = cfg.eval_batch_size
    eval_probe = val_s[: max(eval_bs, 16)]
    t_ce = time.perf_counter()
    _ = cached.predict_probs(eval_probe, batch_size=eval_bs)
    sync_device(device)
    cached_eval_ms = (time.perf_counter() - t_ce) * 1000.0 / len(eval_probe)

    t_pe = time.perf_counter()
    _ = parallel.predict_probs(eval_probe, batch_size=eval_bs)
    sync_device(device)
    parallel_eval_ms = (time.perf_counter() - t_pe) * 1000.0 / len(eval_probe)

    max_abs_diff = float(np.max(np.abs(p_uncached - p_cached)))
    prob_sum_err = float(np.max(np.abs(np.sum(p_cached, axis=1) - 1.0)))
    top1_agree = float(np.mean(np.argmax(p_uncached, axis=1) == np.argmax(p_cached, axis=1)))

    par_max_abs_diff = float(np.max(np.abs(p_uncached - p_parallel)))
    par_vs_cac_diff = float(np.max(np.abs(p_cached - p_parallel)))
    par_sum_err = float(np.max(np.abs(np.sum(p_parallel, axis=1) - 1.0)))
    par_top1_agree = float(np.mean(np.argmax(p_uncached, axis=1) == np.argmax(p_parallel, axis=1)))

    print(
        f"Cached vs Uncached (dtype={dtype_to_use}): "
        f"max_abs_diff={max_abs_diff:.6f}, sum_err={prob_sum_err:.2e}, top1_agree={top1_agree:.1%}"
    )
    print(
        f"Parallel vs Uncached (dtype={dtype_to_use}): "
        f"max_abs_diff={par_max_abs_diff:.6f}, vs_cached={par_vs_cac_diff:.6f}, "
        f"sum_err={par_sum_err:.2e}, top1_agree={par_top1_agree:.1%}"
    )
    assert top1_agree >= 0.99 and max_abs_diff < 0.015, (
        f"Cached vs Uncached mismatch: diff={max_abs_diff}, agree={top1_agree}"
    )
    assert par_top1_agree >= 0.99 and par_max_abs_diff < 0.015, (
        f"Parallel vs Uncached mismatch: diff={par_max_abs_diff}, agree={par_top1_agree}"
    )
    print(
        f"Probe Latency: Uncached(bs=1)={uncached_ms:.2f} | "
        f"Cached(bs=1)={cached_bs1_ms:.2f} | Parallel(bs=1)={parallel_bs1_ms:.2f} | "
        f"Cached(bs={eval_bs})={cached_eval_ms:.2f} | Parallel(bs={eval_bs})={parallel_eval_ms:.2f} ms/sample "
        f"(Parallel vs Cached speedup={cached_eval_ms / max(parallel_eval_ms, 1e-6):.2f}x)"
    )

    # 1b. Explicit fp32 equivalence verification for ParallelTrieEngine vs UncachedTrieEngine
    del model, uncached, cached, parallel
    empty_device_cache(device)
    model_fp32 = load_causal_lm(cfg.model_name, torch.float32, device)
    model_fp32.eval()
    fp32_probe = val_s[:8]
    unc_fp32 = UncachedTrieEngine(model_fp32, tokenizer, labels, trie, device)
    par_fp32 = ParallelTrieEngine(model_fp32, tokenizer, labels, trie, device, cfg.max_query_tokens)
    p_unc_32, _ = unc_fp32.predict_probs(fp32_probe, batch_size=1)
    p_par_32, _ = par_fp32.predict_probs(fp32_probe, batch_size=4)
    fp32_diff = float(np.max(np.abs(p_unc_32 - p_par_32)))
    fp32_agree = float(np.mean(np.argmax(p_unc_32, axis=1) == np.argmax(p_par_32, axis=1)))
    fp32_sum_err = float(np.max(np.abs(np.sum(p_par_32, axis=1) - 1.0)))
    print(
        f"FP32 Equivalence (Parallel bs=4 vs Uncached bs=1, n=8): "
        f"max_abs_diff={fp32_diff:.2e}, sum_err={fp32_sum_err:.2e}, top1_agree={fp32_agree:.1%}"
    )
    assert fp32_agree == 1.0 and fp32_diff < 1e-4, (
        f"FP32 Parallel vs Uncached mismatch: diff={fp32_diff}, agree={fp32_agree}"
    )
    del model_fp32, unc_fp32, par_fp32
    empty_device_cache(device)

    model = load_causal_lm(cfg.model_name, dtype_to_use, device)
    model.eval()
    cached = CachedTrieEngine(model, tokenizer, labels, trie, device, cfg.max_query_tokens)
    cached._get_prefix_state()

    # 2. Benchmark LoRA training step time
    lora_model = create_lora_qwen3(model, cfg).to(device)
    lora_model.train()
    trainable = [p for p in lora_model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=cfg.learning_rate)

    pfx_ids = cached._get_prefix_state()[0]
    pfx_len = pfx_ids.shape[1]
    suf_seqs = [
        cached._encode_suffix(s.text) + list(trie.candidate_token_seqs[s.label_id])
        for s in train_s[: cfg.batch_size]
    ]
    suf_ids, suf_mask, pos_ids, _ = left_pad_sequences_with_offset(
        suf_seqs, tokenizer.pad_token_id, pfx_len, device
    )
    pkv = compute_prefix_kv(lora_model, pfx_ids, with_grad=False)

    step_times: list[float] = []
    for step_i in range(4):
        sync_device(device)
        ts = time.perf_counter()
        out, _, _ = forward_left_padded_with_prefix_kv(
            lora_model,
            pkv,
            pfx_len,
            suf_ids,
            suf_mask,
            pos_ids,
            detach_prefix=True,
            use_cache=False,
            logits_to_keep=7,
        )
        per_steps = [out.logits[i, 3:6, :] for i in range(cfg.batch_size)]
        loss = trie.batch_path_loss([s.label_id for s in train_s[: cfg.batch_size]], per_steps)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sync_device(device)
        dt = time.perf_counter() - ts
        if step_i > 0:
            step_times.append(dt)

    avg_step_ms = float(np.mean(step_times) * 1000.0)
    steps_full = int(np.ceil(len(train_s) / cfg.batch_size))
    est_full_epoch_sec = avg_step_ms * steps_full / 1000.0
    print(
        f"Training step benchmark (bs={cfg.batch_size}): "
        f"{avg_step_ms:.1f} ms/step -> ~{est_full_epoch_sec:.1f} s/epoch on full {len(train_s)} samples"
    )

    report = {
        "device": str(device),
        "device_type": device.type,
        "dtype": str(dtype_to_use),
        "transformers_version": transformers.__version__,
        "model_name": "Qwen/Qwen3-0.6B",
        "total_params": sum(p.numel() for p in model.parameters()),
        "lora_trainable_params": sum(p.numel() for p in trainable),
        "lora_layers": cfg.lora_layers,
        "eval_batch_size": cfg.eval_batch_size,
        "sample_tokenizations": sample_toks,
        "trie": {
            "num_candidates": trie.num_candidates,
            "leaf_count": trie.leaf_count(),
            "non_trivial_nodes": len(trie.non_trivial_internal_nodes()),
            "max_len": trie.max_len,
            "prefix_token_len": pfx_len,
        },
        "dataset": {
            "train_full": len(train_s),
            "val": len(val_s),
            "test": len(test_s),
            "boolq_val": len(boolq_s),
        },
        "equivalence_check": {
            "max_abs_diff": round(max_abs_diff, 6),
            "prob_sum_max_err": float(f"{prob_sum_err:.2e}"),
            "top1_agreement": round(top1_agree, 4),
            "probe_uncached_ms": round(uncached_ms, 2),
            "probe_cached_ms": round(cached_ms, 2),
            "probe_cached_bs1_ms": round(cached_bs1_ms, 2),
            "probe_cached_eval_bs_ms": round(cached_eval_ms, 2),
            "parallel_max_abs_diff": round(par_max_abs_diff, 6),
            "parallel_vs_cached_max_abs_diff": round(par_vs_cac_diff, 6),
            "parallel_prob_sum_max_err": float(f"{par_sum_err:.2e}"),
            "parallel_top1_agreement": round(par_top1_agree, 4),
            "probe_parallel_bs1_ms": round(parallel_bs1_ms, 2),
            "probe_parallel_bs4_ms": round(parallel_ms, 2),
            "probe_parallel_eval_bs_ms": round(parallel_eval_ms, 2),
            "parallel_vs_cached_speedup_eval_bs": round(
                cached_eval_ms / max(parallel_eval_ms, 1e-6), 2
            ),
            "fp32_parallel_vs_uncached_max_abs_diff": float(f"{fp32_diff:.2e}"),
            "fp32_parallel_prob_sum_max_err": float(f"{fp32_sum_err:.2e}"),
            "fp32_parallel_top1_agreement": round(fp32_agree, 4),
        },
        "train_step_benchmark": {
            "batch_size": cfg.batch_size,
            "avg_step_ms": round(avg_step_ms, 2),
            "est_full_epoch_sec": round(est_full_epoch_sec, 1),
        },
    }
    (RESULTS_DIR / "env_and_verification.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Saved results/env_and_verification.json")


if __name__ == "__main__":
    main()
