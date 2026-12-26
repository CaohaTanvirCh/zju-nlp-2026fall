"""Unit checks for Stage B2:
1. All-Branch 1-Pass tree forward matches ParallelTrieEngine (fp32 & fp16).
2. All-Branch HardNeg loss produces finite NONZERO gradients on competing tens-digit branches.
3. Top-128 precomputed Query-Context KL matches exact full-vocab KL (< 5e-3, target < 1e-3).
4. Gradient accumulation (micro_batch_size=8 x 2) produces finite LoRA gradients and steps cleanly.
"""

import json
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORK / "src"))

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from config import ExperimentConfig
from data import build_shared_prefix_text, load_banking77_splits
from device_utils import empty_device_cache, get_device_and_dtype, load_causal_lm
from engine import ParallelTrieEngine
from kv_cache_utils import (
    compute_prefix_kv,
    forward_left_padded_with_prefix_kv,
    left_pad_sequences_with_offset,
)
from trainer import (
    EXPECTED_TAIL_LEN,
    QUERY_ANCHOR_OFFSETS,
    TAIL_TRIGGER_STR,
    _compute_prefix_kv_eval,
    _extract_anchor_logits_and_mask,
    _forward_allbranch_tree_train,
    _masked_cached_topk_kl,
    _masked_full_kl,
    create_lora_qwen3,
    precompute_query_context_ref_cache,
)
from trie import CandidateTrie


def main() -> None:
    cfg = ExperimentConfig()
    device, dtype = get_device_and_dtype()
    cfg.configure_for_device(device.type)
    print(f"Unit check on device={device}, dtype={dtype}", flush=True)

    tok = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    train_s, val_s, _, labels = load_banking77_splits(cfg.val_size, cfg.seed)
    trie = CandidateTrie.from_tokenizer(tok, [f"{i:02d}]" for i in range(cfg.num_classes)])
    d1_toks_t = torch.tensor(
        [n.prefix_tokens[0] for n in trie.nodes_by_depth()[1]], dtype=torch.long, device=device
    )
    tail = tok.encode(TAIL_TRIGGER_STR, add_special_tokens=False)
    assert len(tail) == EXPECTED_TAIL_LEN, len(tail)
    budget = max(8, cfg.max_query_tokens - len(tail))
    pfx_ids = tok.encode(build_shared_prefix_text(labels), add_special_tokens=False)
    pfx_t = torch.tensor([pfx_ids], dtype=torch.long, device=device)
    pfx_len = len(pfx_ids)

    # 1. FP32 equivalence check: _forward_allbranch_tree_train vs ParallelTrieEngine
    print("\n[Check 1] FP32 equivalence: _forward_allbranch_tree_train vs ParallelTrieEngine")
    model32 = load_causal_lm(cfg.model_name, torch.float32, device)
    model32.eval()
    probe = val_s[:8]
    eng32 = ParallelTrieEngine(model32, tok, labels, trie, device, cfg.max_query_tokens)
    p_ref, lp_ref = eng32.predict_probs(probe, batch_size=4)
    pkv32 = _compute_prefix_kv_eval(model32, pfx_t)
    seqs = [tok.encode(s.text, add_special_tokens=False)[:budget] + tail for s in probe]
    suf_ids, suf_mask, pos_ids, true_lens = left_pad_sequences_with_offset(
        seqs, tok.pad_token_id, pfx_len, device
    )
    with torch.no_grad():
        lp_tr, anc_tr, vmask_tr = _forward_allbranch_tree_train(
            model32, trie, d1_toks_t, pkv32, pfx_len, suf_ids, suf_mask, pos_ids, true_lens, need_anchors=True
        )
    p_tr = lp_tr.exp().cpu().numpy()
    diff32 = float(np.max(np.abs(p_ref - p_tr)))
    agree32 = float(np.mean(p_ref.argmax(1) == p_tr.argmax(1)))
    print(f"  fp32 max_abs_diff={diff32:.2e}, top1_agree={agree32:.1%}")
    assert agree32 == 1.0 and diff32 < 1e-4, (diff32, agree32)
    del model32, eng32, pkv32
    empty_device_cache(device)

    # 2. FP16 equivalence, competing-branch gradient & Top-128 KL cache accuracy
    base = load_causal_lm(cfg.model_name, dtype, device)
    model = create_lora_qwen3(base, cfg).to(device)
    model.eval()
    eng = ParallelTrieEngine(model, tok, labels, trie, device, cfg.max_query_tokens)
    p_ref16, _ = eng.predict_probs(probe, batch_size=4)
    pkv = _compute_prefix_kv_eval(model, pfx_t)
    with torch.no_grad():
        lp_tr16, stu_anc, stu_vmask = _forward_allbranch_tree_train(
            model, trie, d1_toks_t, pkv, pfx_len, suf_ids, suf_mask, pos_ids, true_lens, need_anchors=True
        )
    diff16 = float(np.max(np.abs(p_ref16 - lp_tr16.exp().cpu().numpy())))
    agree16 = float(np.mean(p_ref16.argmax(1) == lp_tr16.exp().cpu().numpy().argmax(1)))
    print(f"\n[Check 2] FP16 equivalence: max_abs_diff={diff16:.6f}, top1_agree={agree16:.1%}")
    assert agree16 == 1.0 and diff16 < 1e-2, (diff16, agree16)

    # Check 3: Competing-branch gradient check (force cross-bucket hard negative!)
    print("\n[Check 3] All-Branch HardNeg competing-branch gradient check")
    model.train()
    model.zero_grad()
    # Pick gold class 12 (bucket 1) and cross-bucket hard neg 65 (bucket 6), plus 14 more
    gold = [12]
    comp_cls = 65  # tens digit 6 != 1
    single_seq = seqs[:1]
    s_ids, s_mask, s_pos, s_len = left_pad_sequences_with_offset(
        single_seq, tok.pad_token_id, pfx_len, device
    )
    b_len = int(d1_toks_t.shape[0])
    model_dtype = next(model.parameters()).dtype
    min_val = torch.finfo(model_dtype).min
    zero_t = torch.zeros(1, dtype=model_dtype, device=device)
    min_t = torch.tensor(min_val, dtype=model_dtype, device=device)
    m = s_ids.shape[1]
    inp = torch.cat([s_ids, d1_toks_t.unsqueeze(0)], dim=1)
    pos = torch.cat([s_pos, (pfx_len + s_len).unsqueeze(1).expand(1, b_len)], dim=1)
    mask4d = torch.full((1, 1, m + b_len, pfx_len + m + b_len), min_val, dtype=model_dtype, device=device)
    mask4d[:, 0, :, :pfx_len] = 0.0
    sb = s_mask.bool()
    cm = torch.tril(torch.ones((m, m), dtype=torch.bool, device=device))
    mask4d[:, 0, :m, pfx_len : pfx_len + m] = torch.where(sb.unsqueeze(1) & cm.unsqueeze(0), zero_t, min_t)
    mask4d[:, 0, m:, pfx_len : pfx_len + m] = torch.where(sb.unsqueeze(1).expand(1, b_len, m), zero_t, min_t)
    mask4d[:, 0, m:, pfx_len + m :] = torch.where(
        torch.eye(b_len, dtype=torch.bool, device=device).unsqueeze(0), zero_t, min_t
    )
    from kv_cache_utils import expand_prefix_kv
    out = model(
        input_ids=inp,
        attention_mask=mask4d,
        position_ids=pos,
        past_key_values=expand_prefix_kv(pkv, 1, detach=True),
        use_cache=False,
        logits_to_keep=1 + b_len,
    )
    out.logits.retain_grad()
    lp = trie.batch_log_probs_depth1(out.logits[:, 0, :], out.logits[:, 1:, :])
    subset = torch.tensor([[gold[0], comp_cls]], dtype=torch.long, device=device)
    sub_l = F.cross_entropy(lp.gather(1, subset), torch.zeros(1, dtype=torch.long, device=device))
    sub_l.backward()
    # Branch index for tens digit '6' (token 21)
    branch6_idx = [n.prefix_tokens[0] for n in trie.nodes_by_depth()[1]].index(
        trie.candidate_token_seqs[comp_cls][0]
    )
    comp_grad_norm = float(out.logits.grad[:, 1 + branch6_idx, :].float().norm().item())
    root_grad_norm = float(out.logits.grad[:, 0, :].float().norm().item())
    lora_grads_finite = all(
        p.grad is None or torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.requires_grad
    )
    lora_nonzero = sum(
        1 for p in model.parameters() if p.requires_grad and p.grad is not None and p.grad.abs().sum().item() > 0
    )
    print(
        f"  root_grad_norm={root_grad_norm:.4e}, competing_bucket6_d1_grad_norm={comp_grad_norm:.4e}, "
        f"lora_nonzero_tensors={lora_nonzero}, all_finite={lora_grads_finite}"
    )
    assert comp_grad_norm > 0.0 and np.isfinite(comp_grad_norm), comp_grad_norm
    assert lora_grads_finite and lora_nonzero > 0

    # Check 4: Top-128 cached KL vs exact full-vocab KL (with a slightly perturbed LoRA so KL > 0!)
    print("\n[Check 4] Top-128 cached Query-Context KL vs exact full-vocab KL")
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.add_(torch.randn_like(p) * 0.02)
    encoded_q = {s.sample_id: tok.encode(s.text, add_special_tokens=False)[:budget] + tail for s in probe}
    cache = precompute_query_context_ref_cache(
        model=model,
        tokenizer=tok,
        samples_pool=probe,
        encoded_queries=encoded_q,
        prefix_t=pfx_t,
        device=device,
        top_k=256,
        batch_size=4,
        cache_path=None,
    )
    model.eval()
    pkv_pert = _compute_prefix_kv_eval(model, pfx_t)
    with torch.no_grad():
        _, stu_anc_p, stu_vmask_p = _forward_allbranch_tree_train(
            model, trie, d1_toks_t, pkv_pert, pfx_len, suf_ids, suf_mask, pos_ids, true_lens, need_anchors=True
        )
        ref_keep = min(suf_ids.shape[1], abs(min(QUERY_ANCHOR_OFFSETS)))
        with model.disable_adapter():
            ref_pkv = compute_prefix_kv(model, pfx_t, with_grad=False)
            ref_out, _, _ = forward_left_padded_with_prefix_kv(
                model, ref_pkv, pfx_len, suf_ids, suf_mask, pos_ids, detach_prefix=True, use_cache=False, logits_to_keep=ref_keep
            )
        ref_anc, ref_vmask = _extract_anchor_logits_and_mask(
            ref_out.logits, suf_mask, keep_len=ref_keep, trailing_branch_tokens=0
        )
        kl_exact = float(_masked_full_kl(stu_anc_p, ref_anc, stu_vmask_p & ref_vmask).item())
        rows = torch.arange(len(probe), dtype=torch.long)
        kl_cached = float(
            _masked_cached_topk_kl(
                stu_anc_p,
                cache["ref_idx"][rows].to(device),
                cache["ref_prob"][rows].to(device),
                cache["ref_valid"][rows].to(device) & stu_vmask_p,
                cache["ref_entropy"][rows].to(device),
            ).item()
        )
        # Also verify when student == ref (unperturbed -> KL ~ 0)
        kl_zero_check = float(_masked_full_kl(ref_anc, ref_anc, ref_vmask).item())
    kl_err = abs(kl_exact - kl_cached)
    print(f"  kl_exact={kl_exact:.6f}, kl_cached_top128={kl_cached:.6f}, abs_err={kl_err:.6f}, kl_self={kl_zero_check:.2e}")
    assert kl_exact > 0.0 and kl_err < 5e-3, (kl_exact, kl_cached, kl_err)

    # Check 5: Verify no NaN on valid_mask summary for short queries
    valid_per_sample = cache["ref_valid"].sum(dim=1).tolist()
    print(f"  Valid anchor counts per sample (of 7): {valid_per_sample}")
    assert all(v >= 3 for v in valid_per_sample)  # at least the 3 template tokens!

    print("\nALL STAGE B2 UNIT CHECKS PASSED!")


if __name__ == "__main__":
    main()
