"""LoRA post-training with Stage B2 All-Branch 1-Pass Parallel Tree Training & Query-Context KL."""

import json
import math
from pathlib import Path
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model

from config import ExperimentConfig
from data import BankingSample, build_shared_prefix_text
from kv_cache_utils import (
    compute_prefix_kv,
    expand_prefix_kv,
    forward_left_padded_with_prefix_kv,
    left_pad_sequences_with_offset,
)
from trie import CandidateTrie

# 7 non-decision anchor positions relative to the end of q_suf (length L_q, tail trigger = 13 tokens):
#   -17..-14: last 4 real customer query tokens right before <|im_end|>
#   -4..-2:   template tokens 'Best', ' answer', ':' (strictly excluding -1: ' [' decision root!)
QUERY_ANCHOR_OFFSETS: Tuple[int, ...] = (-17, -16, -15, -14, -4, -3, -2)
TAIL_TRIGGER_STR = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nBest answer: ["
EXPECTED_TAIL_LEN = 13


def create_lora_qwen3(base_model, cfg: ExperimentConfig):
    """Attach LoRA adapters to selected layers/modules of Qwen3-0.6B."""
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.lora_target_modules,
        layers_to_transform=cfg.lora_layers,
    )
    return get_peft_model(base_model, lora_cfg)


def mine_hard_negatives_from_probs(
    val_probs: np.ndarray,
    val_labels: Sequence[int],
    num_classes: int = 77,
    top_k: int = 15,
) -> Dict[int, List[int]]:
    accum = np.zeros((num_classes, num_classes), dtype=np.float64)
    for row_p, y in zip(val_probs, val_labels):
        accum[y] += row_p
    hard_map: Dict[int, List[int]] = {}
    for c in range(num_classes):
        scores = accum[c].copy()
        scores[c] = -1.0
        hard_map[c] = np.argsort(-scores)[:top_k].tolist()
    return hard_map


def find_top_confusable_classes(
    val_probs: np.ndarray,
    val_labels: Sequence[int],
    num_classes: int = 77,
    top_k: int = 20,
) -> List[int]:
    preds = np.argmax(val_probs, axis=1)
    yt = np.asarray(val_labels, dtype=np.int64)
    error_rates: List[Tuple[float, int]] = []
    for c in range(num_classes):
        mask = yt == c
        cnt = int(np.sum(mask))
        err = 1.0 - float(np.mean(preds[mask] == c)) if cnt > 0 else 0.0
        error_rates.append((err, c))
    error_rates.sort(reverse=True)
    return [c for _, c in error_rates[:top_k]]


def _forward_kl_4tokens(
    student_logits_4: torch.Tensor,
    teacher_logits_4: torch.Tensor,
) -> torch.Tensor:
    """Token-averaged forward KL D_KL(P_ref || P_theta) over N anchor positions."""
    s_lp = F.log_softmax(student_logits_4.float(), dim=-1)
    t_p = F.softmax(teacher_logits_4.float().detach(), dim=-1)
    return F.kl_div(s_lp, t_p, reduction="batchmean") / student_logits_4.size(1)


def _compute_prefix_kv_eval(model, pfx_t: torch.Tensor):
    """Compute detached prefix KV in eval() mode to avoid freezing a random LoRA dropout mask."""
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            pkv = compute_prefix_kv(model, pfx_t, with_grad=False)
    finally:
        if was_training:
            model.train()
    return pkv


def _extract_anchor_logits_and_mask(
    logits: torch.Tensor,
    suf_mask: torch.Tensor,
    keep_len: int,
    trailing_branch_tokens: int = 0,
    offsets: Sequence[int] = QUERY_ANCHOR_OFFSETS,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract [B, A, V] logits and [B, A] validity mask at offsets relative to suffix end m."""
    b = logits.shape[0]
    m = suf_mask.shape[1]
    device = logits.device
    v = logits.shape[-1]
    a = len(offsets)
    anchor_logits = logits.new_zeros((b, a, v))
    valid_mask = torch.zeros((b, a), dtype=torch.bool, device=device)

    for j, off in enumerate(offsets):
        pos_in_suf = m + off
        pos_in_keep = keep_len - trailing_branch_tokens + off
        if pos_in_suf >= 0 and 0 <= pos_in_keep < keep_len:
            anchor_logits[:, j, :] = logits[:, pos_in_keep, :]
            valid_mask[:, j] = suf_mask[:, pos_in_suf].bool()

    return anchor_logits, valid_mask


def _masked_full_kl(
    student_anchor_logits: torch.Tensor,
    teacher_anchor_logits: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Exact token-averaged forward KL D_KL(P_ref || P_theta) over valid anchor positions."""
    if not valid_mask.any():
        return student_anchor_logits.new_tensor(0.0, dtype=torch.float32)
    s_lp = F.log_softmax(student_anchor_logits.float(), dim=-1)
    t_p = F.softmax(teacher_anchor_logits.float().detach(), dim=-1)
    t_lp = torch.log(t_p.clamp_min(1e-12))
    kl_pos = (t_p * (t_lp - s_lp)).sum(dim=-1).clamp_min(0.0)
    return (kl_pos * valid_mask.float()).sum() / valid_mask.float().sum().clamp_min(1.0)


def _masked_cached_topk_kl(
    student_anchor_logits: torch.Tensor,
    ref_idx: torch.Tensor,
    ref_prob: torch.Tensor,
    ref_valid: torch.Tensor,
    ref_entropy: torch.Tensor,
) -> torch.Tensor:
    """Lumped Top-K + exact tail-bucket forward KL D_KL(P_ref || P_theta) over valid positions."""
    if not ref_valid.any():
        return student_anchor_logits.new_tensor(0.0, dtype=torch.float32)
    s_lp = F.log_softmax(student_anchor_logits.float(), dim=-1)
    idx_l = ref_idx.long()
    p_top = ref_prob.float()
    gathered_lp = s_lp.gather(dim=-1, index=idx_l)
    gathered_p_q = gathered_lp.exp()
    p_rest = (1.0 - p_top.sum(dim=-1)).clamp_min(0.0)
    q_rest = (1.0 - gathered_p_q.sum(dim=-1)).clamp_min(1e-7)
    ce_top = (p_top * gathered_lp).sum(dim=-1)
    ce_rest = torch.where(p_rest > 1e-12, p_rest * torch.log(q_rest), torch.zeros_like(p_rest))
    kl_pos = (ref_entropy.float() - (ce_top + ce_rest)).clamp_min(0.0)
    return (kl_pos * ref_valid.float()).sum() / ref_valid.float().sum().clamp_min(1.0)


def precompute_query_context_ref_cache(
    model,
    tokenizer,
    samples_pool: Sequence[BankingSample],
    encoded_queries: Dict[str, List[int]],
    prefix_t: torch.Tensor,
    device: torch.device,
    top_k: int = 128,
    batch_size: int = 16,
    cache_path: Optional[Path] = None,
) -> Dict[str, object]:
    """Precompute frozen-base Top-K anchor distributions once on CPU for fast KL training."""
    expected_ids = [s.sample_id for s in samples_pool]
    if cache_path is not None and cache_path.exists():
        cached = torch.load(str(cache_path), map_location="cpu", weights_only=False)
        if (
            cached.get("top_k") == top_k
            and cached.get("offsets") == QUERY_ANCHOR_OFFSETS
            and set(expected_ids).issubset(set(cached.get("id_to_row", {}).keys()))
        ):
            print(f"Loaded precomputed KL ref cache from {cache_path} ({len(cached['sample_ids'])} samples)")
            return cached

    t0 = time.perf_counter()
    was_training = model.training
    model.eval()
    pfx_len = int(prefix_t.shape[1])
    n = len(samples_pool)
    a = len(QUERY_ANCHOR_OFFSETS)
    max_off_span = abs(min(QUERY_ANCHOR_OFFSETS))

    ref_idx = torch.zeros((n, a, top_k), dtype=torch.int32)
    ref_prob = torch.zeros((n, a, top_k), dtype=torch.float16)
    ref_valid = torch.zeros((n, a), dtype=torch.bool)
    ref_entropy = torch.zeros((n, a), dtype=torch.float32)

    try:
        with model.disable_adapter(), torch.no_grad():
            ref_pfx_kv = compute_prefix_kv(model, prefix_t, with_grad=False)
            for start in range(0, n, batch_size):
                batch = samples_pool[start : start + batch_size]
                seqs = [encoded_queries[s.sample_id] for s in batch]
                suf_ids, suf_mask, pos_ids, _ = left_pad_sequences_with_offset(
                    seqs, tokenizer.pad_token_id, pfx_len, device
                )
                m = suf_ids.shape[1]
                keep_len = min(m, max_off_span)
                out, _, _ = forward_left_padded_with_prefix_kv(
                    model,
                    ref_pfx_kv,
                    pfx_len,
                    suf_ids,
                    suf_mask,
                    pos_ids,
                    detach_prefix=True,
                    use_cache=False,
                    logits_to_keep=keep_len,
                )
                anc_logits, vmask = _extract_anchor_logits_and_mask(
                    out.logits, suf_mask, keep_len=keep_len, trailing_branch_tokens=0
                )
                probs = F.softmax(anc_logits.float(), dim=-1)
                top_p, top_i = torch.topk(probs, k=top_k, dim=-1)
                top_p_f16 = top_p.to(torch.float16)
                top_p_cast = top_p_f16.float()
                p_rest = (1.0 - top_p_cast.sum(dim=-1)).clamp_min(0.0)
                ent_top = (top_p_cast * torch.log(top_p_cast.clamp_min(1e-12))).sum(dim=-1)
                ent_rest = torch.where(
                    p_rest > 1e-12, p_rest * torch.log(p_rest.clamp_min(1e-12)), torch.zeros_like(p_rest)
                )
                ent = ent_top + ent_rest

                end = start + len(batch)
                ref_idx[start:end] = top_i.to(torch.int32).cpu()
                ref_prob[start:end] = top_p_f16.cpu()
                ref_valid[start:end] = vmask.cpu()
                ref_entropy[start:end] = ent.cpu()
    finally:
        if was_training:
            model.train()

    id_to_row = {s.sample_id: i for i, s in enumerate(samples_pool)}
    payload: Dict[str, object] = {
        "top_k": top_k,
        "offsets": QUERY_ANCHOR_OFFSETS,
        "sample_ids": expected_ids,
        "id_to_row": id_to_row,
        "ref_idx": ref_idx,
        "ref_prob": ref_prob,
        "ref_valid": ref_valid,
        "ref_entropy": ref_entropy,
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, str(cache_path))
        print(f"Built & saved KL ref cache to {cache_path} ({n} samples, {time.perf_counter() - t0:.1f}s)")
    else:
        print(f"Built KL ref cache in memory ({n} samples, {time.perf_counter() - t0:.1f}s)")
    return payload


def _forward_allbranch_tree_train(
    model,
    trie: CandidateTrie,
    d1_toks_t: torch.Tensor,
    prefix_kv,
    pfx_len: int,
    suf_ids: torch.Tensor,
    suf_mask: torch.Tensor,
    pos_ids: torch.Tensor,
    true_lens: torch.Tensor,
    need_anchors: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Single-pass differentiable 4D parallel tree forward yielding exact [B, K] log_probs."""
    b, m = suf_ids.shape
    device = suf_ids.device
    d = int(d1_toks_t.shape[0])
    model_dtype = next(model.parameters()).dtype
    min_val = torch.finfo(model_dtype).min
    zero_t = torch.zeros(1, dtype=model_dtype, device=device)
    min_t = torch.tensor(min_val, dtype=model_dtype, device=device)

    inp = torch.cat([suf_ids, d1_toks_t.unsqueeze(0).expand(b, -1)], dim=1)
    d1_pos = (pfx_len + true_lens).unsqueeze(1).expand(b, d)
    pos = torch.cat([pos_ids, d1_pos], dim=1)

    total_kv = pfx_len + m + d
    mask4d = torch.full((b, 1, m + d, total_kv), min_val, dtype=model_dtype, device=device)
    mask4d[:, 0, :, :pfx_len] = 0.0
    suf_bool = suf_mask.bool()
    causal_m = torch.tril(torch.ones((m, m), dtype=torch.bool, device=device))
    valid_suf = suf_bool.unsqueeze(1) & causal_m.unsqueeze(0)
    mask4d[:, 0, :m, pfx_len : pfx_len + m] = torch.where(valid_suf, zero_t, min_t)
    mask4d[:, 0, m:, pfx_len : pfx_len + m] = torch.where(
        suf_bool.unsqueeze(1).expand(b, d, m), zero_t, min_t
    )
    diag_d = torch.eye(d, dtype=torch.bool, device=device).unsqueeze(0).expand(b, -1, -1)
    mask4d[:, 0, m:, pfx_len + m :] = torch.where(diag_d, zero_t, min_t)

    max_off_span = abs(min(QUERY_ANCHOR_OFFSETS)) if need_anchors else 0
    keep_len = min(m + d, max_off_span + d) if need_anchors else (1 + d)
    past = expand_prefix_kv(prefix_kv, b, detach=True)
    out = model(
        input_ids=inp,
        attention_mask=mask4d,
        position_ids=pos,
        past_key_values=past,
        use_cache=False,
        logits_to_keep=keep_len,
    )
    root_logits = out.logits[:, -d - 1, :]
    d1_logits = out.logits[:, -d:, :]
    lp77 = trie.batch_log_probs_depth1(root_logits, d1_logits)

    if need_anchors:
        anc_logits, vmask = _extract_anchor_logits_and_mask(
            out.logits, suf_mask, keep_len=keep_len, trailing_branch_tokens=d
        )
        return lp77, anc_logits, vmask
    return lp77, None, None


def _sample_curriculum_perm(
    num_classes: int,
    epoch: int,
    rng: random.Random,
) -> Optional[List[int]]:
    """Curriculum permutation schedule: canonical vs cyclic shift vs full random shuffle."""
    r = rng.random()
    if epoch == 0:
        if r < 0.60:
            return None
        if r < 0.80:
            shift = rng.randint(1, num_classes - 1)
            return [(i + shift) % num_classes for i in range(num_classes)]
        perm = list(range(num_classes))
        rng.shuffle(perm)
        return perm
    if r < 0.40:
        return None
    if r < 0.60:
        shift = rng.randint(1, num_classes - 1)
        return [(i + shift) % num_classes for i in range(num_classes)]
    perm = list(range(num_classes))
    rng.shuffle(perm)
    return perm


def train_lora_variant(
    base_model,
    tokenizer,
    trie: CandidateTrie,
    labels: Sequence[str],
    train_samples: Sequence[BankingSample],
    cfg: ExperimentConfig,
    device: torch.device,
    method: str,
    save_dir: Path,
    kl_beta: float = 0.0,
    kl_anchor_tokens: int = 4,
    kl_mode: str = "legacy",
    kl_cache_path: Optional[Path] = None,
    micro_batch_size: Optional[int] = None,
    hard_neg_map: Optional[Dict[int, List[int]]] = None,
    epochs: Optional[int] = None,
    max_samples: Optional[int] = None,
) -> Dict[str, object]:
    """Train LoRA variant supporting legacy teacher-forcing and Stage B2 all-branch tree training."""
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    assert all(len(seq) == 3 for seq in trie.candidate_token_seqs), "Expected 3-token target codes"
    assert kl_anchor_tokens in (3, 4), "KL anchors must be either 3 (exclude decision root) or 4 (legacy)"
    assert kl_mode in ("legacy", "query_context", "query_context_inline")

    is_allbranch = method in (
        "allbranch_listwise",
        "allbranch_hard_neg",
        "allbranch_order_curriculum",
    )
    is_permuted = method in ("listwise_order_perturb", "allbranch_order_curriculum")
    micro_bs = micro_batch_size if (micro_batch_size is not None and micro_batch_size > 0) else cfg.batch_size

    model = create_lora_qwen3(base_model, cfg).to(device)
    n_epochs = epochs if epochs is not None else cfg.main_epochs

    samples_pool = list(train_samples)
    if max_samples is not None and max_samples < len(samples_pool):
        by_cls: Dict[int, List[BankingSample]] = {}
        for s in samples_pool:
            by_cls.setdefault(s.label_id, []).append(s)
        per_cls = max(1, max_samples // len(by_cls))
        sub: List[BankingSample] = []
        for c in sorted(by_cls.keys()):
            lst = list(by_cls[c])
            rng.shuffle(lst)
            sub.extend(lst[:per_cls])
        samples_pool = sub

    tail_trigger_ids = tokenizer.encode(TAIL_TRIGGER_STR, add_special_tokens=False)
    assert len(tail_trigger_ids) == EXPECTED_TAIL_LEN, f"Unexpected tail len: {len(tail_trigger_ids)}"
    budget = max(8, cfg.max_query_tokens - len(tail_trigger_ids))
    encoded_queries: Dict[str, List[int]] = {}
    for s in samples_pool:
        q_ids = tokenizer.encode(s.text, add_special_tokens=False)[:budget]
        encoded_queries[s.sample_id] = q_ids + tail_trigger_ids

    default_prefix_ids = tokenizer.encode(
        build_shared_prefix_text(labels, permutation=None), add_special_tokens=False
    )
    default_prefix_t = torch.tensor([default_prefix_ids], dtype=torch.long, device=device)
    default_prefix_len = len(default_prefix_ids)

    d1_nodes = trie.nodes_by_depth().get(1, [])
    d1_toks_t = (
        torch.tensor([n.prefix_tokens[0] for n in d1_nodes], dtype=torch.long, device=device)
        if d1_nodes
        else None
    )

    fixed_ref_prefix_kv = None
    ref_kl_cache = None
    if kl_beta > 0.0 and not is_permuted:
        if kl_mode == "query_context":
            ref_kl_cache = precompute_query_context_ref_cache(
                model=model,
                tokenizer=tokenizer,
                samples_pool=samples_pool,
                encoded_queries=encoded_queries,
                prefix_t=default_prefix_t,
                device=device,
                top_k=256,
                batch_size=min(16, cfg.eval_batch_size),
                cache_path=kl_cache_path,
            )
        else:
            model.eval()
            with model.disable_adapter(), torch.no_grad():
                fixed_ref_prefix_kv = compute_prefix_kv(model, default_prefix_t, with_grad=False)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    total_steps = n_epochs * math.ceil(len(samples_pool) / cfg.batch_size)
    warmup_steps = max(1, int(total_steps * cfg.warmup_ratio))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    t_start = time.perf_counter()
    step_losses: List[float] = []
    epoch_summaries: List[Dict[str, float]] = []
    global_step = 0

    for ep in range(n_epochs):
        model.train()
        rng.shuffle(samples_pool)
        cached_train_prefix_kv = None  # invalidate at every epoch boundary
        ep_loss_sum = 0.0
        ep_main_sum = 0.0
        ep_kl_sum = 0.0
        ep_batches = 0

        for start in range(0, len(samples_pool), cfg.batch_size):
            batch = samples_pool[start : start + cfg.batch_size]
            b_size = len(batch)

            perm: Optional[List[int]] = None
            if method == "listwise_order_perturb":
                perm = list(range(cfg.num_classes))
                rng.shuffle(perm)
            elif method == "allbranch_order_curriculum":
                perm = _sample_curriculum_perm(cfg.num_classes, ep, rng)

            if perm is not None:
                orig_to_slot = {orig: slot for slot, orig in enumerate(perm)}
                pfx_ids = tokenizer.encode(
                    build_shared_prefix_text(labels, permutation=perm),
                    add_special_tokens=False,
                )
                pfx_t = torch.tensor([pfx_ids], dtype=torch.long, device=device)
                pfx_len = len(pfx_ids)
                slot_labels_all = [orig_to_slot[s.label_id] for s in batch]
                prefix_kv = _compute_prefix_kv_eval(model, pfx_t)
            else:
                pfx_t = default_prefix_t
                pfx_len = default_prefix_len
                slot_labels_all = [s.label_id for s in batch]
                if cached_train_prefix_kv is None or (global_step % cfg.prefix_refresh_steps == 0):
                    cached_train_prefix_kv = _compute_prefix_kv_eval(model, pfx_t)
                prefix_kv = cached_train_prefix_kv

            ref_pfx_kv_inline = None
            if kl_beta > 0.0 and kl_mode in ("legacy", "query_context_inline"):
                if fixed_ref_prefix_kv is not None and perm is None:
                    ref_pfx_kv_inline = fixed_ref_prefix_kv
                else:
                    was_tr = model.training
                    model.eval()
                    with model.disable_adapter(), torch.no_grad():
                        ref_pfx_kv_inline = compute_prefix_kv(model, pfx_t, with_grad=False)
                    if was_tr:
                        model.train()

            optimizer.zero_grad()
            batch_loss_val = 0.0
            batch_main_val = 0.0
            batch_kl_val = 0.0

            for c_start in range(0, b_size, micro_bs):
                c_end = min(b_size, c_start + micro_bs)
                chunk = batch[c_start:c_end]
                slot_labels = slot_labels_all[c_start:c_end]
                cb = len(chunk)
                scale = float(cb) / float(b_size)
                q_only_seqs = [encoded_queries[s.sample_id] for s in chunk]

                if is_allbranch:
                    assert d1_toks_t is not None
                    suf_ids, suf_mask, pos_ids, true_lens = left_pad_sequences_with_offset(
                        q_only_seqs, tokenizer.pad_token_id, pfx_len, device
                    )
                    need_anc = kl_beta > 0.0 and kl_mode in ("query_context", "query_context_inline")
                    lp77, stu_anc, stu_vmask = _forward_allbranch_tree_train(
                        model=model,
                        trie=trie,
                        d1_toks_t=d1_toks_t,
                        prefix_kv=prefix_kv,
                        pfx_len=pfx_len,
                        suf_ids=suf_ids,
                        suf_mask=suf_mask,
                        pos_ids=pos_ids,
                        true_lens=true_lens,
                        need_anchors=need_anc,
                    )
                    slot_t = torch.tensor(slot_labels, dtype=torch.long, device=device)
                    row_idx = torch.arange(cb, device=device)
                    full_l = -lp77[row_idx, slot_t].mean()
                    if method == "allbranch_hard_neg":
                        assert hard_neg_map is not None
                        subsets = [
                            [y] + hard_neg_map[y][: cfg.hard_neg_k] for y in slot_labels
                        ]
                        sub_t = torch.tensor(subsets, dtype=torch.long, device=device)
                        sub_lp = lp77.gather(dim=1, index=sub_t)
                        sub_target = torch.zeros(cb, dtype=torch.long, device=device)
                        sub_l = F.cross_entropy(sub_lp, sub_target)
                        main_loss = 0.5 * full_l + 0.5 * sub_l
                    else:
                        main_loss = full_l

                    kl_val = lp77.new_tensor(0.0, dtype=torch.float32)
                    if kl_beta > 0.0:
                        assert stu_anc is not None and stu_vmask is not None
                        if kl_mode == "query_context" and ref_kl_cache is not None:
                            id_to_row = ref_kl_cache["id_to_row"]  # type: ignore[assignment]
                            r_rows = torch.tensor(
                                [id_to_row[s.sample_id] for s in chunk], dtype=torch.long
                            )
                            r_idx = ref_kl_cache["ref_idx"][r_rows].to(device)  # type: ignore[index]
                            r_prob = ref_kl_cache["ref_prob"][r_rows].to(device)  # type: ignore[index]
                            r_valid = ref_kl_cache["ref_valid"][r_rows].to(device) & stu_vmask  # type: ignore[index]
                            r_ent = ref_kl_cache["ref_entropy"][r_rows].to(device)  # type: ignore[index]
                            kl_val = _masked_cached_topk_kl(stu_anc, r_idx, r_prob, r_valid, r_ent)
                        else:
                            assert ref_pfx_kv_inline is not None
                            m = suf_ids.shape[1]
                            ref_keep = min(m, abs(min(QUERY_ANCHOR_OFFSETS)))
                            with model.disable_adapter(), torch.no_grad():
                                ref_out, _, _ = forward_left_padded_with_prefix_kv(
                                    model,
                                    ref_pfx_kv_inline,
                                    pfx_len,
                                    suf_ids,
                                    suf_mask,
                                    pos_ids,
                                    detach_prefix=True,
                                    use_cache=False,
                                    logits_to_keep=ref_keep,
                                )
                            ref_anc, ref_vmask = _extract_anchor_logits_and_mask(
                                ref_out.logits, suf_mask, keep_len=ref_keep, trailing_branch_tokens=0
                            )
                            kl_val = _masked_full_kl(stu_anc, ref_anc, stu_vmask & ref_vmask)
                else:
                    full_suffix_seqs: List[List[int]] = []
                    target_seqs: List[List[int]] = []
                    for q_suf, slot_y in zip(q_only_seqs, slot_labels):
                        tgt_seq = list(trie.candidate_token_seqs[slot_y])
                        full_suffix_seqs.append(q_suf + tgt_seq)
                        target_seqs.append(tgt_seq)

                    suf_ids, suf_mask, pos_ids, _ = left_pad_sequences_with_offset(
                        full_suffix_seqs, tokenizer.pad_token_id, pfx_len, device
                    )
                    out, _, _ = forward_left_padded_with_prefix_kv(
                        model,
                        prefix_kv,
                        pfx_len,
                        suf_ids,
                        suf_mask,
                        pos_ids,
                        detach_prefix=True,
                        use_cache=False,
                        logits_to_keep=7,
                    )
                    decision_logits = out.logits[:, 3:6, :]

                    if method == "sft":
                        tgt_t = torch.tensor(target_seqs, dtype=torch.long, device=device)
                        main_loss = F.cross_entropy(
                            decision_logits.float().reshape(-1, decision_logits.size(-1)),
                            tgt_t.reshape(-1),
                        )
                    else:
                        per_sample_steps = [decision_logits[i] for i in range(cb)]
                        if method == "listwise_hard_neg":
                            assert hard_neg_map is not None
                            full_l = trie.batch_path_loss(slot_labels, per_sample_steps)
                            subsets = [[y] + hard_neg_map[y] for y in slot_labels]
                            sub_l = trie.batch_path_loss(
                                slot_labels, per_sample_steps, candidate_subsets=subsets
                            )
                            main_loss = 0.5 * full_l + 0.5 * sub_l
                        elif method == "listwise_random_neg":
                            full_l = trie.batch_path_loss(slot_labels, per_sample_steps)
                            all_cls = list(range(cfg.num_classes))
                            subsets = [
                                [y] + rng.sample([c for c in all_cls if c != y], k=cfg.hard_neg_k)
                                for y in slot_labels
                            ]
                            sub_l = trie.batch_path_loss(
                                slot_labels, per_sample_steps, candidate_subsets=subsets
                            )
                            main_loss = 0.5 * full_l + 0.5 * sub_l
                        else:
                            main_loss = trie.batch_path_loss(slot_labels, per_sample_steps)

                    kl_val = decision_logits.new_tensor(0.0, dtype=torch.float32)
                    if kl_beta > 0.0:
                        assert ref_pfx_kv_inline is not None
                        q_ids, q_mask, q_pos, _ = left_pad_sequences_with_offset(
                            q_only_seqs, tokenizer.pad_token_id, pfx_len, device
                        )
                        with model.disable_adapter(), torch.no_grad():
                            ref_out, _, _ = forward_left_padded_with_prefix_kv(
                                model,
                                ref_pfx_kv_inline,
                                pfx_len,
                                q_ids,
                                q_mask,
                                q_pos,
                                detach_prefix=True,
                                use_cache=False,
                                logits_to_keep=4,
                            )
                        kl_val = _forward_kl_4tokens(
                            out.logits[:, :kl_anchor_tokens, :],
                            ref_out.logits[:, :kl_anchor_tokens, :],
                        )

                loss = main_loss + kl_beta * kl_val
                (loss * scale).backward()
                batch_loss_val += float(loss.item()) * scale
                batch_main_val += float(main_loss.item()) * scale
                batch_kl_val += float(kl_val.item()) * scale

            torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm)
            optimizer.step()
            scheduler.step()

            global_step += 1
            ep_batches += 1
            ep_loss_sum += batch_loss_val
            ep_main_sum += batch_main_val
            ep_kl_sum += batch_kl_val
            step_losses.append(round(batch_loss_val, 4))

        epoch_summaries.append(
            {
                "epoch": ep + 1,
                "avg_total_loss": round(ep_loss_sum / max(ep_batches, 1), 4),
                "avg_main_loss": round(ep_main_sum / max(ep_batches, 1), 4),
                "avg_kl_loss": round(ep_kl_sum / max(ep_batches, 1), 4),
            }
        )
        print(
            f"  [{method} beta={kl_beta} kl={kl_mode}] Epoch {ep+1}/{n_epochs}: "
            f"total={epoch_summaries[-1]['avg_total_loss']:.4f}, "
            f"main={epoch_summaries[-1]['avg_main_loss']:.4f}, "
            f"kl={epoch_summaries[-1]['avg_kl_loss']:.4f}",
            flush=True,
        )

    train_sec = round(time.perf_counter() - t_start, 2)
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_dir))
    info = {
        "method": method,
        "kl_beta": kl_beta,
        "kl_anchor_tokens": kl_anchor_tokens,
        "kl_mode": kl_mode,
        "micro_batch_size": micro_bs,
        "effective_batch_size": cfg.batch_size,
        "epochs": n_epochs,
        "train_samples": len(samples_pool),
        "train_sample_ids": [s.sample_id for s in samples_pool],
        "train_sec": train_sec,
        "epoch_summaries": epoch_summaries,
        "step_losses": step_losses,
    }
    (save_dir / "train_history.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return info
