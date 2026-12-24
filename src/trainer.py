"""Fast MPS fp16 LoRA post-training with left-padded suffix alignment and logits_to_keep=7."""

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
    forward_left_padded_with_prefix_kv,
    left_pad_sequences_with_offset,
)
from trie import CandidateTrie


def create_lora_qwen3(base_model, cfg: ExperimentConfig):
    """Attach LoRA adapters to upper semantic/decision layers of Qwen3-0.6B."""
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
    """Compute token-averaged forward KL D_KL(P_ref || P_theta) in float32 over 4 anchor tokens."""
    s_lp = F.log_softmax(student_logits_4.float(), dim=-1)
    t_p = F.softmax(teacher_logits_4.float().detach(), dim=-1)
    return F.kl_div(s_lp, t_p, reduction="batchmean") / student_logits_4.size(1)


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
    hard_neg_map: Optional[Dict[int, List[int]]] = None,
    epochs: Optional[int] = None,
    max_samples: Optional[int] = None,
) -> Dict[str, object]:
    """Train LoRA variant using left-padded suffix alignment and logits_to_keep=7."""
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    assert all(len(seq) == 3 for seq in trie.candidate_token_seqs), "Expected 3-token target codes"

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

    tail_trigger_ids = tokenizer.encode(
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nBest answer: [",
        add_special_tokens=False,
    )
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

    fixed_ref_prefix_kv = None
    if kl_beta > 0.0 and method != "listwise_order_perturb":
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
    cached_train_prefix_kv = None

    for ep in range(n_epochs):
        model.train()
        rng.shuffle(samples_pool)
        ep_loss_sum = 0.0
        ep_main_sum = 0.0
        ep_kl_sum = 0.0
        ep_batches = 0

        for start in range(0, len(samples_pool), cfg.batch_size):
            batch = samples_pool[start : start + cfg.batch_size]
            b_size = len(batch)

            if method == "listwise_order_perturb":
                perm = list(range(cfg.num_classes))
                rng.shuffle(perm)
                orig_to_slot = {orig: slot for slot, orig in enumerate(perm)}
                pfx_ids = tokenizer.encode(
                    build_shared_prefix_text(labels, permutation=perm),
                    add_special_tokens=False,
                )
                pfx_t = torch.tensor([pfx_ids], dtype=torch.long, device=device)
                pfx_len = len(pfx_ids)
                slot_labels = [orig_to_slot[s.label_id] for s in batch]
                prefix_kv = compute_prefix_kv(model, pfx_t, with_grad=False)
            else:
                pfx_t = default_prefix_t
                pfx_len = default_prefix_len
                slot_labels = [s.label_id for s in batch]
                if cached_train_prefix_kv is None or (global_step % cfg.prefix_refresh_steps == 0):
                    cached_train_prefix_kv = compute_prefix_kv(model, pfx_t, with_grad=False)
                prefix_kv = cached_train_prefix_kv

            q_only_seqs: List[List[int]] = []
            full_suffix_seqs: List[List[int]] = []
            target_seqs: List[List[int]] = []
            for s, slot_y in zip(batch, slot_labels):
                q_suf = encoded_queries[s.sample_id]
                tgt_seq = list(trie.candidate_token_seqs[slot_y])
                q_only_seqs.append(q_suf)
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
            # out.logits: [B, 7, V] -> indices 3:6 predict the 3 target tokens; 0:4 are the 4 prompt anchor tokens
            decision_logits = out.logits[:, 3:6, :]

            if method == "sft":
                tgt_t = torch.tensor(target_seqs, dtype=torch.long, device=device)  # [B, 3]
                main_loss = F.cross_entropy(
                    decision_logits.float().reshape(-1, decision_logits.size(-1)),
                    tgt_t.reshape(-1),
                )
            else:
                per_sample_steps = [decision_logits[i] for i in range(b_size)]
                if method == "listwise_hard_neg":
                    assert hard_neg_map is not None
                    full_l = trie.batch_path_loss(slot_labels, per_sample_steps)
                    subsets = [[y] + hard_neg_map[y] for y in slot_labels]
                    sub_l = trie.batch_path_loss(slot_labels, per_sample_steps, candidate_subsets=subsets)
                    main_loss = 0.5 * full_l + 0.5 * sub_l
                elif method == "listwise_random_neg":
                    full_l = trie.batch_path_loss(slot_labels, per_sample_steps)
                    all_cls = list(range(cfg.num_classes))
                    subsets = [
                        [y] + rng.sample([c for c in all_cls if c != y], k=cfg.hard_neg_k)
                        for y in slot_labels
                    ]
                    sub_l = trie.batch_path_loss(slot_labels, per_sample_steps, candidate_subsets=subsets)
                    main_loss = 0.5 * full_l + 0.5 * sub_l
                else:
                    main_loss = trie.batch_path_loss(slot_labels, per_sample_steps)

            kl_val = decision_logits.new_tensor(0.0, dtype=torch.float32)
            if kl_beta > 0.0:
                q_ids, q_mask, q_pos, _ = left_pad_sequences_with_offset(
                    q_only_seqs, tokenizer.pad_token_id, pfx_len, device
                )
                with model.disable_adapter(), torch.no_grad():
                    ref_pfx_kv = (
                        fixed_ref_prefix_kv
                        if fixed_ref_prefix_kv is not None
                        else compute_prefix_kv(model, pfx_t, with_grad=False)
                    )
                    ref_out, _, _ = forward_left_padded_with_prefix_kv(
                        model,
                        ref_pfx_kv,
                        pfx_len,
                        q_ids,
                        q_mask,
                        q_pos,
                        detach_prefix=True,
                        use_cache=False,
                        logits_to_keep=4,
                    )
                kl_val = _forward_kl_4tokens(out.logits[:, 0:4, :], ref_out.logits)

            loss = main_loss + kl_beta * kl_val
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm)
            optimizer.step()
            scheduler.step()

            global_step += 1
            ep_batches += 1
            ep_loss_sum += float(loss.item())
            ep_main_sum += float(main_loss.item())
            ep_kl_sum += float(kl_val.item())
            step_losses.append(round(float(loss.item()), 4))

        epoch_summaries.append(
            {
                "epoch": ep + 1,
                "avg_total_loss": round(ep_loss_sum / max(ep_batches, 1), 4),
                "avg_main_loss": round(ep_main_sum / max(ep_batches, 1), 4),
                "avg_kl_loss": round(ep_kl_sum / max(ep_batches, 1), 4),
            }
        )
        print(
            f"  [{method} beta={kl_beta}] Epoch {ep+1}/{n_epochs}: "
            f"total={epoch_summaries[-1]['avg_total_loss']:.4f}, "
            f"main={epoch_summaries[-1]['avg_main_loss']:.4f}, "
            f"kl={epoch_summaries[-1]['avg_kl_loss']:.4f}"
        )

    train_sec = round(time.perf_counter() - t_start, 2)
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_dir))
    info = {
        "method": method,
        "kl_beta": kl_beta,
        "epochs": n_epochs,
        "train_samples": len(samples_pool),
        "train_sec": train_sec,
        "epoch_summaries": epoch_summaries,
        "step_losses": step_losses,
    }
    (save_dir / "train_history.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return info
