"""Fast MPS fp16 inference engines using left-padded suffix alignment and DynamicCache.crop(-1)."""

import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from data import (
    BankingSample,
    BoolQSample,
    GENERAL_PPL_TEXTS,
    build_boolq_prompt_text,
    build_generative_prompt_text,
    build_query_suffix_text,
    build_shared_prefix_text,
)
from kv_cache_utils import (
    compute_prefix_kv,
    crop_cache_last_token,
    expand_prefix_kv,
    forward_left_padded_with_prefix_kv,
    left_pad_sequences_with_offset,
)
from trie import CandidateTrie


def _parse_generative_prediction(
    text: str,
    labels: Sequence[str],
) -> Tuple[int, str]:
    """Parse generated class ID or intent label; return (pred_id, status)."""
    cleaned = text.strip()
    m = re.search(r"\[?\b(\d{1,2})\b\]?", cleaned)
    if m:
        idx = int(m.group(1))
        if 0 <= idx < len(labels):
            return idx, "valid_id"
        return 0, "out_of_range_id"

    low = cleaned.lower().replace(" ", "_")
    for idx, lbl in enumerate(labels):
        if lbl.lower() in low:
            return idx, "matched_label_text"
    return 0, "invalid_format"


def _traverse_depth1_with_crop(
    model,
    trie: CandidateTrie,
    root_logits: torch.Tensor,
    past_cache,
    base_full_mask: torch.Tensor,
    next_pos_1d: torch.Tensor,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact 77-class probabilities using zero-copy DynamicCache.crop(-1) across depth-1 branches."""
    b = root_logits.shape[0]
    sample_node_logits: List[Dict[Tuple[int, ...], torch.Tensor]] = [
        {(): root_logits[i]} for i in range(b)
    ]
    depth_nodes = trie.nodes_by_depth()

    if 1 in depth_nodes:
        assert max(depth_nodes.keys()) == 1, "Expected <=1 non-trivial internal depth for 2-digit codes"
        d1_nodes = depth_nodes[1]
        nxt_pos = next_pos_1d.unsqueeze(1)  # [B, 1]
        ones_col = torch.ones((b, 1), dtype=base_full_mask.dtype, device=device)
        nxt_mask = torch.cat([base_full_mask, ones_col], dim=1)

        base_cache_len = base_full_mask.shape[1]
        with torch.no_grad():
            for j, node in enumerate(d1_nodes):
                if j > 0:
                    crop_cache_last_token(past_cache, base_cache_len)
                tok_col = torch.full((b, 1), node.prefix_tokens[0], dtype=torch.long, device=device)
                out_d = model(
                    input_ids=tok_col,
                    attention_mask=nxt_mask,
                    position_ids=nxt_pos,
                    past_key_values=past_cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                d_logits = out_d.logits[:, 0, :]
                for i in range(b):
                    sample_node_logits[i][node.prefix_tokens] = d_logits[i]

    log_probs_list: List[np.ndarray] = []
    for i in range(b):
        lp = trie.log_probs_from_node_logits(sample_node_logits[i]).detach().cpu().numpy()
        log_probs_list.append(lp)

    log_probs_arr = np.stack(log_probs_list, axis=0)
    probs_arr = np.exp(log_probs_arr)
    probs_arr /= np.sum(probs_arr, axis=1, keepdims=True)
    return probs_arr, log_probs_arr


class TextGenerativeEngine:
    """Autoregressive greedy text generation baseline (supports prefix-cached batching & uncached bs=1)."""

    def __init__(
        self,
        model,
        tokenizer,
        labels: Sequence[str],
        device: torch.device,
        max_query_tokens: int = 96,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.labels = list(labels)
        self.device = device
        self.max_query_tokens = max_query_tokens
        catalog = "\n".join(f"[{i:02d}] {lbl}" for i, lbl in enumerate(self.labels))
        self.gen_prefix_text = (
            "<|im_start|>system\n"
            "You are a banking customer intent classifier. Output ONLY the matching two-digit ID "
            "in brackets such as [12] and nothing else.<|im_end|>\n"
            "<|im_start|>user\n"
            f"Intent Categories:\n{catalog}\n\n"
            "Customer Query: "
        )
        self.gen_tail_ids = tokenizer.encode(
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            add_special_tokens=False,
        )
        self._prefix_state = None

    def _get_prefix_state(self):
        if self._prefix_state is None:
            self.model.eval()
            ids = self.tokenizer.encode(self.gen_prefix_text, add_special_tokens=False)
            t = torch.tensor([ids], dtype=torch.long, device=self.device)
            kv = compute_prefix_kv(self.model, t, with_grad=False)
            self._prefix_state = (kv, len(ids))
        return self._prefix_state

    def predict_uncached_single(
        self,
        samples: Sequence[BankingSample],
        max_new_tokens: int = 8,
    ) -> List[int]:
        """Uncached bs=1 autoregressive generation for honest online latency benchmarking."""
        self.model.eval()
        preds: List[int] = []
        for s in samples:
            prompt = build_generative_prompt_text(s.text, self.labels)
            enc = self.tokenizer([prompt], return_tensors="pt").to(self.device)
            plen = enc["input_ids"].shape[1]
            with torch.no_grad():
                gen = self.model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            txt = self.tokenizer.decode(gen[0, plen:], skip_special_tokens=True)
            pid, _ = _parse_generative_prediction(txt, self.labels)
            preds.append(pid)
        return preds

    def predict(
        self,
        samples: Sequence[BankingSample],
        batch_size: int = 32,
        max_new_tokens: int = 8,
    ) -> Tuple[List[int], Dict[str, float]]:
        """Prefix-cached greedy autoregressive decoding across batches."""
        self.model.eval()
        prefix_kv, prefix_len = self._get_prefix_state()
        preds: List[int] = []
        status_counts: Dict[str, int] = {
            "valid_id": 0,
            "out_of_range_id": 0,
            "matched_label_text": 0,
            "invalid_format": 0,
        }
        total_gen_tokens = 0
        budget = max(8, self.max_query_tokens - len(self.gen_tail_ids))
        eos_id = self.tokenizer.eos_token_id

        for start in range(0, len(samples), batch_size):
            batch = samples[start : start + batch_size]
            b = len(batch)
            suf_seqs = [
                self.tokenizer.encode(s.text, add_special_tokens=False)[:budget] + self.gen_tail_ids
                for s in batch
            ]
            suf_ids, suf_mask, pos_ids, true_lens = left_pad_sequences_with_offset(
                suf_seqs, self.tokenizer.pad_token_id, prefix_len, self.device
            )
            with torch.no_grad():
                out, past, cur_mask = forward_left_padded_with_prefix_kv(
                    self.model,
                    prefix_kv,
                    prefix_len,
                    suf_ids,
                    suf_mask,
                    pos_ids,
                    detach_prefix=True,
                    use_cache=True,
                    logits_to_keep=1,
                )
                next_tok = torch.argmax(out.logits[:, 0, :], dim=-1, keepdim=True)  # [B, 1]
                gen_cols = [next_tok]
                cur_pos = (prefix_len + true_lens).unsqueeze(1)

                for _ in range(max_new_tokens - 1):
                    cur_mask = torch.cat(
                        [cur_mask, torch.ones((b, 1), dtype=cur_mask.dtype, device=self.device)],
                        dim=1,
                    )
                    out = self.model(
                        input_ids=next_tok,
                        attention_mask=cur_mask,
                        position_ids=cur_pos,
                        past_key_values=past,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    next_tok = torch.argmax(out.logits[:, 0, :], dim=-1, keepdim=True)
                    gen_cols.append(next_tok)
                    cur_pos = cur_pos + 1

            gen_mat = torch.cat(gen_cols, dim=1).cpu().tolist()
            for row in gen_mat:
                if eos_id in row:
                    valid_part = row[: row.index(eos_id)]
                    total_gen_tokens += len(valid_part) + 1
                else:
                    valid_part = row
                    total_gen_tokens += len(row)
                txt = self.tokenizer.decode(valid_part, skip_special_tokens=True)
                pid, st = _parse_generative_prediction(txt, self.labels)
                preds.append(pid)
                status_counts[st] += 1

        n = max(len(samples), 1)
        stats = {
            "valid_id_rate": round(status_counts["valid_id"] / n, 4),
            "invalid_or_oob_rate": round(
                (status_counts["out_of_range_id"] + status_counts["invalid_format"]) / n, 4
            ),
            "avg_generated_tokens": round(total_gen_tokens / n, 2),
        }
        return preds, stats


class UncachedTrieEngine:
    """Full-sequence Trie scoring without cross-sample prefix KV cache (ground truth & speedup baseline)."""

    def __init__(self, model, tokenizer, labels: Sequence[str], trie: CandidateTrie, device: torch.device) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.labels = list(labels)
        self.trie = trie
        self.device = device
        self.prefix_ids = tokenizer.encode(build_shared_prefix_text(self.labels), add_special_tokens=False)
        self.tail_trigger_ids = tokenizer.encode(
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nBest answer: [",
            add_special_tokens=False,
        )

    def predict_probs(
        self,
        samples: Sequence[BankingSample],
        batch_size: int = 4,
        max_query_tokens: int = 96,
    ) -> Tuple[np.ndarray, np.ndarray]:
        self.model.eval()
        budget = max(8, max_query_tokens - len(self.tail_trigger_ids))
        all_p, all_lp = [], []

        for start in range(0, len(samples), batch_size):
            batch = samples[start : start + batch_size]
            seqs = [
                self.prefix_ids
                + self.tokenizer.encode(s.text, add_special_tokens=False)[:budget]
                + self.tail_trigger_ids
                for s in batch
            ]
            inp, mask, pos_ids, true_lens = left_pad_sequences_with_offset(
                seqs, self.tokenizer.pad_token_id, 0, self.device
            )
            with torch.no_grad():
                out = self.model(
                    input_ids=inp,
                    attention_mask=mask,
                    position_ids=pos_ids,
                    use_cache=True,
                    logits_to_keep=1,
                )
            p, lp = _traverse_depth1_with_crop(
                self.model,
                self.trie,
                out.logits[:, 0, :],
                out.past_key_values,
                mask,
                true_lens,
                self.device,
            )
            all_p.append(p)
            all_lp.append(lp)

        return np.concatenate(all_p, axis=0), np.concatenate(all_lp, axis=0)


class CachedTrieEngine:
    """Fast Jev Trie decision engine using Shared-Prefix KV-Cache + DynamicCache.crop(-1)."""

    def __init__(
        self,
        model,
        tokenizer,
        labels: Sequence[str],
        trie: CandidateTrie,
        device: torch.device,
        max_query_tokens: int = 96,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.labels = list(labels)
        self.trie = trie
        self.device = device
        self.max_query_tokens = max_query_tokens
        self.tail_trigger_ids = tokenizer.encode(
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nBest answer: [",
            add_special_tokens=False,
        )
        self._prefix_cache: Dict[Tuple[int, ...], Tuple[torch.Tensor, object, int]] = {}

    def _get_prefix_state(self, permutation: Optional[Sequence[int]] = None):
        key = tuple(permutation) if permutation is not None else tuple(range(len(self.labels)))
        if key not in self._prefix_cache:
            self.model.eval()
            text = build_shared_prefix_text(self.labels, permutation=permutation)
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            t = torch.tensor([ids], dtype=torch.long, device=self.device)
            kv = compute_prefix_kv(self.model, t, with_grad=False)
            self._prefix_cache[key] = (t, kv, len(ids))
        return self._prefix_cache[key]

    def invalidate_cache(self) -> None:
        self._prefix_cache.clear()

    def _encode_suffix(self, query_text: str) -> List[int]:
        q_ids = self.tokenizer.encode(query_text, add_special_tokens=False)
        budget = max(8, self.max_query_tokens - len(self.tail_trigger_ids))
        return q_ids[:budget] + self.tail_trigger_ids

    def predict_probs(
        self,
        samples: Sequence[BankingSample],
        batch_size: int = 32,
        permutation: Optional[Sequence[int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute exact 77-class probabilities in original label index order (0..76)."""
        self.model.eval()
        _, prefix_kv, prefix_len = self._get_prefix_state(permutation)
        all_p, all_lp = [], []

        for start in range(0, len(samples), batch_size):
            batch = samples[start : start + batch_size]
            suf_seqs = [self._encode_suffix(s.text) for s in batch]
            suf_ids, suf_mask, pos_ids, true_lens = left_pad_sequences_with_offset(
                suf_seqs, self.tokenizer.pad_token_id, prefix_len, self.device
            )
            with torch.no_grad():
                out, past, full_mask = forward_left_padded_with_prefix_kv(
                    self.model,
                    prefix_kv,
                    prefix_len,
                    suf_ids,
                    suf_mask,
                    pos_ids,
                    detach_prefix=True,
                    use_cache=True,
                    logits_to_keep=1,
                )
            p, lp = _traverse_depth1_with_crop(
                self.model,
                self.trie,
                out.logits[:, 0, :],
                past,
                full_mask,
                prefix_len + true_lens,
                self.device,
            )
            if permutation is not None:
                inv_p = np.zeros_like(p)
                inv_lp = np.zeros_like(lp)
                for slot_idx, orig_idx in enumerate(permutation):
                    inv_p[:, orig_idx] = p[:, slot_idx]
                    inv_lp[:, orig_idx] = lp[:, slot_idx]
                p, lp = inv_p, inv_lp
            all_p.append(p)
            all_lp.append(lp)

        return np.concatenate(all_p, axis=0), np.concatenate(all_lp, axis=0)


class ParallelTrieEngine:
    """Single-pass parallel tree-attention Jev Trie decision engine.

    Appends all non-trivial depth-1 branch tokens after the left-padded query suffix
    and isolates them with a 4D additive tree mask so all K class probabilities are
    computed in a single forward pass with no suffix KV-cache mutation or cropping.
    """

    def __init__(
        self,
        model,
        tokenizer,
        labels: Sequence[str],
        trie: CandidateTrie,
        device: torch.device,
        max_query_tokens: int = 96,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.labels = list(labels)
        self.trie = trie
        self.device = device
        self.max_query_tokens = max_query_tokens
        self.tail_trigger_ids = tokenizer.encode(
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nBest answer: [",
            add_special_tokens=False,
        )
        self._prefix_cache: Dict[Tuple[int, ...], Tuple[torch.Tensor, object, int]] = {}
        self._fallback_cached: Optional[CachedTrieEngine] = None
        depth_nodes = trie.nodes_by_depth()
        self._max_nontrivial_depth = max(depth_nodes.keys()) if depth_nodes else 0
        self._d1_nodes = depth_nodes.get(1, [])
        self._d1_toks_t: Optional[torch.Tensor] = (
            torch.tensor([n.prefix_tokens[0] for n in self._d1_nodes], dtype=torch.long, device=device)
            if self._d1_nodes
            else None
        )

    def _get_prefix_state(self, permutation: Optional[Sequence[int]] = None):
        key = tuple(permutation) if permutation is not None else tuple(range(len(self.labels)))
        if key not in self._prefix_cache:
            self.model.eval()
            text = build_shared_prefix_text(self.labels, permutation=permutation)
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            t = torch.tensor([ids], dtype=torch.long, device=self.device)
            kv = compute_prefix_kv(self.model, t, with_grad=False)
            self._prefix_cache[key] = (t, kv, len(ids))
        return self._prefix_cache[key]

    def invalidate_cache(self) -> None:
        self._prefix_cache.clear()
        if self._fallback_cached is not None:
            self._fallback_cached.invalidate_cache()

    def _encode_suffix(self, query_text: str) -> List[int]:
        q_ids = self.tokenizer.encode(query_text, add_special_tokens=False)
        budget = max(8, self.max_query_tokens - len(self.tail_trigger_ids))
        return q_ids[:budget] + self.tail_trigger_ids

    def predict_probs(
        self,
        samples: Sequence[BankingSample],
        batch_size: int = 16,
        permutation: Optional[Sequence[int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute exact K-class probabilities in original label index order (0..K-1)."""
        if self._max_nontrivial_depth > 1:
            if self._fallback_cached is None:
                self._fallback_cached = CachedTrieEngine(
                    self.model,
                    self.tokenizer,
                    self.labels,
                    self.trie,
                    self.device,
                    self.max_query_tokens,
                )
            return self._fallback_cached.predict_probs(
                samples, batch_size=batch_size, permutation=permutation
            )

        self.model.eval()
        _, prefix_kv, prefix_len = self._get_prefix_state(permutation)
        model_dtype = next(self.model.parameters()).dtype
        min_val = torch.finfo(model_dtype).min
        zero_t = torch.zeros(1, dtype=model_dtype, device=self.device)
        min_t = torch.tensor(min_val, dtype=model_dtype, device=self.device)
        perm_arr = np.asarray(permutation, dtype=np.int64) if permutation is not None else None
        d = len(self._d1_nodes)

        all_p, all_lp = [], []
        for start in range(0, len(samples), batch_size):
            batch = samples[start : start + batch_size]
            b = len(batch)
            suf_seqs = [self._encode_suffix(s.text) for s in batch]
            suf_ids, suf_mask, pos_ids, true_lens = left_pad_sequences_with_offset(
                suf_seqs, self.tokenizer.pad_token_id, prefix_len, self.device
            )

            if d == 0:
                with torch.no_grad():
                    out, _, _ = forward_left_padded_with_prefix_kv(
                        self.model,
                        prefix_kv,
                        prefix_len,
                        suf_ids,
                        suf_mask,
                        pos_ids,
                        detach_prefix=True,
                        use_cache=False,
                        logits_to_keep=1,
                    )
                    log_probs_t = self.trie.batch_log_probs_depth1(out.logits[:, 0, :], None)
            else:
                m = suf_ids.shape[1]
                assert self._d1_toks_t is not None
                inp = torch.cat([suf_ids, self._d1_toks_t.unsqueeze(0).expand(b, -1)], dim=1)
                d1_pos = (prefix_len + true_lens).unsqueeze(1).expand(b, d)
                pos = torch.cat([pos_ids, d1_pos], dim=1)

                total_kv = prefix_len + m + d
                mask4d = torch.full((b, 1, m + d, total_kv), min_val, dtype=model_dtype, device=self.device)
                # All query + branch tokens attend to the shared prefix
                mask4d[:, 0, :, :prefix_len] = 0.0
                # Causal suffix attention restricted to non-pad suffix tokens
                suf_bool = suf_mask.bool()
                causal_m = torch.tril(torch.ones((m, m), dtype=torch.bool, device=self.device))
                valid_suf = suf_bool.unsqueeze(1) & causal_m.unsqueeze(0)
                mask4d[:, 0, :m, prefix_len : prefix_len + m] = torch.where(valid_suf, zero_t, min_t)
                # Depth-1 branch tokens attend to all valid suffix tokens
                branch_suf = suf_bool.unsqueeze(1).expand(b, d, m)
                mask4d[:, 0, m:, prefix_len : prefix_len + m] = torch.where(branch_suf, zero_t, min_t)
                # Depth-1 branch tokens attend only to themselves (diagonal isolation)
                diag_d = torch.eye(d, dtype=torch.bool, device=self.device).unsqueeze(0).expand(b, -1, -1)
                mask4d[:, 0, m:, prefix_len + m :] = torch.where(diag_d, zero_t, min_t)

                past = expand_prefix_kv(prefix_kv, b, detach=True)
                with torch.no_grad():
                    out = self.model(
                        input_ids=inp,
                        attention_mask=mask4d,
                        position_ids=pos,
                        past_key_values=past,
                        use_cache=False,
                        logits_to_keep=1 + d,
                    )
                    log_probs_t = self.trie.batch_log_probs_depth1(
                        out.logits[:, 0, :], out.logits[:, 1:, :]
                    )

            lp = log_probs_t.detach().cpu().numpy()
            p = np.exp(lp.astype(np.float64))
            p /= np.sum(p, axis=1, keepdims=True)
            if perm_arr is not None:
                inv_p = np.empty_like(p)
                inv_lp = np.empty_like(lp)
                inv_p[:, perm_arr] = p
                inv_lp[:, perm_arr] = lp
                p, lp = inv_p, inv_lp
            all_p.append(p)
            all_lp.append(lp)

        return np.concatenate(all_p, axis=0), np.concatenate(all_lp, axis=0)


class AnyJevCalibrator:
    """Training-free AnyJev debiasing: Label Prior Division + Cyclic Option Rotation."""

    @staticmethod
    def estimate_prior(engine: CachedTrieEngine) -> np.ndarray:
        probes = [
            BankingSample("p0", "N/A", 0, ""),
            BankingSample("p1", "", 0, ""),
            BankingSample("p2", "unknown query", 0, ""),
        ]
        p, _ = engine.predict_probs(probes, batch_size=3)
        mean_p = np.mean(p, axis=0)
        return mean_p / np.sum(mean_p)

    @staticmethod
    def apply_prior_division(
        probs: np.ndarray,
        prior: np.ndarray,
        alpha: float = 0.5,
        eps: float = 1e-8,
    ) -> Tuple[np.ndarray, np.ndarray]:
        adj = probs / np.power(np.clip(prior[None, :], eps, 1.0), alpha)
        adj /= np.sum(adj, axis=1, keepdims=True)
        return adj, np.log(np.clip(adj, eps, 1.0))

    @staticmethod
    def tune_prior_alpha(
        val_probs: np.ndarray,
        val_labels: Sequence[int],
        prior: np.ndarray,
    ) -> float:
        yt = np.asarray(val_labels)
        best_alpha, best_acc = 0.0, -1.0
        for alpha in np.linspace(0.0, 1.0, 11):
            adj, _ = AnyJevCalibrator.apply_prior_division(val_probs, prior, float(alpha))
            acc = float(np.mean(np.argmax(adj, axis=1) == yt))
            if acc > best_acc:
                best_acc = acc
                best_alpha = float(alpha)
        return round(best_alpha, 2)

    @staticmethod
    def predict_cyclic_rotation(
        engine: CachedTrieEngine,
        samples: Sequence[BankingSample],
        num_rotations: int = 4,
        batch_size: int = 32,
    ) -> Tuple[np.ndarray, np.ndarray]:
        k = len(engine.labels)
        step = max(1, k // num_rotations)
        acc_probs = np.zeros((len(samples), k), dtype=np.float64)
        for r in range(num_rotations):
            shift = (r * step) % k
            perm = [(i + shift) % k for i in range(k)]
            p, _ = engine.predict_probs(samples, batch_size=batch_size, permutation=perm)
            acc_probs += p
        acc_probs /= num_rotations
        acc_probs /= np.sum(acc_probs, axis=1, keepdims=True)
        return acc_probs, np.log(np.clip(acc_probs, 1e-12, 1.0))


def evaluate_boolq_jev(
    model,
    tokenizer,
    samples: Sequence[BoolQSample],
    device: torch.device,
    batch_size: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate zero-shot structured Jev binary decision on BoolQ ('0]' vs '1]')."""
    model.eval()
    trie = CandidateTrie.from_tokenizer(tokenizer, ["0]", "1]"])
    all_p, all_lp = [], []
    for start in range(0, len(samples), batch_size):
        batch = samples[start : start + batch_size]
        seqs = [tokenizer.encode(build_boolq_prompt_text(s), add_special_tokens=False) for s in batch]
        inp, mask, pos_ids, _ = left_pad_sequences_with_offset(
            seqs, tokenizer.pad_token_id, 0, device
        )
        with torch.no_grad():
            out = model(
                input_ids=inp,
                attention_mask=mask,
                position_ids=pos_ids,
                use_cache=False,
                logits_to_keep=1,
            )
            lp_t = trie.batch_log_probs_depth1(out.logits[:, 0, :], None)
        lp = lp_t.detach().cpu().numpy()
        p = np.exp(lp.astype(np.float64))
        p /= np.sum(p, axis=1, keepdims=True)
        all_p.append(p)
        all_lp.append(lp)
    return np.concatenate(all_p, axis=0), np.concatenate(all_lp, axis=0)


def evaluate_general_ppl(
    model,
    tokenizer,
    device: torch.device,
    texts: Sequence[str] = GENERAL_PPL_TEXTS,
) -> float:
    """Measure language modeling perplexity on general non-banking passages."""
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    with torch.no_grad():
        for txt in texts:
            ids = tokenizer.encode(txt, add_special_tokens=True)
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            logits = model(input_ids=inp).logits.float()
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = inp[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction="sum",
            )
            total_nll += float(loss.item())
            total_tokens += shift_labels.numel()
    return float(np.exp(total_nll / max(total_tokens, 1)))
