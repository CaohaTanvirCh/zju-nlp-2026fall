"""Shared-Prefix KV-Cache helpers with cross-version DynamicCache compatibility (v4.51+ & v5.x)."""

from typing import List, Tuple

import torch
from transformers import DynamicCache

from device_utils import transformers_major_version


def extract_kv_pairs(cache) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Extract (key, value) tensor pairs per layer across transformers cache versions."""
    if hasattr(cache, "layers"):
        return [(layer.keys, layer.values) for layer in cache.layers]
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        return list(zip(cache.key_cache, cache.value_cache))
    return list(cache)


def build_cache_from_pairs(pairs: List[Tuple[torch.Tensor, torch.Tensor]]) -> DynamicCache:
    """Create a fresh DynamicCache populated with (key, value) tensors per layer."""
    cache = DynamicCache()
    for layer_idx, (k, v) in enumerate(pairs):
        cache.update(k, v, layer_idx)
    return cache


def crop_cache_last_token(cache, target_seq_len: int) -> None:
    """Drop the last appended token from DynamicCache across transformers v4 and v5 APIs."""
    if transformers_major_version() >= 5:
        cache.crop(-1)
    else:
        cache.crop(target_seq_len)


def compute_prefix_kv(
    model,
    prefix_ids: torch.Tensor,
    with_grad: bool = False,
):
    """Run forward pass on [1, L_pre] prefix_ids with logits_to_keep=1 to save memory."""
    if with_grad:
        out = model(input_ids=prefix_ids, use_cache=True, logits_to_keep=1)
    else:
        with torch.no_grad():
            out = model(input_ids=prefix_ids, use_cache=True, logits_to_keep=1)
    return out.past_key_values


def expand_prefix_kv(
    prefix_kv,
    batch_size: int,
    detach: bool = True,
) -> DynamicCache:
    """Create a fresh batch-expanded DynamicCache without mutating source prefix_kv."""
    pairs = extract_kv_pairs(prefix_kv)
    expanded_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for k, v in pairs:
        k_src = k.detach() if detach else k
        v_src = v.detach() if detach else v
        expanded_pairs.append(
            (
                k_src.expand(batch_size, -1, -1, -1).contiguous(),
                v_src.expand(batch_size, -1, -1, -1).contiguous(),
            )
        )
    return build_cache_from_pairs(expanded_pairs)


def left_pad_sequences_with_offset(
    seqs: List[List[int]],
    pad_token_id: int,
    prefix_len: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Left-pad variable-length token ID lists so every sequence ends at column max_len - 1."""
    max_len = max(len(s) for s in seqs)
    b = len(seqs)
    input_ids = torch.full((b, max_len), pad_token_id, dtype=torch.long, device=device)
    suffix_mask = torch.zeros((b, max_len), dtype=torch.long, device=device)
    pos_ids = torch.full((b, max_len), prefix_len, dtype=torch.long, device=device)
    true_lens = torch.zeros((b,), dtype=torch.long, device=device)

    for i, s in enumerate(seqs):
        n = len(s)
        pad_n = max_len - n
        input_ids[i, pad_n:] = torch.tensor(s, dtype=torch.long, device=device)
        suffix_mask[i, pad_n:] = 1
        pos_ids[i, pad_n:] = torch.arange(prefix_len, prefix_len + n, dtype=torch.long, device=device)
        true_lens[i] = n

    return input_ids, suffix_mask, pos_ids, true_lens


def forward_left_padded_with_prefix_kv(
    model,
    prefix_kv,
    prefix_len: int,
    suffix_ids: torch.Tensor,
    suffix_mask: torch.Tensor,
    pos_ids: torch.Tensor,
    detach_prefix: bool = True,
    use_cache: bool = False,
    logits_to_keep: int = 1,
):
    """Forward left-padded suffix conditioned on shared prefix KV cache."""
    b = suffix_ids.shape[0]
    device = suffix_ids.device
    past = expand_prefix_kv(prefix_kv, b, detach=detach_prefix)
    prefix_mask = torch.ones((b, prefix_len), dtype=suffix_mask.dtype, device=device)
    full_mask = torch.cat([prefix_mask, suffix_mask], dim=1)
    out = model(
        input_ids=suffix_ids,
        attention_mask=full_mask,
        position_ids=pos_ids,
        past_key_values=past,
        use_cache=use_cache,
        logits_to_keep=logits_to_keep,
    )
    return out, past, full_mask
