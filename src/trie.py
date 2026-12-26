"""CandidateTrie over arbitrary real-tokenizer multi-token sequences and Tree-Factorized Loss."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


@dataclass
class TrieNode:
    node_id: int
    prefix_tokens: Tuple[int, ...]
    depth: int
    children: Dict[int, "TrieNode"] = field(default_factory=dict)
    class_idx: Optional[int] = None

    @property
    def valid_next_tokens(self) -> List[int]:
        return sorted(self.children.keys())


class CandidateTrie:
    """Prefix tree over multi-token candidate sequences (works for any tokenizer granularity).

    Supports:
    - Exact tree-factorized probability computation over all K classes
    - Vectorized / batched Teacher-Forcing Tree-Factorized Listwise Loss
    - Dynamic sub-Trie construction for Hard-Negative / Random-Negative subsets
    """

    def __init__(self, candidate_token_seqs: Sequence[Sequence[int]]) -> None:
        self.candidate_token_seqs: List[Tuple[int, ...]] = [tuple(s) for s in candidate_token_seqs]
        self.num_candidates = len(self.candidate_token_seqs)
        self.max_len = max(len(s) for s in self.candidate_token_seqs)
        self.root = TrieNode(node_id=0, prefix_tokens=(), depth=0)
        self._nodes: List[TrieNode] = [self.root]
        self._vec_cache: Dict[torch.device, Dict[str, object]] = {}
        self._build()

    def _build(self) -> None:
        for class_idx, seq in enumerate(self.candidate_token_seqs):
            if not seq:
                raise ValueError(f"Empty token sequence for candidate {class_idx}")
            node = self.root
            for tok in seq:
                if tok not in node.children:
                    child = TrieNode(
                        node_id=len(self._nodes),
                        prefix_tokens=node.prefix_tokens + (tok,),
                        depth=node.depth + 1,
                    )
                    node.children[tok] = child
                    self._nodes.append(child)
                node = node.children[tok]
            if node.class_idx is not None or node.children:
                raise ValueError(f"Prefix collision at candidate {class_idx}: {seq}")
            node.class_idx = class_idx

    @classmethod
    def from_tokenizer(
        cls,
        tokenizer,
        candidate_strings: Sequence[str],
    ) -> "CandidateTrie":
        """Encode candidate suffix strings (e.g., '00]'..'76]') using a real HF tokenizer."""
        seqs: List[List[int]] = []
        for s in candidate_strings:
            ids = tokenizer.encode(s, add_special_tokens=False)
            seqs.append(ids)
        return cls(seqs)

    def leaf_count(self) -> int:
        return sum(1 for n in self._nodes if n.class_idx is not None)

    def non_trivial_internal_nodes(self) -> List[TrieNode]:
        """Nodes with >= 2 valid child transitions (1-child nodes have conditional prob 1.0)."""
        return [n for n in self._nodes if len(n.children) > 1]

    def nodes_by_depth(self) -> Dict[int, List[TrieNode]]:
        """Group non-trivial internal nodes by depth (excluding root at depth 0)."""
        grouped: Dict[int, List[TrieNode]] = {}
        for n in self._nodes:
            if n.depth > 0 and len(n.children) > 1:
                grouped.setdefault(n.depth, []).append(n)
        return grouped

    def log_probs_from_node_logits(
        self, node_logits: Dict[Tuple[int, ...], torch.Tensor]
    ) -> torch.Tensor:
        """Compute exact log P(y=k | x) for all K candidates in float32."""
        device = next(iter(node_logits.values())).device
        log_probs = torch.zeros(self.num_candidates, dtype=torch.float32, device=device)

        def _dfs(node: TrieNode, accum: torch.Tensor) -> None:
            if node.class_idx is not None and not node.children:
                log_probs[node.class_idx] = accum
                return
            valid_toks = node.valid_next_tokens
            if len(valid_toks) == 1:
                _dfs(node.children[valid_toks[0]], accum)
                return

            logits = node_logits[node.prefix_tokens].float()
            idx_t = torch.tensor(valid_toks, dtype=torch.long, device=logits.device)
            branch_lp = F.log_softmax(logits.index_select(0, idx_t), dim=0)
            for pos, tok in enumerate(valid_toks):
                _dfs(node.children[tok], accum + branch_lp[pos])

        _dfs(self.root, torch.tensor(0.0, dtype=torch.float32, device=device))
        return log_probs

    def _get_depth1_vec_tables(self, device: torch.device) -> Dict[str, object]:
        """Precompute and cache per-device index tensors for vectorized depth-0/depth-1 scoring."""
        if device in self._vec_cache:
            return self._vec_cache[device]

        def _follow_unary_to_leaf(node: TrieNode) -> int:
            cur = node
            while cur.class_idx is None:
                vtoks = cur.valid_next_tokens
                if len(vtoks) != 1:
                    raise ValueError(
                        f"batch_log_probs_depth1 supports at most depth-1 non-trivial branching; "
                        f"found non-unary node at depth {cur.depth}: {cur.prefix_tokens}"
                    )
                cur = cur.children[vtoks[0]]
            return cur.class_idx

        root_toks = self.root.valid_next_tokens
        root_toks_t = torch.tensor(root_toks, dtype=torch.long, device=device)

        d1_nodes = self.nodes_by_depth().get(1, [])
        d1_node_set = {n.node_id for n in d1_nodes}
        direct_root_pos: List[int] = []
        direct_class_ids: List[int] = []
        d1_specs: List[Tuple[int, torch.Tensor, torch.Tensor]] = []

        for r_pos, tok in enumerate(root_toks):
            child = self.root.children[tok]
            if child.node_id in d1_node_set:
                c_toks = child.valid_next_tokens
                c_toks_t = torch.tensor(c_toks, dtype=torch.long, device=device)
                c_leaf_ids = [_follow_unary_to_leaf(child.children[ct]) for ct in c_toks]
                c_leaf_ids_t = torch.tensor(c_leaf_ids, dtype=torch.long, device=device)
                d1_pos = next(idx for idx, n in enumerate(d1_nodes) if n.node_id == child.node_id)
                d1_specs.append((r_pos, d1_pos, c_toks_t, c_leaf_ids_t))
            else:
                direct_root_pos.append(r_pos)
                direct_class_ids.append(_follow_unary_to_leaf(child))

        table: Dict[str, object] = {
            "root_toks_t": root_toks_t,
            "direct_root_pos_t": (
                torch.tensor(direct_root_pos, dtype=torch.long, device=device)
                if direct_root_pos
                else None
            ),
            "direct_class_ids_t": (
                torch.tensor(direct_class_ids, dtype=torch.long, device=device)
                if direct_class_ids
                else None
            ),
            "d1_specs": d1_specs,
        }
        self._vec_cache[device] = table
        return table

    def batch_log_probs_depth1(
        self,
        root_logits: torch.Tensor,
        d1_logits: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute exact [B, K] float32 log P(y=k | x) without per-sample Python loops.

        Args:
            root_logits: [B, V] logits at the root branching position.
            d1_logits: Optional [B, D, V] logits ordered to match `self.nodes_by_depth()[1]`.
        """
        device = root_logits.device
        b = root_logits.shape[0]
        table = self._get_depth1_vec_tables(device)
        root_toks_t: torch.Tensor = table["root_toks_t"]  # type: ignore[assignment]
        root_lp = F.log_softmax(root_logits.float().index_select(1, root_toks_t), dim=1)
        out = torch.empty((b, self.num_candidates), dtype=torch.float32, device=device)

        direct_pos_t = table["direct_root_pos_t"]
        direct_cls_t = table["direct_class_ids_t"]
        if direct_pos_t is not None and direct_cls_t is not None:
            out.index_copy_(1, direct_cls_t, root_lp.index_select(1, direct_pos_t))

        d1_specs = table["d1_specs"]
        if d1_specs:
            if d1_logits is None:
                raise ValueError("d1_logits must be provided for tries with non-trivial depth-1 nodes")
            for r_pos, d1_pos, c_toks_t, c_leaf_ids_t in d1_specs:
                node_l = d1_logits[:, d1_pos, :].float().index_select(1, c_toks_t)
                branch_lp = F.log_softmax(node_l, dim=1)
                out.index_copy_(1, c_leaf_ids_t, root_lp[:, r_pos : r_pos + 1] + branch_lp)

        return out

    def path_loss(self, target_class_idx: int, step_logits: torch.Tensor) -> torch.Tensor:
        """Exact Tree-Factorized Listwise Loss for 1 sample given teacher-forced step_logits [L, V]."""
        seq = self.candidate_token_seqs[target_class_idx]
        node = self.root
        total_loss = step_logits.new_tensor(0.0, dtype=torch.float32)
        for step_idx, gold_tok in enumerate(seq):
            valid_toks = node.valid_next_tokens
            if len(valid_toks) > 1:
                idx_t = torch.tensor(valid_toks, dtype=torch.long, device=step_logits.device)
                branch_logits = step_logits[step_idx].float().index_select(0, idx_t)
                gold_pos = valid_toks.index(gold_tok)
                target = torch.tensor(gold_pos, dtype=torch.long, device=step_logits.device)
                total_loss = total_loss + F.cross_entropy(branch_logits.unsqueeze(0), target.unsqueeze(0))
            node = node.children[gold_tok]
        return total_loss

    def batch_path_loss(
        self,
        target_class_ids: Sequence[int],
        per_sample_step_logits: List[torch.Tensor],
        candidate_subsets: Optional[Sequence[Sequence[int]]] = None,
    ) -> torch.Tensor:
        """Compute mean Tree-Factorized Listwise Loss across a batch (supports dynamic sub-Tries)."""
        losses: List[torch.Tensor] = []
        for i, gold_cls in enumerate(target_class_ids):
            if candidate_subsets is None:
                losses.append(self.path_loss(gold_cls, per_sample_step_logits[i]))
            else:
                subset = list(dict.fromkeys([gold_cls] + list(candidate_subsets[i])))
                sub_trie = CandidateTrie([self.candidate_token_seqs[c] for c in subset])
                losses.append(sub_trie.path_loss(0, per_sample_step_logits[i]))
        return torch.stack(losses).mean()
