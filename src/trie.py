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
