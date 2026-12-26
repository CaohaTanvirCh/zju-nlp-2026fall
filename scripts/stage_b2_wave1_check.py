"""Quick check on Wave 1 checkpoints (Val Acc, BoolQ, pred_1_rate, PPL)."""
import sys
from pathlib import Path
import numpy as np

WORK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORK / "src"))

from peft import PeftModel
from transformers import AutoTokenizer
from config import ExperimentConfig
from data import load_banking77_splits, load_boolq_val
from device_utils import empty_device_cache, get_device_and_dtype, load_causal_lm
from engine import ParallelTrieEngine, evaluate_boolq_jev, evaluate_general_ppl
from trie import CandidateTrie


def main() -> None:
    cfg = ExperimentConfig()
    device, dtype = get_device_and_dtype()
    cfg.configure_for_device(device.type)
    tok = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    _, val_s, _, labels = load_banking77_splits(cfg.val_size, cfg.seed)
    bq = load_boolq_val(500)
    ybq = np.asarray([s.label_id for s in bq])
    yv = np.asarray([s.label_id for s in val_s])
    trie = CandidateTrie.from_tokenizer(tok, [f"{i:02d}]" for i in range(77)])

    for ck in ["b2_allbranch_hardneg_4556", "b2_full_tree_kl"]:
        base = load_causal_lm(cfg.model_name, dtype, device)
        m = PeftModel.from_pretrained(base, str(WORK / "checkpoints" / ck)).to(device).eval()
        eng = ParallelTrieEngine(m, tok, labels, trie, device, cfg.max_query_tokens)
        vp, _ = eng.predict_probs(val_s, batch_size=cfg.eval_batch_size)
        bp, _ = evaluate_boolq_jev(m, tok, bq, device, batch_size=cfg.eval_batch_size)
        ppl = evaluate_general_ppl(m, tok, device)
        pred1 = float(bp.argmax(1).mean())
        mp1 = float(bp[:, 1].mean())
        print(
            f"{ck}: Val={(vp.argmax(1)==yv).mean():.4f} | "
            f"BoolQ={(bp.argmax(1)==ybq).mean():.4f} (pred_1_rate={pred1:.4f}, mean_p1={mp1:.4f}) | "
            f"PPL={ppl:.3f}",
            flush=True,
        )
        del m, base, eng
        empty_device_cache(device)


if __name__ == "__main__":
    main()
