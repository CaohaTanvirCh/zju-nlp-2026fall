"""Evaluate Stage B LoRA checkpoints with the fast ParallelTrieEngine.

Default is validation only; test evaluation is reserved for the validation-selected
candidate and is reported separately.
"""
import argparse
import json
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORK / "src"))

import numpy as np
from peft import PeftModel
from transformers import AutoTokenizer

from config import CHECKPOINTS_DIR, ExperimentConfig, RESULTS_DIR
from data import load_banking77_splits
from device_utils import empty_device_cache, get_device_and_dtype, load_causal_lm
from engine import ParallelTrieEngine
from trie import CandidateTrie

OUT = WORK / "stage_b_results"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--names", nargs="+", required=True)
    parser.add_argument("--split", choices=["val", "test", "both"], default="val")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = ExperimentConfig()
    device, dtype = get_device_and_dtype()
    cfg.configure_for_device(device.type)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    _, val_s, test_s, labels = load_banking77_splits(cfg.val_size, cfg.seed)
    trie = CandidateTrie.from_tokenizer(tokenizer, [f"{i:02d}]" for i in range(cfg.num_classes)])
    y_val = np.asarray([s.label_id for s in val_s], dtype=np.int64)
    y_test = np.asarray([s.label_id for s in test_s], dtype=np.int64)
    summary = {}
    if (OUT / "eval_summary.json").exists():
        summary = json.loads((OUT / "eval_summary.json").read_text())
    print(f"Stage B eval: device={device} dtype={dtype} eval_batch={cfg.eval_batch_size}", flush=True)
    for name in args.names:
        ckpt = CHECKPOINTS_DIR / name
        if not (ckpt / "adapter_config.json").exists():
            raise FileNotFoundError(ckpt)
        base = load_causal_lm(cfg.model_name, dtype, device)
        model = PeftModel.from_pretrained(base, str(ckpt)).to(device)
        model.eval()
        eng = ParallelTrieEngine(model, tokenizer, labels, trie, device, cfg.max_query_tokens)
        rec = summary.setdefault(name, {})
        if args.split in ("val", "both"):
            p, lp = eng.predict_probs(val_s, batch_size=cfg.eval_batch_size)
            acc = float((p.argmax(1) == y_val).mean())
            rec["val_acc"] = round(acc, 4)
            np.savez_compressed(OUT / f"{name}_val_probs.npz", probs=p.astype(np.float32), log_probs=lp.astype(np.float32), y=y_val)
            print(f"VAL_ACC {name} = {acc:.4f}", flush=True)
        if args.split in ("test", "both"):
            p, lp = eng.predict_probs(test_s, batch_size=cfg.eval_batch_size)
            acc = float((p.argmax(1) == y_test).mean())
            rec["test_acc"] = round(acc, 4)
            np.savez_compressed(OUT / f"{name}_test_probs.npz", probs=p.astype(np.float32), log_probs=lp.astype(np.float32), y=y_test)
            print(f"TEST_ACC {name} = {acc:.4f}", flush=True)
        summary[name] = rec
        (OUT / "eval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        del model, base, eng
        empty_device_cache(device)
    print("EVAL_SUMMARY", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
