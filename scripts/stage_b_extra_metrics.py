"""Compute Stage B full-data SFT general PPL, BoolQ transfer and a timing spot check."""
import json
import sys
import time
from pathlib import Path

WORK = Path("/home/chilia/nlp/code/test/stage_b_work")
OUT = WORK / "stage_b_results"
sys.path.insert(0, str(WORK / "src"))
import numpy as np
from peft import PeftModel
from transformers import AutoTokenizer

from config import ExperimentConfig
from data import load_boolq_val
from device_utils import get_device_and_dtype, load_causal_lm, sync_device
from engine import evaluate_boolq_jev, evaluate_general_ppl, ParallelTrieEngine
from trie import CandidateTrie
from data import load_banking77_splits

cfg = ExperimentConfig()
device, dtype = get_device_and_dtype()
cfg.configure_for_device(device.type)
tok = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=True)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
base = load_causal_lm(cfg.model_name, dtype, device)
model = PeftModel.from_pretrained(base, str(WORK / "checkpoints/b_full_sft")).to(device)
model.eval()
print("device", device, dtype, flush=True)
ppl = evaluate_general_ppl(model, tok, device)
print("general_ppl", ppl, flush=True)
bq = load_boolq_val(500)
bp, _ = evaluate_boolq_jev(model, tok, bq, device, batch_size=cfg.eval_batch_size)
bq_acc = float((bp.argmax(1) == np.asarray([s.label_id for s in bq])).mean())
print("boolq_acc", bq_acc, flush=True)
_, _, test_s, labels = load_banking77_splits(cfg.val_size, cfg.seed)
trie = CandidateTrie.from_tokenizer(tok, [f"{i:02d}]" for i in range(cfg.num_classes)])
eng = ParallelTrieEngine(model, tok, labels, trie, device, cfg.max_query_tokens)
_ = eng.predict_probs(test_s[:16], batch_size=cfg.eval_batch_size)
sync_device(device)
t0 = time.perf_counter()
p, _ = eng.predict_probs(test_s, batch_size=cfg.eval_batch_size)
sync_device(device)
ms = (time.perf_counter() - t0) * 1000 / len(test_s)
print("parallel_test_ms_per_sample", ms, flush=True)
res = {"general_ppl": float(ppl), "boolq_acc": float(bq_acc), "parallel_test_ms_per_sample": float(ms)}
(OUT / "stage_b_extra_metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print("saved", OUT / "stage_b_extra_metrics.json")
