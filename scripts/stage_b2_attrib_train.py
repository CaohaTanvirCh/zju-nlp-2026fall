"""Attribution controls for the B2 champion: 2x2 (LoRA target x epochs) design.

Existing cells (from Stage B2, same data/loss/KL):
  attn x 2 epochs : b2_full_allbranch_hardneg_kl       (88.28% test)
  attn+mlp x 3 ep : b2_full_allbranch_hardneg_kl_mlp   (91.36% test)
New cells:
  attn-only x 3 epochs : b2c_attn3
  attn+mlp x 2 epochs  : b2c_mlp2
All other settings are copied from the B2 champion spec (all 9,003, allbranch_hard_neg,
full-SFT hard-neg map, Query-Context KL beta=.10, micro_bs=8, seed=42).
"""
import argparse
import json
import sys
import time
from pathlib import Path

WORK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORK / "src"))

from transformers import AutoTokenizer
from config import CHECKPOINTS_DIR, ExperimentConfig
from data import load_banking77_splits
from device_utils import empty_device_cache, get_device_and_dtype, load_causal_lm
from trainer import train_lora_variant
from trie import CandidateTrie

OUT = WORK / "stage_b2_results"
ATTRIB = OUT / "attrib"
ALL_ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]
ALL_MLP = ALL_ATTN + ["gate_proj", "up_proj", "down_proj"]

RUNS = {
    "b2c_attn3": {
        "purpose": "Attribution cell: attention-only LoRA, 3 epochs (same allbranch_hard_neg + KL .10 + 9003 as champion).",
        "method": "allbranch_hard_neg", "beta": 0.10, "kl_mode": "query_context",
        "limit": None, "epochs": 3, "lora": "attention", "hard_neg": "full_sft",
    },
    "b2c_mlp2": {
        "purpose": "Attribution cell: Attention+MLP LoRA, 2 epochs (same allbranch_hard_neg + KL .10 + 9003 as champion).",
        "method": "allbranch_hard_neg", "beta": 0.10, "kl_mode": "query_context",
        "limit": None, "epochs": 2, "lora": "all", "hard_neg": "full_sft",
    },
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", choices=sorted(RUNS), required=True)
    args = parser.parse_args()
    ATTRIB.mkdir(parents=True, exist_ok=True)
    cfg = ExperimentConfig()
    device, dtype = get_device_and_dtype()
    cfg.configure_for_device(device.type)
    tok = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    train_s, _, _, labels = load_banking77_splits(cfg.val_size, cfg.seed)
    trie = CandidateTrie.from_tokenizer(tok, [f"{i:02d}]" for i in range(cfg.num_classes)])
    hn_full = {
        int(k): v
        for k, v in json.loads((OUT / "hard_neg_map_full_sft.json").read_text(encoding="utf-8")).items()
    }
    print(f"Attribution controls: device={device} dtype={dtype} eff_bs={cfg.batch_size} micro_bs=8 seed={cfg.seed}", flush=True)
    for name in args.runs:
        spec = RUNS[name]
        save_dir = CHECKPOINTS_DIR / name
        if (save_dir / "adapter_config.json").exists() and (save_dir / "train_history.json").exists():
            print(f"[Skip existing] {name}", flush=True)
            continue
        print(f"\n=== Attribution run {name}: {spec['purpose']} ===", flush=True)
        print(json.dumps(spec, ensure_ascii=False), flush=True)
        cfg.lora_target_modules = ALL_MLP if spec["lora"] == "all" else ALL_ATTN
        base_model = load_causal_lm(cfg.model_name, dtype, device)
        t0 = time.perf_counter()
        info = train_lora_variant(
            base_model=base_model, tokenizer=tok, trie=trie, labels=labels,
            train_samples=train_s, cfg=cfg, device=device,
            method=spec["method"], save_dir=save_dir,
            kl_beta=spec["beta"], kl_anchor_tokens=3, kl_mode=spec["kl_mode"],
            kl_cache_path=(OUT / "ref_kl_cache_9003.pt"),
            micro_batch_size=8, hard_neg_map=hn_full,
            epochs=spec["epochs"], max_samples=spec["limit"],
        )
        elapsed = time.perf_counter() - t0
        record = {"name": name, "spec": spec, "elapsed_sec": round(elapsed, 2), "info": info}
        (ATTRIB / f"train_{name}.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"DONE {name}: {elapsed:.1f}s train_sec={info['train_sec']:.1f}s", flush=True)
        del base_model
        empty_device_cache(device)
    print("ATTRIB_TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
