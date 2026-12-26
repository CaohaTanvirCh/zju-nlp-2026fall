"""Stage B training runner with explicit, pre-registered experiment specs.

Usage (from stage_b_work):
  JEV_MODEL_PATH=... ../.venv/bin/python -u scripts/stage_b_train.py --runs b_kl_anchor3_4556 b_full_sft

New checkpoints are stored under checkpoints/<run_name>; Stage A's 7 checkpoints are untouched.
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

WORKFLOW_RESULTS = WORK / "stage_b_results"

# Pre-registered Stage B candidate definitions. "limit": 4620 -> effective 4,556 capped at 60/class;
# None -> full 9,003 train split. Changes versus the matched Stage A baseline are explicit.
RUN_SPECS = {
    "b_kl_anchor3_4556": {
        "method": "listwise_kl", "beta": 0.05, "limit": 4620, "epochs": 2,
        "anchor_tokens": 3, "lora": "attention",
        "purpose": "Isolate KL-anchor fix: exclude decision-root position from KL anchors; same 4556 data as Stage A.",
    },
    "b_full_sft": {
        "method": "sft", "beta": 0.0, "limit": None, "epochs": 2,
        "anchor_tokens": 4, "lora": "attention",
        "purpose": "Data-scale control: SFT on the full 9,003 train split.",
    },
    "b_full_tree_kl_anchor3": {
        "method": "listwise_kl", "beta": 0.05, "limit": None, "epochs": 2,
        "anchor_tokens": 3, "lora": "attention",
        "purpose": "Combine data scale with anchor-fixed Tree-Listwise+KL.",
    },
    "b_full_sft_mlp": {
        "method": "sft", "beta": 0.0, "limit": None, "epochs": 2,
        "anchor_tokens": 4, "lora": "all",
        "purpose": "Capacity test: full-data SFT with LoRA also on MLP projections.",
    },
    "b_hardneg_sft_4556": {
        "method": "listwise_hard_neg", "beta": 0.05, "limit": 4620, "epochs": 2,
        "anchor_tokens": 3, "lora": "attention", "hard_neg": "sft",
        "purpose": "Two-stage semantic HardNeg: mine hard negatives from SFT validation probs (same 4556 data, anchor-fixed).",
    },
    "b_full_tree_kl_anchor3_mlp": {
        "method": "listwise_kl", "beta": 0.05, "limit": None, "epochs": 2,
        "anchor_tokens": 3, "lora": "all",
        "purpose": "Capacity test on top of full-data anchor-fixed Tree-Listwise+KL.",
    },
    "b_sft_mlp_4556": {
        "method": "sft", "beta": 0.0, "limit": 4620, "epochs": 2,
        "anchor_tokens": 4, "lora": "all",
        "purpose": "Isolate MLP LoRA capacity at the original 4556 data scale.",
    },
}
ALL_ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]
ALL_MLP = ALL_ATTN + ["gate_proj", "up_proj", "down_proj"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", choices=sorted(RUN_SPECS), required=True)
    args = parser.parse_args()
    WORKFLOW_RESULTS.mkdir(parents=True, exist_ok=True)
    cfg = ExperimentConfig()
    device, dtype = get_device_and_dtype()
    cfg.configure_for_device(device.type)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_s, _, _, labels = load_banking77_splits(cfg.val_size, cfg.seed)
    trie = CandidateTrie.from_tokenizer(tokenizer, [f"{i:02d}]" for i in range(cfg.num_classes)])
    sft_hard_map = {
        int(k): v
        for k, v in json.loads((WORKFLOW_RESULTS / "hard_neg_map_sft.json").read_text()).items()
    }
    print(f"Stage B train: device={device} dtype={dtype} batch={cfg.batch_size} seed={cfg.seed}", flush=True)
    for name in args.runs:
        spec = RUN_SPECS[name]
        save_dir = CHECKPOINTS_DIR / name
        if (save_dir / "adapter_config.json").exists() and (save_dir / "train_history.json").exists():
            print(f"[skip existing] {name}", flush=True)
            continue
        print(f"\n=== {name}: {spec['purpose']} ===", flush=True)
        print(json.dumps(spec, ensure_ascii=False), flush=True)
        cfg.lora_target_modules = ALL_MLP if spec["lora"] == "all" else ALL_ATTN
        model = load_causal_lm(cfg.model_name, dtype, device)
        t0 = time.time()
        info = train_lora_variant(
            base_model=model,
            tokenizer=tokenizer,
            trie=trie,
            labels=labels,
            train_samples=train_s,
            cfg=cfg,
            device=device,
            method=spec["method"],
            save_dir=save_dir,
            kl_beta=spec["beta"],
            kl_anchor_tokens=spec["anchor_tokens"],
            hard_neg_map=sft_hard_map if spec.get("hard_neg") == "sft" else None,
            epochs=spec["epochs"],
            max_samples=spec["limit"],
        )
        elapsed = time.time() - t0
        record = {
            "name": name, "spec": spec, "elapsed_sec": round(elapsed, 2), "info": info,
        }
        (WORKFLOW_RESULTS / f"train_{name}.json").write_text(json.dumps(record, ensure_ascii=False, indent=2))
        print(f"DONE {name}: {elapsed:.1f}s train_samples={info['train_samples']} epochs={info['epochs']}", flush=True)
        del model
        empty_device_cache(device)


if __name__ == "__main__":
    main()
