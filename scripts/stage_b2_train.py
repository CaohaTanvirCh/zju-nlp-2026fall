"""Stage B2 training runner: pre-registered 5-model All-Branch Listwise suite.

All runs use effective batch_size=16 via micro_batch_size=8 (grad_accum=2) to keep peak VRAM
safely under ~6.3 GiB on RTX 4060 8GB and eliminate WDDM paging.

Usage:
  JEV_MODEL_PATH=... python -u scripts/stage_b2_train.py
  JEV_MODEL_PATH=... python -u scripts/stage_b2_train.py --runs b2_allbranch_hardneg_4556 b2_full_tree_kl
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
ALL_ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]
ALL_MLP = ALL_ATTN + ["gate_proj", "up_proj", "down_proj"]

RUN_SPECS = {
    "b2_allbranch_hardneg_4556": {
        "method": "allbranch_hard_neg",
        "beta": 0.05,
        "kl_mode": "query_context",
        "limit": 4620,
        "epochs": 2,
        "lora": "attention",
        "hard_neg": "sft",
        "purpose": "Pure algorithmic ablation at 4,556 scale: All-Branch 1-Pass HardNeg (SFT-mined) + Query-Context KL.",
    },
    "b2_full_tree_kl": {
        "method": "allbranch_listwise",
        "beta": 0.10,
        "kl_mode": "query_context",
        "limit": None,
        "epochs": 2,
        "lora": "attention",
        "hard_neg": None,
        "purpose": "Full 9,003 control vs b_full_sft: All-Branch Tree-Listwise + Query-Context KL (beta=0.10).",
    },
    "b2_full_allbranch_hardneg_kl": {
        "method": "allbranch_hard_neg",
        "beta": 0.10,
        "kl_mode": "query_context",
        "limit": None,
        "epochs": 2,
        "lora": "attention",
        "hard_neg": "full_sft",
        "purpose": "Full 9,003 ablation: All-Branch Semantic HardNeg (full-SFT-mined) + Query-Context KL (beta=0.10).",
    },
    "b2_full_allbranch_hardneg_kl_mlp": {
        "method": "allbranch_hard_neg",
        "beta": 0.10,
        "kl_mode": "query_context",
        "limit": None,
        "epochs": 3,
        "lora": "all",
        "hard_neg": "full_sft",
        "purpose": "Champion candidate: Full 9,003 + 3 epochs + Attention+MLP LoRA + All-Branch Semantic HardNeg + KL.",
    },
    "b2_order_curriculum_kl": {
        "method": "allbranch_order_curriculum",
        "beta": 0.10,
        "kl_mode": "query_context_inline",
        "limit": None,
        "epochs": 2,
        "lora": "attention",
        "hard_neg": None,
        "purpose": "Order-robustness fix: Curriculum (canonical/cyclic/random) + All-Branch Tree + inline Query-Context KL.",
    },
}

DEFAULT_ORDER = [
    "b2_allbranch_hardneg_4556",
    "b2_full_tree_kl",
    "b2_full_allbranch_hardneg_kl",
    "b2_full_allbranch_hardneg_kl_mlp",
    "b2_order_curriculum_kl",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", choices=DEFAULT_ORDER, default=DEFAULT_ORDER)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    cfg = ExperimentConfig()
    device, dtype = get_device_and_dtype()
    cfg.configure_for_device(device.type)

    tok = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    train_s, _, _, labels = load_banking77_splits(cfg.val_size, cfg.seed)
    trie = CandidateTrie.from_tokenizer(tok, [f"{i:02d}]" for i in range(cfg.num_classes)])

    hn_sft = {
        int(k): v
        for k, v in json.loads((WORK / "stage_b_results" / "hard_neg_map_sft.json").read_text(encoding="utf-8")).items()
    }
    hn_full = {
        int(k): v
        for k, v in json.loads((OUT / "hard_neg_map_full_sft.json").read_text(encoding="utf-8")).items()
    }

    print(
        f"Stage B2 train: device={device} dtype={dtype} eff_bs={cfg.batch_size} "
        f"micro_bs={args.micro_batch_size} seed={cfg.seed} runs={args.runs}",
        flush=True,
    )

    for name in args.runs:
        spec = RUN_SPECS[name]
        save_dir = CHECKPOINTS_DIR / name
        if (save_dir / "adapter_config.json").exists() and (save_dir / "train_history.json").exists():
            print(f"\n[Skip existing] {name}", flush=True)
            continue

        print(f"\n=== Training {name}: {spec['purpose']} ===", flush=True)
        print(json.dumps(spec, ensure_ascii=False), flush=True)
        cfg.lora_target_modules = ALL_MLP if spec["lora"] == "all" else ALL_ATTN
        hn_map = hn_sft if spec["hard_neg"] == "sft" else (hn_full if spec["hard_neg"] == "full_sft" else None)
        cache_tag = "4556" if spec["limit"] is not None else "9003"
        kl_cache_path = (OUT / f"ref_kl_cache_{cache_tag}.pt") if spec["kl_mode"] == "query_context" else None

        base_model = load_causal_lm(cfg.model_name, dtype, device)
        t0 = time.perf_counter()
        info = train_lora_variant(
            base_model=base_model,
            tokenizer=tok,
            trie=trie,
            labels=labels,
            train_samples=train_s,
            cfg=cfg,
            device=device,
            method=spec["method"],
            save_dir=save_dir,
            kl_beta=spec["beta"],
            kl_anchor_tokens=3,
            kl_mode=spec["kl_mode"],
            kl_cache_path=kl_cache_path,
            micro_batch_size=args.micro_batch_size,
            hard_neg_map=hn_map,
            epochs=spec["epochs"],
            max_samples=spec["limit"],
        )
        elapsed = time.perf_counter() - t0
        record = {"name": name, "spec": spec, "elapsed_sec": round(elapsed, 2), "info": info}
        (OUT / f"train_{name}.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"DONE {name}: {elapsed:.1f}s (train_sec={info['train_sec']:.1f}s, "
            f"n={info['train_samples']}, epochs={info['epochs']})",
            flush=True,
        )
        del base_model
        empty_device_cache(device)

    print("\nALL_STAGE_B2_TRAINING_DONE", flush=True)


if __name__ == "__main__":
    main()
