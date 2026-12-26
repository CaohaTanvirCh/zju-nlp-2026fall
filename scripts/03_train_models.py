"""Step 3: Train LoRA post-training variants on Qwen3-0.6B + BANKING77 with explicit CLI control."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from transformers import AutoTokenizer

from config import CHECKPOINTS_DIR, ExperimentConfig, RESULTS_DIR
from data import load_banking77_splits
from device_utils import empty_device_cache, get_device_and_dtype, load_causal_lm
from trainer import train_lora_variant
from trie import CandidateTrie


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Topic 3 LoRA post-training variants")
    parser.add_argument(
        "--train-limit",
        type=int,
        default=4620,
        help="Explicit stratified training limit (0 = use all 9,003 training samples; default 4620 -> 4556 capped at 60/class).",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override number of epochs.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=None,
        help="Optional subset of variant names to train.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ExperimentConfig()
    if args.seed is not None:
        cfg.seed = args.seed
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    device, dtype = get_device_and_dtype()
    cfg.configure_for_device(device.type)

    base_info = json.loads((RESULTS_DIR / "baselines_metrics.json").read_text(encoding="utf-8"))
    hard_neg_map = {int(k): v for k, v in base_info["hard_neg_map"].items()}

    train_limit = None if args.train_limit == 0 else args.train_limit
    n_epochs = args.epochs if args.epochs is not None else cfg.main_epochs
    print(f"Device={device}, seed={cfg.seed}, epochs={n_epochs}, train_limit={train_limit or 'ALL (9,003)'}")

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_s, _, _, labels = load_banking77_splits(cfg.val_size, cfg.seed)
    trie = CandidateTrie.from_tokenizer(tokenizer, [f"{i:02d}]" for i in range(cfg.num_classes)])

    runs = [
        ("sft", "sft", 0.0, n_epochs, train_limit),
        ("listwise_beta0", "listwise_trie", 0.0, n_epochs, train_limit),
        ("listwise_kl_005", "listwise_kl", 0.05, n_epochs, train_limit),
        ("listwise_kl_020", "listwise_kl", 0.20, n_epochs, train_limit),
        ("listwise_random_neg", "listwise_random_neg", 0.05, n_epochs, train_limit),
        ("listwise_hard_neg", "listwise_hard_neg", 0.05, n_epochs, train_limit),
        ("listwise_order_perturb", "listwise_order_perturb", 0.05, n_epochs, train_limit),
    ]
    if args.variants:
        wanted = set(args.variants)
        runs = [r for r in runs if r[0] in wanted]

    summaries = {}
    for run_name, method, beta, epochs, limit in runs:
        save_dir = CHECKPOINTS_DIR / run_name
        if (save_dir / "adapter_config.json").exists() and (save_dir / "train_history.json").exists():
            print(f"\n[Skip existing] {run_name}")
            summaries[run_name] = json.loads((save_dir / "train_history.json").read_text(encoding="utf-8"))
            continue

        print(f"\n=== Training {run_name} (method={method}, beta={beta}, epochs={epochs}, n={limit or len(train_s)}) ===")
        base_model = load_causal_lm(cfg.model_name, dtype, device)
        info = train_lora_variant(
            base_model=base_model,
            tokenizer=tokenizer,
            trie=trie,
            labels=labels,
            train_samples=train_s,
            cfg=cfg,
            device=device,
            method=method,
            save_dir=save_dir,
            kl_beta=beta,
            hard_neg_map=hard_neg_map if method == "listwise_hard_neg" else None,
            epochs=epochs,
            max_samples=limit,
        )
        summaries[run_name] = info
        del base_model
        empty_device_cache(device)

    (RESULTS_DIR / "train_summaries.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nRequested LoRA variants trained and saved to checkpoints/.")


if __name__ == "__main__":
    main()
