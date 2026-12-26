"""Central configuration for Topic 3 experiments on Qwen3-0.6B and BANKING77 / BoolQ."""

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import List


TOPIC3_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = TOPIC3_ROOT / "src"
SCRIPTS_DIR = TOPIC3_ROOT / "scripts"
CHECKPOINTS_DIR = TOPIC3_ROOT / "checkpoints"
RESULTS_DIR = TOPIC3_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
REPORT_DIR = TOPIC3_ROOT / "report"
DATA_CACHE_DIR = TOPIC3_ROOT / "data_cache"


def _default_model_path() -> str:
    env_path = os.environ.get("JEV_MODEL_PATH", "").strip()
    if env_path:
        return env_path
    local_ms = (
        TOPIC3_ROOT
        / "model_cache"
        / "models"
        / "Qwen--Qwen3-0.6B"
        / "snapshots"
        / "master"
    )
    if local_ms.exists():
        return str(local_ms)
    return "Qwen/Qwen3-0.6B"


@dataclass
class ExperimentConfig:
    model_name: str = field(default_factory=_default_model_path)
    seed: int = 42

    # Dataset splits (BANKING77 official: 10,003 train / 3,080 test)
    num_classes: int = 77
    val_size: int = 1000
    train_subset_size: int = 1540  # Stratified fallback for MPS; overridden on Cloud GPU/NPU
    default_train_limit: int = 4620  # Explicit training subset limit (0 = full 9,003)
    boolq_eval_limit: int = 500
    order_eval_limit: int = 500

    # LoRA configuration
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    lora_layers: List[int] = field(default_factory=lambda: list(range(12, 28)))

    # Training hyperparameters
    batch_size: int = 16
    eval_batch_size: int = 32
    learning_rate: float = 3.0e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    max_grad_norm: float = 1.0
    max_query_tokens: int = 96
    prefix_refresh_steps: int = 8

    # Post-training variants
    main_epochs: int = 2
    kl_betas: List[float] = field(default_factory=lambda: [0.05, 0.20])
    default_kl_beta: float = 0.05
    hard_neg_k: int = 15

    # Evaluation
    n_bins: int = 15
    top_confusable_k: int = 20

    def configure_for_device(self, device_type: str) -> None:
        """Use all 28 LoRA layers on dedicated CUDA/Ascend NPU accelerators and adapt eval batch size."""
        if device_type in ("cuda", "npu"):
            self.lora_layers = list(range(28))
            self.learning_rate = 2.0e-4
        if device_type == "cuda":
            import torch

            total_mem = torch.cuda.get_device_properties(0).total_memory
            self.eval_batch_size = 16 if total_mem <= 10 * 1024**3 else 32
        env_eval_bs = os.environ.get("JEV_EVAL_BATCH_SIZE", "").strip()
        if env_eval_bs:
            self.eval_batch_size = max(1, int(env_eval_bs))
