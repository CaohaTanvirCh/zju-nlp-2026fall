"""Cross-backend device, dtype, attention, and transformers-version helpers (CUDA / Ascend NPU / MPS / CPU)."""

from typing import Tuple

import torch
import transformers

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass


def transformers_major_version() -> int:
    return int(transformers.__version__.split(".")[0])


def get_device_and_dtype() -> Tuple[torch.device, torch.dtype]:
    """Select accelerator in priority CUDA -> Ascend NPU -> MPS -> CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda:0"), torch.float16
    if hasattr(torch, "npu") and torch.npu.is_available():
        return torch.device("npu:0"), torch.float16
    if torch.backends.mps.is_available():
        return torch.device("mps"), torch.float16
    return torch.device("cpu"), torch.float32


def get_attn_implementation(device: torch.device) -> str:
    """Use eager attention on Ascend NPU or PyTorch < 2.3 (e.g. P100 CUDA 2.1.0); sdpa elsewhere."""
    torch_ver = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
    if device.type == "npu" or torch_ver < (2, 3):
        return "eager"
    return "sdpa"


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "npu":
        torch.npu.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def empty_device_cache(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "npu":
        torch.npu.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def load_causal_lm(model_name: str, dtype: torch.dtype, device: torch.device):
    """Load AutoModelForCausalLM safely across transformers v4.51+ and v5.x."""
    from transformers import AutoModelForCausalLM

    attn_impl = get_attn_implementation(device)
    kwargs = {
        "low_cpu_mem_usage": True,
        "attn_implementation": attn_impl,
        "trust_remote_code": True,
    }
    if transformers_major_version() >= 5:
        kwargs["dtype"] = dtype
    else:
        kwargs["torch_dtype"] = dtype

    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    return model.to(device)
