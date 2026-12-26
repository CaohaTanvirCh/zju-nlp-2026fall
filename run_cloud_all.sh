#!/usr/bin/env bash
set -euo pipefail

export HF_HOME=/tmp/hf_cache
export MODELSCOPE_CACHE=/tmp/ms_cache
export TORCH_HOME=/tmp/torch_cache
export PIP_CACHE_DIR=/tmp/pip_cache
export PIP_INDEX_URL=https://mirrors.huaweicloud.com/repository/pypi/simple
export HF_ENDPOINT=https://hf-mirror.com
export TOKENIZERS_PARALLELISM=false

mkdir -p /tmp/hf_cache /tmp/ms_cache /tmp/torch_cache /tmp/pip_cache results checkpoints

if ! python -c "import torch" 2>/dev/null; then
  for p in /home/ma-user/anaconda3/envs/PyTorch-*/bin /opt/conda/envs/PyTorch-*/bin /home/ma-user/anaconda3/bin; do
    if [ -x "$p/python" ] && "$p/python" -c "import torch" 2>/dev/null; then
      export PATH="$p:$PATH"
      break
    fi
  done
fi

PY_VER=$(python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "=== Cloud Python: $PY_VER ==="
if ! python -c "import torch" 2>/dev/null; then
  echo "Detected torch import conflict (likely triton version); removing triton..."
  pip uninstall -y triton || true
fi
python -c "
import torch
print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())
try:
    import torch_npu
    print('torch_npu:', torch_npu.__version__, 'npu:', torch.npu.is_available())
except Exception as e:
    print('torch_npu not active:', e)
"

if python -c "import sys, torch; tv=tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2]); raise SystemExit(0 if (sys.version_info < (3, 10) or tv < (2, 4)) else 1)"; then
  echo "Installing torch<2.4 / py<3.10 compatible transformers/peft/accelerate (without touching torch)..."
  pip install -q "transformers>=4.51.3,<4.54.0" "peft>=0.13.0,<0.16.0" "accelerate>=0.34.0,<1.1.0" "huggingface_hub>=0.26.0,<1.0.0" safetensors modelscope scipy
else
  echo "Installing modern transformers/peft/accelerate (without touching torch)..."
  pip install -q "transformers>=4.51.3" peft accelerate safetensors modelscope scipy
fi

echo "=== Downloading Qwen/Qwen3-0.6B via ModelScope to /tmp ==="
export JEV_MODEL_PATH=$(python -c "
from modelscope import snapshot_download
print(snapshot_download('Qwen/Qwen3-0.6B', cache_dir='/tmp/ms_cache'))
")
echo "JEV_MODEL_PATH=$JEV_MODEL_PATH"

echo "=== Step 1: Verify & Benchmark ==="
python -u scripts/01_setup_and_verify.py 2>&1 | tee cloud_run.log

echo "=== Step 2: Baselines (3,080 Test + BoolQ + PPL + Latency) ==="
python -u scripts/02_eval_baselines.py 2>&1 | tee -a cloud_run.log

echo "=== Step 3: Train 7 LoRA Post-Training Variants ==="
python -u scripts/03_train_models.py 2>&1 | tee -a cloud_run.log

echo "=== Step 4: Full Evaluation & BONUS ==="
python -u scripts/04_eval_all_and_bonus.py 2>&1 | tee -a cloud_run.log

echo "=== Packing results to /home/ma-user/work/topic3_cloud_results.tar.gz ==="
mkdir -p /home/ma-user/work
tar -czf /home/ma-user/work/topic3_cloud_results.tar.gz \
  results \
  checkpoints/*/train_history.json \
  checkpoints/*/adapter_config.json \
  checkpoints/*/adapter_model.safetensors \
  cloud_run.log
ls -lh /home/ma-user/work/topic3_cloud_results.tar.gz
echo "=== ALL_CLOUD_EXPERIMENTS_DONE ==="
