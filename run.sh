#!/usr/bin/env bash
set -euo pipefail

if [ -d /kaggle/working ]; then
  pip uninstall -q -y onnxruntime onnxruntime-gpu || true
  pip install -q onnxruntime-gpu "huggingface_hub[hf_xet]>=0.34" transformers pyarrow pandas numpy
else
  python3 -m venv .venv
  source .venv/bin/activate
  pip install -U pip
  if command -v nvidia-smi >/dev/null 2>&1; then
    pip install torch --index-url https://download.pytorch.org/whl/cu124
  else
    pip install torch --index-url https://download.pytorch.org/whl/cpu
  fi
  pip install -r requirements.txt
  if command -v nvidia-smi >/dev/null 2>&1; then
    pip uninstall -q -y onnxruntime || true
    pip install onnxruntime-gpu
  fi
fi

python -c "import torch, onnxruntime as o; print(torch.__version__, torch.cuda.is_available(), o.get_available_providers())"
echo "1 GPU/CPU: python train_streaming.py --num-files 14"
