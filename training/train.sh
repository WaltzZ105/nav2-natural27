#!/usr/bin/env bash
set -euo pipefail
: "${NAV2_DATA:?set to the extracted archive directory}"
: "${NAV2_MODEL:?set to the local Qwen3.5-4B model directory}"
: "${NAV2_RUN:?set to a dedicated run directory}"
base=$(cd "$(dirname "$0")" && pwd)
release=$(cd "$NAV2_DATA/expert_natural27_20261213" && pwd)
export EGG_MODEL=$(cd "$NAV2_MODEL" && pwd)
mkdir -p "$NAV2_RUN"
cd "$NAV2_RUN"
export PYTHONPATH="$base/src:$base/vendor${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
python -c 'import torch; assert torch.cuda.device_count()==2, "Expose exactly two GPUs"'
mkdir -p published logs
python "$base/src/natural27.py" "$release"
cp "$base/config/"{episode_band.npy,probe-?.json} .
for micro in 128 64 32 16 8; do
  log="logs/train-$(date +%s)-$micro.log"
  if python -m torch.distributed.run --standalone --nproc-per-node=2 "$base/src/train.py" \
      --work "$PWD" --release "$release" --model "$EGG_MODEL" --publish "$PWD/published" \
      --workers 4 --split "$micro" >"$log" 2>&1; then
    exit 0
  fi
  tail -40 "$log"
  grep -Eiq 'CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED' "$log" || exit 1
done
exit 1
