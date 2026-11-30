#!/bin/bash
#SBATCH --job-name=dream-cart-vae
#SBATCH --partition=longq
#SBATCH --qos=longq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/dream-cart-vae-%j.out
#SBATCH --error=logs/dream-cart-vae-%j.err

set -euo pipefail

cd /home1/kalidas_7/Vamshi/HTG_Work/world_models/dream_cart
mkdir -p logs

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

echo "job_id=${SLURM_JOB_ID}"
echo "host=$(hostname)"
nvidia-smi
python - <<'PY'
import torch
print("torch", torch.__version__)
print("torch_cuda", torch.version.cuda)
print("cuda_available", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable inside the Slurm job")
print("gpu", torch.cuda.get_device_name(0))
PY

python -u -m train.train_vae \
  --data-root /scratch/kalidas_7/wm_data/dream_cart_cropped \
  --checkpoint-dir checkpoints/vae_50epochs \
  --latent-dim 64 \
  --batch-size 1024 \
  --epochs 50 \
  --learning-rate 3e-4 \
  --weight-decay 1e-5 \
  --beta 1e-4 \
  --free-bits 0.0 \
  --kl-warmup-epochs 5 \
  --num-workers 2 \
  --seed 7 \
  --device cuda
