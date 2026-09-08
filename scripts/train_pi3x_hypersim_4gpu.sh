#!/usr/bin/env bash
set -euo pipefail

accelerate launch \
  --multi_gpu \
  --num_processes 4 \
  --mixed_precision bf16 \
  scripts/train_pi3.py \
  model=pi3x \
  train=train_pi3x_hypersim \
  data=hypersim \
  name="${RUN_NAME:-pi3x-hypersim-100k}" \
  "$@"
