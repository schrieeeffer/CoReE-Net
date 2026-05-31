#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_DIR="${DOCUNET_DATA_DIR:-./dataset/Re-DocRED}"
MODEL_PATH="${DOCUNET_MODEL_PATH:-./bert-base-cased/AI-ModelScope/bert-base-cased}"
SAVE_PATH="${SAVE_PATH:-./checkpoint/docred/paper_hn.pt}"
LOG_PATH="${LOG_PATH:-./logs/docred/paper_hn.log}"

"$PYTHON_BIN" -u ./train_balanceloss.py \
  --data_dir "$DATA_DIR" \
  --channel_type context-based \
  --bert_lr 3e-5 \
  --transformer_type bert \
  --model_name_or_path "$MODEL_PATH" \
  --train_file train_augmented_hn.json \
  --dev_file dev.json \
  --test_file test.json \
  --train_batch_size 4 \
  --test_batch_size 4 \
  --gradient_accumulation_steps 1 \
  --num_labels 3 \
  --learning_rate 5e-4 \
  --max_grad_norm 1.0 \
  --warmup_ratio 0.06 \
  --num_train_epochs 30 \
  --seed 66 \
  --num_class 97 \
  --unet_in_dim 3 \
  --pos_loss_weight 2.4 \
  --negative_alpha 8 \
  --save_path "$SAVE_PATH" \
  --log_dir "$LOG_PATH"
