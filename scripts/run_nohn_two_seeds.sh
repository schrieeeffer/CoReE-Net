#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-/home/zlx/projects/my-paper/env/bin/python}"
MODEL_PATH="${DOCUNET_MODEL_PATH:-./bert-base-cased/AI-ModelScope/bert-base-cased}"
DATA_DIR="${DOCUNET_DATA_DIR:-./dataset/Re-DocRED}"
GPU_ID="${GPU_ID:-0}"
SEED="${SEED:-2027}"
NAME="${NAME:-abl_nohn_seed${SEED}}"

mkdir -p logs/docred checkpoint/docred submit_result logs/nightly

CUDA_VISIBLE_DEVICES="${GPU_ID}" "$PYTHON_BIN" -u ./train_balanceloss.py \
  --data_dir "$DATA_DIR" \
  --channel_type context-based \
  --bert_lr 3e-5 \
  --transformer_type bert \
  --model_name_or_path "$MODEL_PATH" \
  --train_file train_annotated.json \
  --dev_file dev.json \
  --test_file test.json \
  --train_batch_size 4 \
  --test_batch_size 4 \
  --gradient_accumulation_steps 1 \
  --num_labels 3 \
  --learning_rate 4.5e-4 \
  --max_grad_norm 1.0 \
  --warmup_ratio 0.06 \
  --num_train_epochs 30 \
  --seed "$SEED" \
  --num_class 97 \
  --unet_in_dim 256 \
  --unet_out_dim 256 \
  --down_dim 256 \
  --pos_loss_weight 2.2 \
  --negative_alpha 10 \
  --use_attnres_bert \
  --attnres_last_k 6 \
  --attnres_use_fallback_gate \
  --use_pair_interaction \
  --use_relation_bias \
  --save_path "./checkpoint/docred/${NAME}.pt" \
  --log_dir "./logs/docred/${NAME}.log" \
  > "./logs/docred/${NAME}.stdout" 2>&1
