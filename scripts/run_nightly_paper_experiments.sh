#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-/home/zlx/projects/my-paper/env/bin/python}"
MODEL_PATH="${DOCUNET_MODEL_PATH:-./bert-base-cased/AI-ModelScope/bert-base-cased}"
DATA_DIR="${DOCUNET_DATA_DIR:-./dataset/Re-DocRED}"
GPU_ID="${GPU_ID:-0}"
QUEUE_NAME="${QUEUE_NAME:-queue}"

mkdir -p logs/docred checkpoint/docred submit_result logs/nightly

run_exp() {
  local name="$1"
  local seed="$2"
  local train_file="$3"
  local use_attnres="$4"
  local use_gate="$5"

  local log_path="./logs/docred/${name}.log"
  local save_path="./checkpoint/docred/${name}.pt"
  local stdout_path="./logs/docred/${name}.stdout"

  echo "[$(date '+%F %T')] START ${name} seed=${seed} train=${train_file} attnres=${use_attnres} gate=${use_gate}" | tee -a "logs/nightly/${QUEUE_NAME}.status"

  local extra_args=()
  if [[ "${use_attnres}" == "1" ]]; then
    extra_args+=(--use_attnres_bert --attnres_last_k 6)
    if [[ "${use_gate}" == "1" ]]; then
      extra_args+=(--attnres_use_fallback_gate)
    fi
  fi

  CUDA_VISIBLE_DEVICES="${GPU_ID}" "$PYTHON_BIN" -u ./train_balanceloss.py \
    --data_dir "$DATA_DIR" \
    --channel_type context-based \
    --bert_lr 3e-5 \
    --transformer_type bert \
    --model_name_or_path "$MODEL_PATH" \
    --train_file "$train_file" \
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
    --seed "$seed" \
    --num_class 97 \
    --unet_in_dim 256 \
    --unet_out_dim 256 \
    --down_dim 256 \
    --pos_loss_weight 2.2 \
    --negative_alpha 10 \
    --use_pair_interaction \
    --use_relation_bias \
    --save_path "$save_path" \
    --log_dir "$log_path" \
    "${extra_args[@]}" > "$stdout_path" 2>&1

  echo "[$(date '+%F %T')] DONE ${name}" | tee -a "logs/nightly/${QUEUE_NAME}.status"
}

case "${QUEUE_NAME}" in
  gpu0)
    run_exp "attnres_seed2027" 2027 train_augmented_hn.json 1 1
    run_exp "attnres_seed3408" 3408 train_augmented_hn.json 1 1
    run_exp "abl_noattn_seed2028" 2028 train_augmented_hn.json 0 0
    ;;
  gpu1)
    run_exp "attnres_nogate_seed2027" 2027 train_augmented_hn.json 1 0
    run_exp "attnres_nogate_seed3408" 3408 train_augmented_hn.json 1 0
    run_exp "abl_nohn_seed2028" 2028 train_annotated.json 1 1
    ;;
  *)
    echo "Unknown QUEUE_NAME=${QUEUE_NAME}; expected gpu0 or gpu1" >&2
    exit 2
    ;;
esac
