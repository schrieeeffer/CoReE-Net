#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PY="${PY:-../env/bin/python}"
MODEL="${MODEL:-./models/chinese/bert-base-chinese}"
DATA="${DATA:-./dataset/hacred}"
LOGDIR="${LOGDIR:-./logs/hacred}"
CKPTDIR="${CKPTDIR:-./checkpoint/hacred}"
mkdir -p "$LOGDIR" "$CKPTDIR"

run_branch() {
  local gpu="$1"
  local name="$2"
  shift 2
  echo "START $(date '+%F %T') $name" > "$LOGDIR/${name}.status"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u train_bio.py \
    --data_dir "$DATA" \
    --train_file train.data \
    --dev_file dev.data \
    --test_file test.data \
    --model_name_or_path "$MODEL" \
    --transformer_type bert \
    --max_seq_length 512 \
    --max_height 128 \
    --channel_type context-based \
    --train_batch_size 1 \
    --test_batch_size 1 \
    --gradient_accumulation_steps 2 \
    --num_train_epochs 16 \
    --evaluation_steps 900 \
    --seed 2027 \
    --num_class 27 \
    --num_labels 1 \
    --bert_lr 2e-5 \
    --learning_rate 3e-4 \
    --warmup_ratio 0.1 \
    --max_grad_norm 1.0 \
    --pos_loss_weight 1.0 \
    --use_attnres_bert \
    --attnres_use_fallback_gate \
    --attnres_fallback_init 0.7 \
    --save_path "$CKPTDIR/${name}.pt" \
    --log_dir "$LOGDIR/${name}.log" \
    "$@" >> "$LOGDIR/${name}.out" 2>&1
  echo "END $(date '+%F %T') $name" >> "$LOGDIR/${name}.status"
}

run_branch 0 hacred_branch_a_seed2027 \
  --use_relation_gate --use_relation_bias --use_pair_interaction &

run_branch 1 hacred_branch_b_seed2027 \
  --use_no_cnn_axial_relation --axial_relation_layers 3 \
  --axial_relation_gate_init 0.5 --axial_use_attention_residual &

wait

echo "START $(date '+%F %T') hacred fusion" > "$LOGDIR/hacred_fusion.status"
CUDA_VISIBLE_DEVICES=0 "$PY" -u scripts/bio_fusion_eval.py \
  --dataset hacred \
  --data_dir "$DATA" \
  --checkpoint_a "$CKPTDIR/hacred_branch_a_seed2027.pt" \
  --checkpoint_b "$CKPTDIR/hacred_branch_b_seed2027.pt" \
  --model_name_or_path "$MODEL" \
  --batch_size 1 \
  --output "$LOGDIR/hacred_ab_fusion_seed2027_same_threshold.json" \
  > "$LOGDIR/hacred_fusion.out" 2>&1
echo "END $(date '+%F %T') hacred fusion" >> "$LOGDIR/hacred_fusion.status"
