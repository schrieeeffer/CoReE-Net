#!/usr/bin/env python3
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from bio_fusion_eval import build_args, extract_scores, load_features, load_model
from utils_sample import set_seed


def positives(scores, threshold):
    if scores.ndim == 2 and scores.shape[1] > 2:
        return scores[:, 1:] > threshold
    if scores.ndim == 2:
        return scores[:, 1:2] > threshold
    return scores.reshape(-1, 1) > threshold


def gold_positives(golds):
    if golds.ndim == 2 and golds.shape[1] > 2:
        return golds[:, 1:] == 1
    if golds.ndim == 2:
        return golds[:, 1:2] == 1
    return golds.reshape(-1, 1) == 1


def summarize(a_scores, b_scores, golds, threshold, lambda_a):
    gold = gold_positives(golds)
    a_pred = positives(a_scores, threshold)
    b_pred = positives(b_scores, threshold)
    f_pred = positives(lambda_a * a_scores + (1.0 - lambda_a) * b_scores, threshold)

    a_correct = a_pred & gold
    b_correct = b_pred & gold
    f_correct = f_pred & gold
    both_correct = a_correct & b_correct
    a_only = a_correct & ~b_correct
    b_only = b_correct & ~a_correct
    union = a_correct | b_correct
    pred_jaccard_den = np.logical_or(a_pred, b_pred).sum()
    correct_jaccard_den = union.sum()

    return {
        "gold_positive_labels": int(gold.sum()),
        "a_predicted_positive_labels": int(a_pred.sum()),
        "b_predicted_positive_labels": int(b_pred.sum()),
        "fusion_predicted_positive_labels": int(f_pred.sum()),
        "a_correct_labels": int(a_correct.sum()),
        "b_correct_labels": int(b_correct.sum()),
        "a_and_b_both_correct": int(both_correct.sum()),
        "a_only_correct": int(a_only.sum()),
        "b_only_correct": int(b_only.sum()),
        "a_or_b_correct": int(union.sum()),
        "fusion_correct_labels": int(f_correct.sum()),
        "fusion_correct_not_in_a_or_b": int((f_correct & ~union).sum()),
        "correct_jaccard": float(both_correct.sum() / (correct_jaccard_den + 1e-12)),
        "prediction_jaccard": float(np.logical_and(a_pred, b_pred).sum() / (pred_jaccard_den + 1e-12)),
        "threshold": float(threshold),
        "lambda_a": float(lambda_a),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["dwie", "hacred"], required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--checkpoint_a", required=True)
    parser.add_argument("--checkpoint_b", required=True)
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--lambda_a", type=float, default=0.5)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    base_args = build_args(args.dataset, "a", args.data_dir, args.model_name_or_path, args.batch_size)
    set_seed(base_args)
    model_a, tokenizer = load_model(base_args, args.checkpoint_a)
    features = load_features(args.dataset, args.data_dir, tokenizer, args.split)
    a_scores, golds = extract_scores(base_args, model_a, features)

    args_b = build_args(args.dataset, "b", args.data_dir, args.model_name_or_path, args.batch_size)
    model_b, _ = load_model(args_b, args.checkpoint_b)
    b_scores, golds_b = extract_scores(args_b, model_b, features)
    if not np.array_equal(golds, golds_b):
        raise RuntimeError("Gold arrays are not aligned between A and B.")

    result = {
        "dataset": args.dataset,
        "split": args.split,
        "overlap": summarize(a_scores, b_scores, golds, args.threshold, args.lambda_a),
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
