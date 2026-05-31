#!/usr/bin/env python3
import argparse
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModel, AutoTokenizer

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from model_balanceloss import DocREModel
from prepro import read_cdr, read_gda
from utils_sample import collate_fn, set_seed


def build_args(dataset, variant, data_dir, model_path, batch_size):
    rel2id_path = os.path.join(data_dir, "rel2id.json")
    num_class = 2
    if os.path.exists(rel2id_path):
        with open(rel2id_path, encoding="utf-8") as fh:
            num_class = len(json.load(fh))
    args = SimpleNamespace(
        data_dir=data_dir,
        transformer_type="bert",
        model_name_or_path=model_path,
        config_name="",
        tokenizer_name="",
        max_seq_length=1024,
        train_batch_size=batch_size,
        test_batch_size=batch_size,
        gradient_accumulation_steps=1,
        num_labels=1,
        learning_rate=4e-4,
        adam_epsilon=1e-6,
        max_grad_norm=1.0,
        warmup_ratio=0.06,
        num_train_epochs=0.0,
        evaluation_steps=-1,
        seed=2027,
        num_class=num_class,
        unet_in_dim=3,
        unet_out_dim=256,
        down_dim=256,
        channel_type="context-based",
        log_dir="",
        bert_lr=3e-5,
        max_height=128 if dataset == "hacred" else (96 if dataset == "dwie" else (80 if dataset == "biored" else 35)),
        pos_loss_weight=1.0,
        negative_alpha=8.0,
        positive_alpha=1.0,
        use_attnres_bert=True,
        attnres_last_k=4,
        attnres_use_fallback_gate=True,
        attnres_fallback_init=0.7,
        use_relation_gate=False,
        use_relation_bias=False,
        use_pair_interaction=False,
        use_pair_attnres=False,
        use_unet_scale_attnres=False,
        use_evidence_aware=False,
        use_axial_relation_transformer=False,
        use_no_cnn_axial_relation=False,
        use_no_cnn_final_pair_residual=False,
        use_relation_aware_pair_bias=False,
        relation_aware_bias_hidden=512,
        relation_aware_bias_dropout=0.1,
        relation_aware_bias_gate_init=0.2,
        axial_relation_layers=1,
        axial_relation_heads=4,
        axial_relation_hidden=512,
        axial_relation_dropout=0.1,
        axial_relation_gate_init=0.3,
        axial_use_attention_residual=False,
        use_dual_classifier=False,
    )
    if variant == "a":
        args.use_relation_gate = True
        args.use_relation_bias = True
        args.use_pair_interaction = True
    elif variant == "b":
        args.use_no_cnn_axial_relation = True
        args.axial_relation_layers = 3
        args.axial_relation_gate_init = 0.5
        args.axial_use_attention_residual = True
    else:
        raise ValueError(variant)
    args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.n_gpu = torch.cuda.device_count()
    return args


def load_features(dataset, data_dir, tokenizer, split):
    rel2id_path = os.path.join(data_dir, "rel2id.json")
    if os.path.exists(rel2id_path):
        from prepro import read_bio_rel
        with open(rel2id_path, encoding="utf-8") as fh:
            rel2id = json.load(fh)
        filenames = {"dev": "dev.data", "test": "test.data"}
        path = os.path.join(data_dir, filenames[split])
        return read_bio_rel(path, path + ".pkl", tokenizer, rel2id, max_seq_length=1024)
    read = read_cdr if dataset == "cdr" else read_gda
    filenames = {
        "cdr": {"dev": "dev_filter.data", "test": "test_filter.data"},
        "gda": {"dev": "dev.data", "test": "test.data"},
    }
    path = os.path.join(data_dir, filenames[dataset][split])
    return read(path, path + ".pkl", tokenizer, max_seq_length=1024)


def load_model(args, checkpoint):
    config = AutoConfig.from_pretrained(args.model_name_or_path, num_labels=args.num_class)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    bert = AutoModel.from_pretrained(args.model_name_or_path, config=config)
    config.cls_token_id = tokenizer.cls_token_id
    config.sep_token_id = tokenizer.sep_token_id
    config.transformer_type = args.transformer_type
    model = DocREModel(config, args, bert, num_labels=args.num_labels)
    state = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(state["checkpoint"])
    model.to(args.device)
    model.eval()
    return model, tokenizer


def extract_scores(args, model, features):
    dataloader = DataLoader(features, batch_size=args.test_batch_size, shuffle=False, collate_fn=collate_fn, drop_last=False)
    scores = []
    golds = []
    with torch.no_grad():
        for batch in dataloader:
            logits = model(
                input_ids=batch[0].to(args.device),
                attention_mask=batch[1].to(args.device),
                entity_pos=batch[3],
                hts=batch[4],
                return_logits=True,
            )
            scores.append(logits.detach().cpu().numpy())
            golds.append(np.concatenate([np.array(label, np.float32) for label in batch[2]], axis=0))
    return np.concatenate(scores).astype(np.float32), np.concatenate(golds).astype(np.float32)


def metric(scores, golds, threshold):
    if scores.ndim == 2 and scores.shape[1] > 2:
        pred = scores[:, 1:] > threshold
        gold = golds[:, 1:] == 1
    else:
        pred = scores[:, 1] > threshold if scores.ndim == 2 else scores > threshold
        gold = golds[:, 1] == 1 if golds.ndim == 2 else golds == 1
    tp = float(np.logical_and(pred, gold).sum())
    fp = float(np.logical_and(pred, ~gold).sum())
    fn = float(np.logical_and(~pred, gold).sum())
    p = tp / (tp + fp + 1e-12)
    r = tp / (tp + fn + 1e-12)
    f1 = 2 * p * r / (p + r + 1e-12)
    return {"F1": f1 * 100.0, "P": p * 100.0, "R": r * 100.0, "tp": tp, "fp": fp, "fn": fn}


def best_threshold(scores, golds):
    qs = np.linspace(0, 100, 401)
    raw_scores = scores[:, 1:].reshape(-1) if scores.ndim == 2 and scores.shape[1] > 2 else scores.reshape(-1)
    thresholds = np.unique(np.percentile(raw_scores, qs))
    thresholds = np.concatenate(([raw_scores.min() - 1e-6], thresholds, [0.0, raw_scores.max() + 1e-6]))
    best = None
    for th in thresholds:
        m = metric(scores, golds, float(th))
        if best is None or m["F1"] > best["F1"]:
            best = {**m, "threshold": float(th)}
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["cdr", "gda", "biored", "dwie", "hacred"], required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--checkpoint_a", required=True)
    parser.add_argument("--checkpoint_b", required=True)
    parser.add_argument("--model_name_or_path", default="./bert-base-cased/AI-ModelScope/bert-base-cased")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--output", required=True)
    args_in = parser.parse_args()

    os.makedirs(os.path.dirname(args_in.output), exist_ok=True)
    base_args = build_args(args_in.dataset, "a", args_in.data_dir, args_in.model_name_or_path, args_in.batch_size)
    set_seed(base_args)

    model_a, tokenizer = load_model(base_args, args_in.checkpoint_a)
    dev_features = load_features(args_in.dataset, args_in.data_dir, tokenizer, "dev")
    test_features = load_features(args_in.dataset, args_in.data_dir, tokenizer, "test")
    dev_a, dev_gold = extract_scores(base_args, model_a, dev_features)
    test_a, test_gold = extract_scores(base_args, model_a, test_features)
    del model_a
    torch.cuda.empty_cache()

    args_b = build_args(args_in.dataset, "b", args_in.data_dir, args_in.model_name_or_path, args_in.batch_size)
    model_b, _ = load_model(args_b, args_in.checkpoint_b)
    dev_b, dev_gold_b = extract_scores(args_b, model_b, dev_features)
    test_b, test_gold_b = extract_scores(args_b, model_b, test_features)
    assert np.array_equal(dev_gold, dev_gold_b)
    assert np.array_equal(test_gold, test_gold_b)

    results = {
        "dataset": args_in.dataset,
        "a_dev": best_threshold(dev_a, dev_gold),
        "b_dev": best_threshold(dev_b, dev_gold),
    }
    results["a_test"] = metric(test_a, test_gold, results["a_dev"]["threshold"])
    results["a_test"]["threshold"] = results["a_dev"]["threshold"]
    results["b_test"] = metric(test_b, test_gold, results["b_dev"]["threshold"])
    results["b_test"]["threshold"] = results["b_dev"]["threshold"]
    best = None
    for lam in np.linspace(0.0, 1.0, 21):
        dev_fused = lam * dev_a + (1.0 - lam) * dev_b
        cur = best_threshold(dev_fused, dev_gold)
        cur["lambda_a"] = float(lam)
        if best is None or cur["F1"] > best["F1"]:
            best = cur
    test_fused = best["lambda_a"] * test_a + (1.0 - best["lambda_a"]) * test_b
    results["fusion_dev"] = best
    results["fusion_test"] = metric(test_fused, test_gold, best["threshold"])
    results["fusion_test"]["threshold"] = best["threshold"]
    results["fusion_test"]["lambda_a"] = best["lambda_a"]

    with open(args_in.output, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
