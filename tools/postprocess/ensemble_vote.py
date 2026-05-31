import argparse
import json
import os
import sys
from collections import Counter

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModel, AutoTokenizer


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from evaluation import to_official
from model_balanceloss import DocREModel
from prepro import ReadDataset
from utils_sample import collate_fn, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate multiple DocRE checkpoints with threshold voting.")
    parser.add_argument("--data_dir", default="./dataset/Re-DocRED", type=str)
    parser.add_argument("--dev_file", default="dev.json", type=str)
    parser.add_argument("--dataset", default="docred", type=str)
    parser.add_argument("--transformer_type", default="bert", type=str)
    parser.add_argument("--model_name_or_path", default="./bert-base-cased/AI-ModelScope/bert-base-cased", type=str)
    parser.add_argument("--ckpts", nargs="+", required=True, help="Checkpoint paths to ensemble.")
    parser.add_argument("--test_batch_size", default=8, type=int)
    parser.add_argument("--max_seq_length", default=1024, type=int)
    parser.add_argument("--num_class", default=97, type=int)
    parser.add_argument("--num_labels", default=4, type=int)
    parser.add_argument("--min_votes", default=2, type=int)
    parser.add_argument(
        "--mode",
        default="threshold",
        choices=["threshold", "anchor_union_threshold", "union"],
        type=str,
    )
    parser.add_argument("--seed", default=66, type=int)
    parser.add_argument("--unet_in_dim", default=256, type=int)
    parser.add_argument("--unet_out_dim", default=256, type=int)
    parser.add_argument("--down_dim", default=256, type=int)
    parser.add_argument("--channel_type", default="context-based", type=str)
    parser.add_argument("--max_height", default=42, type=int)
    parser.add_argument("--pos_loss_weight", default=1.0, type=float)
    parser.add_argument("--negative_alpha", default=8.0, type=float)
    parser.add_argument("--positive_alpha", default=1, type=int)
    parser.add_argument("--use_relation_gate", action="store_true")
    parser.add_argument("--relation_gate_hidden", default=256, type=int)
    parser.add_argument("--relation_gate_dropout", default=0.1, type=float)
    parser.add_argument("--use_relation_bias", action="store_true")
    parser.add_argument("--use_pair_interaction", action="store_true")
    parser.add_argument("--pair_interaction_hidden", default=512, type=int)
    parser.add_argument("--pair_interaction_heads", default=4, type=int)
    parser.add_argument("--pair_interaction_dropout", default=0.1, type=float)
    parser.add_argument("--use_dual_classifier", action="store_true")
    parser.add_argument("--dual_classifier_hidden", default=256, type=int)
    parser.add_argument("--dual_classifier_dropout", default=0.1, type=float)
    parser.add_argument("--use_attnres_bert", action="store_true")
    parser.add_argument("--attnres_last_k", default=4, type=int)
    parser.add_argument("--attnres_use_fallback_gate", action="store_true")
    parser.add_argument("--attnres_fallback_init", default=0.7, type=float)
    return parser.parse_args()


def gen_train_facts_safe(data_file_name, truth_dir):
    if not os.path.exists(data_file_name):
        return set()

    fact_file_name = data_file_name[data_file_name.find("train_") :]
    fact_file_name = os.path.join(truth_dir, fact_file_name.replace(".json", ".fact"))

    if os.path.exists(fact_file_name):
        triples = json.load(open(fact_file_name))
        return {tuple(x) for x in triples}

    fact_in_train = set()
    ori_data = json.load(open(data_file_name))
    for data in ori_data:
        vertex_set = data["vertexSet"]
        for label in data.get("labels", []):
            rel = label["r"]
            for n1 in vertex_set[label["h"]]:
                for n2 in vertex_set[label["t"]]:
                    fact_in_train.add((n1["name"], n2["name"], rel))

    json.dump(list(fact_in_train), open(fact_file_name, "w"))
    return fact_in_train


def official_evaluate_safe(predictions, path):
    truth_dir = os.path.join(path, "ref")
    os.makedirs(truth_dir, exist_ok=True)

    fact_in_train_annotated = gen_train_facts_safe(os.path.join(path, "train_annotated.json"), truth_dir)
    fact_in_train_distant = gen_train_facts_safe(os.path.join(path, "train_distant.json"), truth_dir)
    truth = json.load(open(os.path.join(path, "dev.json")))

    std = {}
    title_to_vertex_set = {}
    for item in truth:
        title = item["title"]
        title_to_vertex_set[title] = item["vertexSet"]
        for label in item.get("labels", []):
            std[(title, label["r"], label["h"], label["t"])] = set(label["evidence"])

    if not predictions:
        return 0.0, 0.0, 0.0

    predictions = sorted(predictions, key=lambda x: (x["title"], x["h_idx"], x["t_idx"], x["r"]))
    dedup = [predictions[0]]
    for item in predictions[1:]:
        prev = dedup[-1]
        if (item["title"], item["h_idx"], item["t_idx"], item["r"]) != (
            prev["title"],
            prev["h_idx"],
            prev["t_idx"],
            prev["r"],
        ):
            dedup.append(item)

    correct_re = 0
    correct_in_train_annotated = 0
    correct_in_train_distant = 0
    for item in dedup:
        title = item["title"]
        h_idx = item["h_idx"]
        t_idx = item["t_idx"]
        rel = item["r"]
        if (title, rel, h_idx, t_idx) not in std:
            continue
        correct_re += 1
        vertex_set = title_to_vertex_set.get(title, [])
        in_train_annotated = False
        in_train_distant = False
        if title in title_to_vertex_set:
            for n1 in vertex_set[h_idx]:
                for n2 in vertex_set[t_idx]:
                    if (n1["name"], n2["name"], rel) in fact_in_train_annotated:
                        in_train_annotated = True
                    if (n1["name"], n2["name"], rel) in fact_in_train_distant:
                        in_train_distant = True
        if in_train_annotated:
            correct_in_train_annotated += 1
        if in_train_distant:
            correct_in_train_distant += 1

    total_relations = len(std)
    precision = correct_re / len(dedup) if dedup else 0.0
    recall = correct_re / total_relations if total_relations else 0.0
    f1 = 0.0 if precision + recall == 0 else 2.0 * precision * recall / (precision + recall)

    precision_ign = (correct_re - correct_in_train_annotated) / (len(dedup) - correct_in_train_annotated + 1e-5)
    f1_ign = 0.0 if precision_ign + recall == 0 else 2.0 * precision_ign * recall / (precision_ign + recall)
    _ = correct_in_train_distant, f1_ign
    return f1, precision, recall


def build_runtime(args):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.device = device
    args.n_gpu = torch.cuda.device_count()
    set_seed(args)

    config = AutoConfig.from_pretrained(args.model_name_or_path, num_labels=args.num_class)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    config.cls_token_id = tokenizer.cls_token_id
    config.sep_token_id = tokenizer.sep_token_id
    config.transformer_type = args.transformer_type

    dataset = ReadDataset(args.dataset, tokenizer, args.max_seq_length)
    dev_path = os.path.join(args.data_dir, args.dev_file)
    dev_features = dataset.read(dev_path)
    return config, tokenizer, dev_features


def load_model(args, config, ckpt_path):
    base_model = AutoModel.from_pretrained(
        args.model_name_or_path,
        from_tf=bool(".ckpt" in args.model_name_or_path),
        config=config,
    )
    model = DocREModel(config, args, base_model, num_labels=args.num_labels)
    model.to(args.device)
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(checkpoint["checkpoint"])
    model.eval()
    return model


def predict_official(args, model, features):
    dataloader = DataLoader(features, batch_size=args.test_batch_size, shuffle=False, collate_fn=collate_fn, drop_last=False)
    preds = []
    for step, batch in enumerate(dataloader):
        inputs = {
            "input_ids": batch[0].to(args.device),
            "attention_mask": batch[1].to(args.device),
            "entity_pos": batch[3],
            "hts": batch[4],
        }
        with torch.no_grad():
            pred = model(**inputs).cpu().numpy().astype(np.int8)
        preds.append(pred)
    preds = np.concatenate(preds, axis=0).astype(np.int8)
    return to_official(preds, features)


def to_key(item):
    return (item["title"], item["h_idx"], item["t_idx"], item["r"])


def from_key(key):
    title, h_idx, t_idx, rel = key
    return {"title": title, "h_idx": h_idx, "t_idx": t_idx, "r": rel}


def vote_predictions(prediction_lists, min_votes, mode):
    counter = Counter()
    keyed_predictions = []
    for predictions in prediction_lists:
        keyed = {to_key(item) for item in predictions}
        keyed_predictions.append(keyed)
        counter.update(keyed)

    if mode == "union":
        selected = set(counter.keys())
    elif mode == "anchor_union_threshold":
        anchor = keyed_predictions[0] if keyed_predictions else set()
        selected = {key for key, count in counter.items() if count >= min_votes}
        selected |= anchor
    else:
        selected = {key for key, count in counter.items() if count >= min_votes}

    return [from_key(key) for key in sorted(selected)]


def main():
    args = parse_args()
    config, _, dev_features = build_runtime(args)

    per_model_predictions = []
    for index, ckpt in enumerate(args.ckpts, start=1):
        print(f"Loading {ckpt}...")
        model = load_model(args, config, ckpt)
        predictions = predict_official(args, model, dev_features)
        per_model_predictions.append(predictions)
        f1, precision, recall = official_evaluate_safe(predictions, args.data_dir)
        print(f"Model {index} predictions: {len(predictions)}")
        print(f"Model {index} Result: F1={f1 * 100:.2f}% | P={precision * 100:.2f}% | R={recall * 100:.2f}%")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(
        f"Applying voting mechanism (min {args.min_votes} votes out of {len(args.ckpts)}, mode={args.mode})..."
    )
    ensemble_predictions = vote_predictions(per_model_predictions, args.min_votes, args.mode)
    print(f"Ensemble Predictions: {len(ensemble_predictions)}")
    print("Evaluating Ensemble Result...")
    f1, precision, recall = official_evaluate_safe(ensemble_predictions, args.data_dir)
    print("==============================")
    print("Voting Ensemble Result:")
    print(f"F1: {f1 * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall: {recall * 100:.2f}%")
    print("==============================")


if __name__ == "__main__":
    main()
