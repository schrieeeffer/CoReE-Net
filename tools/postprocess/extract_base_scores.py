import argparse
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModel, AutoTokenizer


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from model_balanceloss import DocREModel
from prepro import ReadDataset
from utils_sample import collate_fn, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Extract per-candidate base model scores.")
    parser.add_argument("--model_path", required=True, type=str)
    parser.add_argument("--candidates_path", required=True, type=str)
    parser.add_argument("--output_path", required=True, type=str)
    parser.add_argument("--data_dir", default="./dataset/Re-DocRED", type=str)
    parser.add_argument("--source_file", default="", type=str)
    parser.add_argument("--dataset", default="docred", type=str)
    parser.add_argument("--transformer_type", default="bert", type=str)
    parser.add_argument("--model_name_or_path", default="./bert-base-cased/AI-ModelScope/bert-base-cased", type=str)
    parser.add_argument("--test_batch_size", default=8, type=int)
    parser.add_argument("--max_seq_length", default=1024, type=int)
    parser.add_argument("--num_class", default=97, type=int)
    parser.add_argument("--num_labels", default=4, type=int)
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


def load_checkpoint_state(model_path):
    checkpoint = torch.load(model_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "checkpoint" in checkpoint:
        print("Loaded model from 'checkpoint' key.")
        return checkpoint["checkpoint"]
    if isinstance(checkpoint, dict):
        print("Loaded model from raw state_dict.")
        return checkpoint
    raise ValueError(f"Unsupported checkpoint format: {type(checkpoint)}")


def infer_source_file(args):
    if args.source_file:
        return os.path.join(args.data_dir, args.source_file) if not os.path.isabs(args.source_file) else args.source_file

    candidates_name = os.path.basename(args.candidates_path).lower()
    if "train" in candidates_name:
        for candidate_name in ["train_augmented_hn.json", "train_annotated.json"]:
            candidate_path = os.path.join(args.data_dir, candidate_name)
            if os.path.exists(candidate_path):
                return candidate_path
    if "test" in candidates_name:
        return os.path.join(args.data_dir, "test.json")
    return os.path.join(args.data_dir, "dev.json")


def maybe_infer_architecture(args, state_dict):
    args.use_relation_gate = args.use_relation_gate or any(k.startswith("relation_gate.") for k in state_dict)
    args.use_relation_bias = args.use_relation_bias or any(k.startswith("relation_bias.") for k in state_dict)
    args.use_pair_interaction = args.use_pair_interaction or any(k.startswith("pair_interaction_") for k in state_dict)
    args.use_dual_classifier = args.use_dual_classifier or any(k.startswith("direct_classifier.") for k in state_dict)
    args.use_attnres_bert = args.use_attnres_bert or ("bert_attnres_query" in state_dict)
    args.attnres_use_fallback_gate = args.attnres_use_fallback_gate or any(
        k.startswith("bert_attnres_fallback_gate.") for k in state_dict
    )

    if args.use_relation_gate and "relation_gate.0.weight" in state_dict:
        args.relation_gate_hidden = state_dict["relation_gate.0.weight"].shape[0]
    if args.use_pair_interaction and "pair_interaction_ffn.0.weight" in state_dict:
        args.pair_interaction_hidden = state_dict["pair_interaction_ffn.0.weight"].shape[0]
    if args.use_dual_classifier and "direct_classifier.0.weight" in state_dict:
        args.dual_classifier_hidden = state_dict["direct_classifier.0.weight"].shape[0]
    if args.use_attnres_bert:
        match = re.search(r"_k(\d+)", os.path.basename(args.model_path))
        if match:
            args.attnres_last_k = int(match.group(1))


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
    return config, tokenizer


def load_features(args, tokenizer, source_file):
    print("Loading Dev Data..." if source_file.endswith("dev.json") else "Loading Data...")
    dataset = ReadDataset(args.dataset, tokenizer, args.max_seq_length)
    return dataset.read(source_file)


def build_model(args, config, state_dict):
    base_model = AutoModel.from_pretrained(
        args.model_name_or_path,
        from_tf=bool(".ckpt" in args.model_name_or_path),
        config=config,
    )
    model = DocREModel(config, args, base_model, num_labels=args.num_labels)
    model.load_state_dict(state_dict)
    model.to(args.device)
    model.eval()
    return model


def build_candidate_index(candidates):
    index = defaultdict(list)
    for i, cand in enumerate(candidates):
        index[(cand["title"], cand["h_idx"], cand["t_idx"], cand["r"])].append(i)
    return index


def extract_scores(args, model, features, candidates):
    dataloader = DataLoader(features, batch_size=args.test_batch_size, shuffle=False, collate_fn=collate_fn, drop_last=False)
    rel2id = json.load(open(os.path.join(ROOT_DIR, "meta", "rel2id.json"), "r", encoding="utf-8"))
    candidate_index = build_candidate_index(candidates)
    scores = np.zeros(len(candidates), dtype=np.float32)

    print("Running inference and extracting scores...")
    offset = 0
    for batch_i, batch in enumerate(dataloader):
        if batch_i % 10 == 0:
            print(f"Processing batch {batch_i}/{len(dataloader)}")

        inputs = {
            "input_ids": batch[0].to(args.device),
            "attention_mask": batch[1].to(args.device),
            "entity_pos": batch[3],
            "hts": batch[4],
        }

        with torch.no_grad():
            logits = model(return_logits=True, **inputs)
            probs = torch.sigmoid(logits).cpu().numpy()

        batch_features = features[offset : offset + len(batch[4])]
        cursor = 0
        for feature in batch_features:
            num_pairs = len(feature["hts"])
            feature_probs = probs[cursor : cursor + num_pairs]
            cursor += num_pairs

            for pair_idx, (h_idx, t_idx) in enumerate(feature["hts"]):
                for rel_name, rel_id in rel2id.items():
                    if rel_id == 0:
                        continue
                    key = (feature["title"], h_idx, t_idx, rel_name)
                    if key not in candidate_index:
                        continue
                    for candidate_pos in candidate_index[key]:
                        scores[candidate_pos] = float(feature_probs[pair_idx, rel_id])
            offset += 1

    return scores.tolist()


def save_scores(output_path, scores):
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(scores, f, ensure_ascii=False)


def main():
    args = parse_args()
    print(f"Loading candidates from {args.candidates_path}...")
    with open(args.candidates_path, "r", encoding="utf-8") as f:
        candidates = json.load(f)

    source_file = infer_source_file(args)
    print(f"Loading model from {args.model_path}...")
    state_dict = load_checkpoint_state(args.model_path)
    maybe_infer_architecture(args, state_dict)

    config, tokenizer = build_runtime(args)
    features = load_features(args, tokenizer, source_file)
    model = build_model(args, config, state_dict)
    scores = extract_scores(args, model, features, candidates)

    print(f"Saving scores to {args.output_path}...")
    save_scores(args.output_path, scores)


if __name__ == "__main__":
    main()
