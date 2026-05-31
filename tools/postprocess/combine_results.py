import argparse
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from verifier_markers import (
    VerifierDatasetMarkers,
    VerifierModelMarkers,
    collate_fn_markers,
    load_features,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Run verifier inference over generated DocRE candidates.")
    parser.add_argument("--candidates_path", required=True, type=str)
    parser.add_argument("--verifier_path", required=True, type=str)
    parser.add_argument("--data_dir", default="./dataset/Re-DocRED", type=str)
    parser.add_argument("--model_name_or_path", default="./bert-base-cased/AI-ModelScope/bert-base-cased", type=str)
    parser.add_argument("--batch_size", default=128, type=int)
    parser.add_argument("--max_len", default=512, type=int)
    parser.add_argument("--threshold", default=0.5, type=float)
    parser.add_argument("--output_path", default="", type=str)
    return parser.parse_args()


def resolve_output_path(args):
    if args.output_path:
        return args.output_path
    base_dir = os.path.dirname(args.candidates_path)
    base_name = os.path.splitext(os.path.basename(args.candidates_path))[0]
    return os.path.join(base_dir, f"{base_name}_verified.json")


def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    return device


def load_candidate_dataset(args, tokenizer):
    print("Loading data...")
    dev_feat_path = os.path.join(args.data_dir, "dev_bert_docred.pkl")
    feature_map = load_features(dev_feat_path)
    dataset = VerifierDatasetMarkers(args.candidates_path, feature_map, tokenizer, max_len=args.max_len)
    return dataset


def load_verifier(args, tokenizer, device):
    print(f"Loading verifier from {args.verifier_path}...")
    model = VerifierModelMarkers(args.model_name_or_path, tokenizer=tokenizer)
    state_dict = torch.load(args.verifier_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def run_inference(model, dataloader, device):
    print("Running inference...")
    probs = []
    labels = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Verifier", leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            batch_labels = batch["labels"].cpu().numpy()
            logits = model(input_ids, attention_mask)
            batch_probs = torch.sigmoid(logits).squeeze(1).cpu().numpy()
            probs.extend(batch_probs.tolist())
            labels.extend(batch_labels.tolist())
    return np.array(probs), np.array(labels)


def filter_candidates(candidates, probs, threshold):
    accepted = []
    predictions = []
    for candidate, prob in zip(candidates, probs):
        keep = float(prob) >= threshold
        predictions.append(int(keep))
        if keep:
            item = dict(candidate)
            item["verifier_prob"] = float(prob)
            accepted.append(item)
    return accepted, np.array(predictions, dtype=np.int64)


def evaluate_binary(labels, predictions):
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", zero_division=0
    )
    return precision, recall, f1


def save_results(output_path, accepted_candidates):
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(accepted_candidates, f, ensure_ascii=False, indent=2)


def main():
    args = parse_args()
    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    dataset = load_candidate_dataset(args, tokenizer)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn_markers,
        num_workers=0,
    )

    model = load_verifier(args, tokenizer, device)
    probs, labels = run_inference(model, dataloader, device)

    print("combining results...")
    candidates = json.load(open(args.candidates_path, "r", encoding="utf-8"))
    accepted_candidates, predictions = filter_candidates(candidates, probs, args.threshold)
    precision, recall, f1 = evaluate_binary(labels, predictions)

    output_path = resolve_output_path(args)
    save_results(output_path, accepted_candidates)

    print(f"Final predictions count: {len(accepted_candidates)}")
    print(f"Threshold: {args.threshold} | Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")
    print(f"Saved verified candidates to {output_path}")


if __name__ == "__main__":
    main()
