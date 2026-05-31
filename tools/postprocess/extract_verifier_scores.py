import argparse
import json
import os
import sys

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer


CURRENT_DIR = os.path.abspath(os.path.dirname(__file__))
ROOT_DIR = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from combine_results import run_inference
from verifier_markers import VerifierDatasetMarkers, VerifierModelMarkers, collate_fn_markers, load_features


def parse_args():
    parser = argparse.ArgumentParser(description="Extract verifier probabilities aligned with candidate order.")
    parser.add_argument("--candidates_path", required=True, type=str)
    parser.add_argument("--verifier_path", required=True, type=str)
    parser.add_argument("--output_path", required=True, type=str)
    parser.add_argument("--data_dir", default="./dataset/Re-DocRED", type=str)
    parser.add_argument("--model_name_or_path", default="./bert-base-cased/AI-ModelScope/bert-base-cased", type=str)
    parser.add_argument("--batch_size", default=128, type=int)
    parser.add_argument("--max_len", default=512, type=int)
    return parser.parse_args()


def save_scores(output_path, scores):
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(scores, f, ensure_ascii=False)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    print("Loading data...")
    feature_map = load_features(os.path.join(args.data_dir, "dev_bert_docred.pkl"))
    dataset = VerifierDatasetMarkers(args.candidates_path, feature_map, tokenizer, max_len=args.max_len)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn_markers,
        num_workers=0,
    )

    print(f"Loading verifier from {args.verifier_path}...")
    model = VerifierModelMarkers(args.model_name_or_path, tokenizer=tokenizer)
    model.load_state_dict(torch.load(args.verifier_path, map_location="cpu"))
    model.to(device)
    model.eval()

    probs, _ = run_inference(model, dataloader, device)
    print(f"Saving scores to {args.output_path}...")
    save_scores(args.output_path, probs.tolist())


if __name__ == "__main__":
    main()
