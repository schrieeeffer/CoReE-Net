import argparse
import json
import os
import sys

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from verifier_markers import VerifierDatasetMarkers, VerifierModelMarkers, collate_fn_markers, load_features
from combine_results import evaluate_binary, filter_candidates, run_inference


def parse_args():
    parser = argparse.ArgumentParser(description="Run verifier inference with a threshold sweep.")
    parser.add_argument("--candidates_path", required=True, type=str)
    parser.add_argument("--verifier_path", required=True, type=str)
    parser.add_argument("--data_dir", default="./dataset/Re-DocRED", type=str)
    parser.add_argument("--model_name_or_path", default="./bert-base-cased/AI-ModelScope/bert-base-cased", type=str)
    parser.add_argument("--batch_size", default=128, type=int)
    parser.add_argument("--max_len", default=512, type=int)
    parser.add_argument("--thresholds", nargs="*", type=float, default=[0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
    parser.add_argument("--save_best_path", default="", type=str)
    return parser.parse_args()


def resolve_output_path(args, threshold):
    if args.save_best_path:
        return args.save_best_path
    base_dir = os.path.dirname(args.candidates_path)
    base_name = os.path.splitext(os.path.basename(args.candidates_path))[0]
    threshold_tag = str(threshold).replace(".", "p")
    return os.path.join(base_dir, f"{base_name}_verified_{threshold_tag}.json")


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"CUDA device count: {torch.cuda.device_count()}")
    if torch.cuda.is_available():
        print(f"Current device: {torch.cuda.current_device()}")
        print(f"Device name: {torch.cuda.get_device_name(torch.cuda.current_device())}")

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

    probs, labels = run_inference(model, dataloader, device)
    print("combining results...")
    candidates = json.load(open(args.candidates_path, "r", encoding="utf-8"))

    best = {"threshold": None, "f1": -1.0, "precision": 0.0, "recall": 0.0, "accepted": []}
    for threshold in args.thresholds:
        print()
        print(f"Evaluating with threshold: {threshold}")
        accepted_candidates, predictions = filter_candidates(candidates, probs, threshold)
        precision, recall, f1 = evaluate_binary(labels, predictions)
        print(f"Final predictions count: {len(accepted_candidates)}")
        print(f"Threshold: {threshold} | Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")
        if f1 > best["f1"]:
            best = {
                "threshold": threshold,
                "f1": f1,
                "precision": precision,
                "recall": recall,
                "accepted": accepted_candidates,
            }

    if best["threshold"] is not None:
        output_path = resolve_output_path(args, best["threshold"])
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(best["accepted"], f, ensure_ascii=False, indent=2)

    print("==================================================")
    print(f"Best Threshold: {best['threshold']}")
    print(f"Best F1: {best['f1']:.4f}")
    print("==================================================")


if __name__ == "__main__":
    main()
