import argparse
import os
import sys


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from ensemble_vote import build_runtime, load_model, official_evaluate_safe, predict_official, to_key


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate DocRE checkpoints with union ensemble.")
    parser.add_argument("--data_dir", default="./dataset/Re-DocRED", type=str)
    parser.add_argument("--dev_file", default="dev.json", type=str)
    parser.add_argument("--dataset", default="docred", type=str)
    parser.add_argument("--transformer_type", default="bert", type=str)
    parser.add_argument("--model_name_or_path", default="./bert-base-cased/AI-ModelScope/bert-base-cased", type=str)
    parser.add_argument("--ckpt1", type=str, default="")
    parser.add_argument("--ckpt2", type=str, default="")
    parser.add_argument("--ckpts", nargs="*", default=None)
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


def resolve_ckpts(args):
    ckpts = []
    if args.ckpts:
        ckpts.extend(args.ckpts)
    if args.ckpt1:
        ckpts.append(args.ckpt1)
    if args.ckpt2:
        ckpts.append(args.ckpt2)
    seen = set()
    ordered = []
    for ckpt in ckpts:
        if ckpt and ckpt not in seen:
            seen.add(ckpt)
            ordered.append(ckpt)
    if len(ordered) < 2:
        raise ValueError("ensemble_eval.py requires at least two checkpoints.")
    return ordered


def union_predictions(prediction_lists):
    union_keys = set()
    for predictions in prediction_lists:
        union_keys.update(to_key(item) for item in predictions)
    merged = []
    for title, h_idx, t_idx, rel in sorted(union_keys):
        merged.append({"title": title, "h_idx": h_idx, "t_idx": t_idx, "r": rel})
    return merged


def main():
    args = parse_args()
    ckpts = resolve_ckpts(args)
    config, _, dev_features = build_runtime(args)

    per_model_predictions = []
    for index, ckpt in enumerate(ckpts, start=1):
        print(f"Loading Model {index} from {ckpt}...")
        model = load_model(args, config, ckpt)
        predictions = predict_official(args, model, dev_features)
        per_model_predictions.append(predictions)
        print(f"Model {index} Predictions: {len(predictions)}")
        del model

    if len(ckpts) == 3:
        print("Performing 3-Model Union Ensemble...")
    else:
        print("Performing Union Ensemble...")

    ensemble_predictions = union_predictions(per_model_predictions)
    print(f"Ensemble Predictions: {len(ensemble_predictions)}")
    print("Evaluating Ensemble Result...")

    f1, precision, recall = official_evaluate_safe(ensemble_predictions, args.data_dir)
    print("==============================")
    if len(ckpts) == 3:
        ckpt_names = " + ".join(os.path.basename(ckpt).replace("train_bert_hn_", "").replace(".pt", "") for ckpt in ckpts)
        print(f"Ensemble Result ({ckpt_names}):")
    else:
        print("Ensemble Result:")
    print(f"F1: {f1 * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall: {recall * 100:.2f}%")
    print("==============================")


if __name__ == "__main__":
    main()
