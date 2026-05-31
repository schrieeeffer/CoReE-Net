import argparse
import os
import subprocess
import sys


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    parser = argparse.ArgumentParser(description="Compatibility wrapper for 3-model union ensemble.")
    parser.add_argument("--ckpt1", required=True, type=str)
    parser.add_argument("--ckpt2", required=True, type=str)
    parser.add_argument("--ckpt3", required=True, type=str)
    parser.add_argument("--data_dir", default="./dataset/Re-DocRED", type=str)
    parser.add_argument("--dev_file", default="dev.json", type=str)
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


def main():
    args = parse_args()
    cmd = [
        sys.executable,
        os.path.join(CURRENT_DIR, "ensemble_eval.py"),
        "--ckpts",
        args.ckpt1,
        args.ckpt2,
        args.ckpt3,
        "--data_dir",
        args.data_dir,
        "--dev_file",
        args.dev_file,
        "--dataset",
        args.dataset,
        "--transformer_type",
        args.transformer_type,
        "--model_name_or_path",
        args.model_name_or_path,
        "--test_batch_size",
        str(args.test_batch_size),
        "--max_seq_length",
        str(args.max_seq_length),
        "--num_class",
        str(args.num_class),
        "--num_labels",
        str(args.num_labels),
        "--seed",
        str(args.seed),
        "--unet_in_dim",
        str(args.unet_in_dim),
        "--unet_out_dim",
        str(args.unet_out_dim),
        "--down_dim",
        str(args.down_dim),
        "--channel_type",
        args.channel_type,
        "--max_height",
        str(args.max_height),
        "--pos_loss_weight",
        str(args.pos_loss_weight),
        "--negative_alpha",
        str(args.negative_alpha),
        "--positive_alpha",
        str(args.positive_alpha),
    ]

    for flag_name in [
        "use_relation_gate",
        "use_relation_bias",
        "use_pair_interaction",
        "use_dual_classifier",
        "use_attnres_bert",
        "attnres_use_fallback_gate",
    ]:
        if getattr(args, flag_name):
            cmd.append(f"--{flag_name}")

    cmd.extend(["--relation_gate_hidden", str(args.relation_gate_hidden)])
    cmd.extend(["--relation_gate_dropout", str(args.relation_gate_dropout)])
    cmd.extend(["--pair_interaction_hidden", str(args.pair_interaction_hidden)])
    cmd.extend(["--pair_interaction_heads", str(args.pair_interaction_heads)])
    cmd.extend(["--pair_interaction_dropout", str(args.pair_interaction_dropout)])
    cmd.extend(["--dual_classifier_hidden", str(args.dual_classifier_hidden)])
    cmd.extend(["--dual_classifier_dropout", str(args.dual_classifier_dropout)])
    cmd.extend(["--attnres_last_k", str(args.attnres_last_k)])
    cmd.extend(["--attnres_fallback_init", str(args.attnres_fallback_init)])

    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
