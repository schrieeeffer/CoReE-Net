import argparse
import os
import subprocess
import time
from datetime import datetime
import sys
import numpy as np
import torch

import ujson as json
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModel, AutoTokenizer
from transformers.optimization import AdamW, get_linear_schedule_with_warmup
from model_balanceloss import DocREModel
import utils_sample
from utils_sample import set_seed, collate_fn_sample, collate_fn
from evaluation import to_official, official_evaluate
from prepro import ReadDataset


def flatten_labels(labels, device):
    labels = [torch.tensor(label) for label in labels]
    labels = torch.cat(labels, dim=0).to(device)
    return labels


def build_intervened_attention_mask(attention_mask, entity_pos, args, mode):
    mask = attention_mask.clone().bool()
    bs, seq_len = mask.size()
    entity_mask = torch.zeros_like(mask)
    offset = 1 if args.transformer_type in ["bert", "roberta"] else 0
    for i in range(bs):
        if i >= len(entity_pos):
            continue
        for mentions in entity_pos[i]:
            for start, end in mentions:
                s = max(0, min(seq_len, start + offset))
                e = max(s, min(seq_len, end + offset))
                if s < seq_len:
                    entity_mask[i, s:e] = True
    if mode == "noncausal":
        drop_prob = args.cei_noncausal_drop
        protected = entity_mask
    else:
        drop_prob = args.cei_causal_drop
        protected = torch.zeros_like(entity_mask)
    candidate = mask & (~protected)
    drop = candidate & (torch.rand(mask.shape, device=mask.device) < drop_prob)
    mask[drop] = False
    if mode == "causal_removed" and args.cei_entity_drop > 0:
        drop_ent = entity_mask & (torch.rand(mask.shape, device=mask.device) < args.cei_entity_drop)
        mask[drop_ent] = False
    if seq_len > 0:
        mask[:, 0] = attention_mask[:, 0] > 0
    for i in range(bs):
        if mask[i].sum() == 0:
            if seq_len > 0:
                mask[i, 0] = True
    return mask.long()


def compute_cei_loss(args, model, inputs):
    logits_ref = model(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        entity_pos=inputs["entity_pos"],
        hts=inputs["hts"],
        return_logits=True,
        batch_indices=inputs["batch_indices"],
    )
    attention_non = build_intervened_attention_mask(inputs["attention_mask"], inputs["entity_pos"], args, "noncausal")
    attention_int = build_intervened_attention_mask(inputs["attention_mask"], inputs["entity_pos"], args, "causal_removed")
    logits_non = model(
        input_ids=inputs["input_ids"],
        attention_mask=attention_non,
        entity_pos=inputs["entity_pos"],
        hts=inputs["hts"],
        return_logits=True,
        batch_indices=inputs["batch_indices"],
    )
    logits_int = model(
        input_ids=inputs["input_ids"],
        attention_mask=attention_int,
        entity_pos=inputs["entity_pos"],
        hts=inputs["hts"],
        return_logits=True,
        batch_indices=inputs["batch_indices"],
    )
    inv_loss = torch.mean((torch.sigmoid(logits_ref) - torch.sigmoid(logits_non)) ** 2)
    labels_tensor = flatten_labels(inputs["labels"], logits_ref.device)
    pos_weight = labels_tensor[:, 1:]
    pos_mask = pos_weight.sum(dim=1) > 0
    if pos_mask.any():
        ref_score = (logits_ref[:, 1:] * pos_weight).sum(dim=1) / (pos_weight.sum(dim=1) + 1e-8)
        int_score = (logits_int[:, 1:] * pos_weight).sum(dim=1) / (pos_weight.sum(dim=1) + 1e-8)
        int_loss = torch.relu(args.cei_margin - (ref_score - int_score))[pos_mask].mean()
    else:
        int_loss = torch.tensor(0.0, device=logits_ref.device)
    return args.cei_lambda_inv * inv_loss + args.cei_lambda_int * int_loss



def train(args, model, train_features, dev_features, test_features):
    saved_state = None
    if args.train_from_saved_model != '':
        saved_state = torch.load(args.train_from_saved_model, map_location="cpu")

    def logging(s, print_=True, log_=True):
        if print_:
            print(s)
        if log_:
            os.makedirs(os.path.dirname(args.log_dir), exist_ok=True)
            with open(args.log_dir, 'a+') as f_log:
                f_log.write(s + '\n')
    def finetune(features, optimizer, num_epoch, num_steps, model):
        cur_model = model.module if hasattr(model, 'module') else model
        if saved_state is not None:
            best_score = saved_state["best_f1"]
            epoch_delta = saved_state["epoch"] + 1
        else:
            epoch_delta = 0
            best_score = -1
        train_dataloader = DataLoader(features, batch_size=args.train_batch_size, shuffle=True, collate_fn=collate_fn_sample, drop_last=True)
        train_iterator = [epoch + epoch_delta for epoch in range(num_epoch)]
        total_steps = int(len(train_dataloader) * num_epoch // args.gradient_accumulation_steps)
        warmup_steps = int(total_steps * args.warmup_ratio)
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
        print("Total steps: {}".format(total_steps))
        print("Warmup steps: {}".format(warmup_steps))
        global_step = 0
        log_step = 100
        total_loss = 0
        
        last_epoch = epoch_delta
        for epoch in train_iterator:
            last_epoch = epoch
            start_time = time.time()
            optimizer.zero_grad()

            for step, batch in enumerate(train_dataloader):
                model.train()
                batch_size = batch[0].size(0)
                batch_indices = torch.arange(batch_size).to(args.device)

                inputs = {'input_ids': batch[0].to(args.device),
                          'attention_mask': batch[1].to(args.device),
                          'labels': batch[2],
                          'entity_pos': batch[3],
                          'hts': batch[4],
                          'sent_pos': batch[5] if len(batch) > 5 else None,
                          'evidence': batch[6] if len(batch) > 6 else None,
                          'batch_indices': batch_indices,
                          }
                outputs = model(**inputs)
                loss = outputs[0]
                if loss.dim() > 0:
                    loss = loss.mean()
                if args.cei_enable:
                    cei_loss = compute_cei_loss(args, model, inputs)
                    loss = loss + cei_loss
                loss = loss / args.gradient_accumulation_steps
                total_loss += loss.item()
               

                loss.backward()

                if step % args.gradient_accumulation_steps == 0:
                    if args.max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(cur_model.parameters(), args.max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1
                    num_steps += 1
                    if global_step % log_step == 0:
                        cur_loss = total_loss / log_step
                        elapsed = time.time() - start_time
                        logging(
                            '| epoch {:2d} | step {:4d} | min/b {:5.2f} | lr {} | train loss {:5.3f}'.format(
                                epoch, global_step, elapsed / 60, scheduler.get_last_lr(), cur_loss))
                        total_loss = 0
                        start_time = time.time()

                if (step + 1) == len(train_dataloader) - 1 or (args.evaluation_steps > 0 and num_steps % args.evaluation_steps == 0 and step % args.gradient_accumulation_steps == 0):
                    logging('-' * 89)
                    eval_start_time = time.time()
                    print("Evaluating on Dev set...")
                    dev_score, dev_output = evaluate(args, model, dev_features, tag="dev")

                    logging(
                        '| epoch {:3d} | time: {:5.2f}s | dev_result:{}'.format(epoch, time.time() - eval_start_time,
                                                                                dev_output))
                    logging('-' * 89)
                    if dev_score > best_score:
                        best_score = dev_score
                        logging(
                            '| epoch {:3d} | best_f1:{}'.format(epoch, best_score))
                        print("Found new best model. Generating submission on Test set...")
                        pred = report(args, model, test_features)
                        print("Submission generated.")
                        with open("./submit_result/best_result.json", "w") as fh:
                            json.dump(pred, fh)
                        if args.save_path != "":
                            torch.save({
                                'epoch': epoch,
                                'checkpoint': cur_model.state_dict(),
                                'best_f1': best_score,
                                'optimizer': optimizer.state_dict()
                            }, args.save_path
                            , _use_new_zipfile_serialization=False)
        if args.save_path != "" and (not os.path.exists(args.save_path)):
            torch.save({
                'epoch': last_epoch,
                'checkpoint': cur_model.state_dict(),
                'best_f1': best_score,
                'optimizer': optimizer.state_dict()
            }, args.save_path
            , _use_new_zipfile_serialization=False)
        return num_steps

    cur_model = model.module if hasattr(model, 'module') else model
    extract_layer = ["extractor", "bilinear", "relation_gate", "relation_bias", "relation_aware_pair_bias", "pair_interaction", "pair_attnres", "evidence", "axial_relation", "no_cnn_pair", "no_cnn_final_pair", "scale_", "direct_classifier", "classifier_fusion_gate", "bert_attnres"]
    bert_layer = ['bert_model']
    optimizer_grouped_parameters = [
        {"params": [p for n, p in cur_model.named_parameters() if any(nd in n for nd in bert_layer)], "lr": args.bert_lr},
        {"params": [p for n, p in cur_model.named_parameters() if any(nd in n for nd in extract_layer)], "lr": 1e-4},
        {"params": [p for n, p in cur_model.named_parameters() if not any(nd in n for nd in extract_layer + bert_layer)]},
    ]

    optimizer = AdamW(optimizer_grouped_parameters, lr=args.learning_rate, eps=args.adam_epsilon)
    if saved_state is not None:
        optimizer.load_state_dict(saved_state["optimizer"])
        print("load saved optimizer from {}.".format(args.train_from_saved_model))
    

    num_steps = 0
    set_seed(args)
    model.zero_grad()
    finetune(train_features, optimizer, args.num_train_epochs, num_steps, model)


def evaluate(args, model, features, tag="dev"):

    dataloader = DataLoader(features, batch_size=args.test_batch_size, shuffle=False, collate_fn=collate_fn, drop_last=False)
    preds = []
    total_loss = 0
    for i, batch in enumerate(dataloader):
        if i % 10 == 0:
            print(f"Evaluating step {i}/{len(dataloader)}")
            sys.stdout.flush()
        
        try:
            model.eval()
            batch_size = batch[0].size(0)
            batch_indices = torch.arange(batch_size).to(args.device)
            
            inputs = {'input_ids': batch[0].to(args.device),
                      'attention_mask': batch[1].to(args.device),
                      'labels': batch[2],
                      'entity_pos': batch[3],
                      'hts': batch[4],
                      'sent_pos': batch[5] if len(batch) > 5 else None,
                      'evidence': batch[6] if len(batch) > 6 else None,
                      'batch_indices': batch_indices,
                      }

            with torch.no_grad():
                output = model(**inputs)
                loss = output[0]
                if loss.dim() > 0:
                    loss = loss.mean()
                pred = output[1].cpu().numpy()
                pred_label = pred.astype(np.int8)
                preds.append(pred_label)
                total_loss += loss.item()
            del inputs, output, loss
            
        except RuntimeError as e:
            if "out of memory" in str(e):
                print(f"WARNING: OOM at step {i}. Skipping batch.")
                sys.stdout.flush()
                torch.cuda.empty_cache()
                num_pairs = len(batch[4][0])
                pred = np.zeros((num_pairs, args.num_class), dtype=np.int8)
                pred[:, 0] = 1
                preds.append(pred)
            else:
                print(f"Error at step {i}: {e}")
                raise e

        if i % 50 == 0:
             torch.cuda.empty_cache()

    average_loss = total_loss / (i + 1)
    preds = np.concatenate(preds, axis=0).astype(np.int8)
    ans = to_official(preds, features)
    best_f1, best_f1_ign, re_p, re_r = 0.0, 0.0, 0.0, 0.0
    if len(ans) > 0:
        best_f1, _, best_f1_ign, _, re_p, re_r = official_evaluate(ans, args.data_dir)
    output = {
        tag + "_F1": best_f1 * 100,
        tag + "_F1_ign": best_f1_ign * 100,
        tag + "_re_p": re_p * 100,
        tag + "_re_r": re_r * 100,
        tag + "_average_loss": average_loss
    }
    return best_f1, output


def report(args, model, features):

    dataloader = DataLoader(features, batch_size=args.test_batch_size, shuffle=False, collate_fn=collate_fn, drop_last=False)
    preds = []
    for i, batch in enumerate(dataloader):
        if i % 10 == 0:
            print(f"Evaluating step {i}/{len(dataloader)}")
            sys.stdout.flush()
        
        try:
            model.eval()
            inputs = {'input_ids': batch[0].to(args.device),
                      'attention_mask': batch[1].to(args.device),
                      'entity_pos': batch[3],
                      'hts': batch[4],
                      'sent_pos': batch[5] if len(batch) > 5 else None,
                      }

            with torch.no_grad():
                pred = model(**inputs)
                pred = pred.cpu().numpy()
                pred_label = pred.astype(np.int8)
                preds.append(pred_label)
            
            del inputs, pred

        except RuntimeError as e:
            if "out of memory" in str(e):
                print(f"WARNING: OOM at step {i}. Skipping batch.")
                sys.stdout.flush()
                torch.cuda.empty_cache()
                num_pairs = len(batch[4][0])
                pred = np.zeros((num_pairs, args.num_class), dtype=np.int8)
                pred[:, 0] = 1
                preds.append(pred)
            else:
                print(f"Error at step {i}: {e}")
                raise e

        if i % 50 == 0:
             torch.cuda.empty_cache()

    preds = np.concatenate(preds, axis=0).astype(np.int8)
    preds = to_official(preds, features)
    return preds


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_dir", default="./dataset/Re-DocRED", type=str)
    parser.add_argument("--transformer_type", default="bert", type=str)
    parser.add_argument("--model_name_or_path", default="bert-base-cased", type=str)

    parser.add_argument("--train_file", default="train_annotated.json", type=str)
    parser.add_argument("--dev_file", default="dev.json", type=str)
    parser.add_argument("--test_file", default="test.json", type=str)
    parser.add_argument("--save_path", default="", type=str)
    parser.add_argument("--load_path", default="", type=str)

    parser.add_argument("--config_name", default="", type=str,
                        help="Pretrained config name or path if not the same as model_name")
    parser.add_argument("--tokenizer_name", default="", type=str,
                        help="Pretrained tokenizer name or path if not the same as model_name")
    parser.add_argument("--max_seq_length", default=1024, type=int,
                        help="The maximum total input sequence length after tokenization. Sequences longer "
                             "than this will be truncated, sequences shorter will be padded.")

    parser.add_argument("--train_batch_size", default=4, type=int,
                        help="Batch size for training.")
    parser.add_argument("--test_batch_size", default=8, type=int,
                        help="Batch size for testing.")
    parser.add_argument("--gradient_accumulation_steps", default=1, type=int,
                        help="Number of updates steps to accumulate before performing a backward/update pass.")
    parser.add_argument("--num_labels", default=4, type=int,
                        help="Max number of labels in prediction.")
    parser.add_argument("--learning_rate", default=5e-5, type=float,
                        help="The initial learning rate for Adam.")
    parser.add_argument("--bert_lr", default=5e-5, type=float,
                        help="The initial learning rate for Adam.")
    parser.add_argument("--adam_epsilon", default=1e-6, type=float,
                        help="Epsilon for Adam optimizer.")
    parser.add_argument("--max_grad_norm", default=1.0, type=float,
                        help="Max gradient norm.")
    parser.add_argument("--warmup_ratio", default=0.06, type=float,
                         help="Warm up ratio for Adam.")
    parser.add_argument("--num_train_epochs", default=30, type=int,
                        help="Total number of training epochs to perform.")
    parser.add_argument("--evaluation_steps", default=-1, type=int,
                        help="Number of training steps between evaluations.")
    parser.add_argument("--seed", type=int, default=66,
                        help="random seed for initialization")
    parser.add_argument("--num_class", type=int, default=97,
                        help="Number of relation types in dataset.")

    parser.add_argument("--unet_in_dim", type=int, default=256,
                        help="unet_in_dim.")
    parser.add_argument("--unet_out_dim", type=int, default=256,
                        help="unet_out_dim.")
    parser.add_argument("--down_dim", type=int, default=256,
                        help="down_dim.")
    parser.add_argument("--channel_type", type=str, default='',
                        help="unet_out_dim.")
    parser.add_argument("--log_dir", type=str, default='',
                        help="log.")
    parser.add_argument("--max_height", type=int, default=42,
                        help="log.")
    parser.add_argument("--train_from_saved_model", type=str, default='',
                        help="train from a saved model.")
    parser.add_argument("--dataset", type=str, default='docred',
                        help="dataset type")
    parser.add_argument("--pos_loss_weight", type=float, default=1.0,
                        help="Positive loss weight.")
    parser.add_argument("--negative_alpha", type=float, default=8.0,
                        help="Negative sampling ratio for each positive pair.")
    parser.add_argument("--positive_alpha", type=int, default=1,
                        help="Positive sampling multiplier.")
    parser.add_argument("--cei_enable", action="store_true")
    parser.add_argument("--cei_lambda_inv", type=float, default=0.0)
    parser.add_argument("--cei_lambda_int", type=float, default=0.0)
    parser.add_argument("--cei_noncausal_drop", type=float, default=0.1)
    parser.add_argument("--cei_causal_drop", type=float, default=0.3)
    parser.add_argument("--cei_entity_drop", type=float, default=0.5)
    parser.add_argument("--cei_margin", type=float, default=0.2)
    parser.add_argument("--use_relation_gate", action="store_true")
    parser.add_argument("--relation_gate_hidden", type=int, default=256)
    parser.add_argument("--relation_gate_dropout", type=float, default=0.1)
    parser.add_argument("--use_relation_bias", action="store_true")
    parser.add_argument("--use_pair_interaction", action="store_true")
    parser.add_argument("--pair_interaction_hidden", type=int, default=512)
    parser.add_argument("--pair_interaction_heads", type=int, default=4)
    parser.add_argument("--pair_interaction_dropout", type=float, default=0.1)
    parser.add_argument("--use_pair_attnres", action="store_true")
    parser.add_argument("--use_unet_scale_attnres", action="store_true")
    parser.add_argument("--use_evidence_aware", action="store_true")
    parser.add_argument("--evidence_loss_weight", type=float, default=0.1)
    parser.add_argument("--evidence_pos_weight", type=float, default=6.0)
    parser.add_argument("--use_axial_relation_transformer", action="store_true")
    parser.add_argument("--use_no_cnn_axial_relation", action="store_true")
    parser.add_argument("--use_no_cnn_final_pair_residual", action="store_true")
    parser.add_argument("--use_relation_aware_pair_bias", action="store_true")
    parser.add_argument("--relation_aware_bias_hidden", type=int, default=512)
    parser.add_argument("--relation_aware_bias_dropout", type=float, default=0.1)
    parser.add_argument("--relation_aware_bias_gate_init", type=float, default=0.2)
    parser.add_argument("--axial_relation_layers", type=int, default=1)
    parser.add_argument("--axial_relation_heads", type=int, default=4)
    parser.add_argument("--axial_relation_hidden", type=int, default=512)
    parser.add_argument("--axial_relation_dropout", type=float, default=0.1)
    parser.add_argument("--axial_relation_gate_init", type=float, default=0.3)
    parser.add_argument("--axial_use_attention_residual", action="store_true")
    parser.add_argument("--use_dual_classifier", action="store_true")
    parser.add_argument("--dual_classifier_hidden", type=int, default=256)
    parser.add_argument("--dual_classifier_dropout", type=float, default=0.1)
    parser.add_argument("--use_attnres_bert", action="store_true")
    parser.add_argument("--attnres_last_k", type=int, default=4)
    parser.add_argument("--attnres_use_fallback_gate", action="store_true")
    parser.add_argument("--attnres_fallback_init", type=float, default=0.7)

    args = parser.parse_args()
    print('args:',args)
    utils_sample.configure_sampling(args.negative_alpha, args.positive_alpha)
    
    print("CUDA_VISIBLE_DEVICES:", os.environ.get('CUDA_VISIBLE_DEVICES'))
    cuda_ready = False
    for attempt in range(12):
        device_count = torch.cuda.device_count()
        is_available = torch.cuda.is_available()
        print("torch.cuda.device_count():", device_count)
        print("torch.cuda.is_available():", is_available)
        if is_available and device_count > 0:
            print("Current device:", torch.cuda.current_device())
            print("Device name:", torch.cuda.get_device_name(0))
            cuda_ready = True
            break
        if attempt == 0:
            try:
                subprocess.run(["nvidia-smi"], check=False)
            except Exception:
                pass
        print(f"WARNING: CUDA not available (attempt {attempt + 1}/12). Retrying...")
        time.sleep(5)
    if not cuda_ready:
        raise RuntimeError("CUDA not available!")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.n_gpu = torch.cuda.device_count()
    args.device = device

    config = AutoConfig.from_pretrained(
        args.config_name if args.config_name else args.model_name_or_path,
        num_labels=args.num_class,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_name if args.tokenizer_name else args.model_name_or_path,
    )

    Dataset = ReadDataset(args.dataset, tokenizer, args.max_seq_length)

    train_file = os.path.join(args.data_dir, args.train_file)
    dev_file = os.path.join(args.data_dir, args.dev_file)
    test_file = os.path.join(args.data_dir, args.test_file)
    train_features = Dataset.read(train_file)
    dev_features = Dataset.read(dev_file)
    test_features = Dataset.read(test_file)

    model = AutoModel.from_pretrained(
        args.model_name_or_path,
        from_tf=bool(".ckpt" in args.model_name_or_path),
        config=config,
    )

    config.cls_token_id = tokenizer.cls_token_id
    config.sep_token_id = tokenizer.sep_token_id
    config.transformer_type = args.transformer_type

    set_seed(args)
    model = DocREModel(config, args,  model, num_labels=args.num_class)
    if args.train_from_saved_model != '':
        model.load_state_dict(torch.load(args.train_from_saved_model, map_location="cpu")["checkpoint"])
        print("load saved model from {}.".format(args.train_from_saved_model))
    
    model.to(device)
    if torch.cuda.device_count() > 1:
            print("Let's use", torch.cuda.device_count(), "GPUs!")
            model = torch.nn.DataParallel(model, device_ids = list(range(torch.cuda.device_count())))


    if args.load_path == "":
        train(args, model, train_features, dev_features, test_features)
    else:
        model.load_state_dict(torch.load(args.load_path, map_location="cpu")['checkpoint'])
        T_features = test_features
        pred = report(args, model, T_features)
        with open("./submit_result/result.json", "w") as fh:
            json.dump(pred, fh)


if __name__ == "__main__":
    main()
