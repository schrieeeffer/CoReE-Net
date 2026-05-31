import torch
import random
import numpy as np

NEGATIVE_ALPHA = 8
POSITIVE_ALPHA = 1


def set_seed(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.n_gpu > 0 and torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

def configure_sampling(negative_alpha=None, positive_alpha=None):
    global NEGATIVE_ALPHA, POSITIVE_ALPHA
    if negative_alpha is not None:
        NEGATIVE_ALPHA = float(negative_alpha)
    if positive_alpha is not None:
        POSITIVE_ALPHA = int(positive_alpha)


def collate_fn_sample(batch):
    max_len = max([len(f["input_ids"]) for f in batch])
    input_ids = [f["input_ids"] + [0] * (max_len - len(f["input_ids"])) for f in batch]
    input_mask = [[1.0] * len(f["input_ids"]) + [0.0] * (max_len - len(f["input_ids"])) for f in batch]
    input_ids = torch.tensor(input_ids, dtype=torch.long)
    input_mask = torch.tensor(input_mask, dtype=torch.float)
    entity_pos = [f["entity_pos"] for f in batch]

    negative_alpha = NEGATIVE_ALPHA
    positive_alpha = POSITIVE_ALPHA
    labels, hts, evidences = [], [], []
    for f in batch:
        randnum = random.randint(0, 1000000)

        if 'pos_hts' in f:
            pos_hts = f['pos_hts']
            pos_labels = f['pos_labels']
            neg_hts = f['neg_hts']
            neg_labels = f['neg_labels']
            pos_evidence = f.get('pos_evidence', [[] for _ in pos_hts])
            neg_evidence = f.get('neg_evidence', [[] for _ in neg_hts])
        else:
            pos_hts = []
            pos_labels = []
            pos_evidence = []
            neg_hts = []
            neg_labels = []
            neg_evidence = []
            feature_evidence = f.get('evidence', [[] for _ in f['hts']])
            for h, l, ev in zip(f['hts'], f['labels'], feature_evidence):
                if l[0] == 1:
                    neg_hts.append(h)
                    neg_labels.append(l)
                    neg_evidence.append(ev)
                else:
                    pos_hts.append(h)
                    pos_labels.append(l)
                    pos_evidence.append(ev)

        if negative_alpha > 0:
            random.seed(randnum)
            random.shuffle(neg_hts)
            random.seed(randnum)
            random.shuffle(neg_labels)
            random.seed(randnum)
            random.shuffle(neg_evidence)
            lower_bound = int(max(20, len(pos_hts) * negative_alpha))
            hts.append( pos_hts * positive_alpha + neg_hts[:lower_bound] )
            labels.append( pos_labels * positive_alpha + neg_labels[:lower_bound] )
            evidences.append( pos_evidence * positive_alpha + neg_evidence[:lower_bound] )


    sent_pos = [f.get("sent_pos", []) for f in batch]
    output = (input_ids, input_mask, labels, entity_pos, hts, sent_pos, evidences)

    return output


def collate_fn(batch):
    max_len = max([len(f["input_ids"]) for f in batch])
    input_ids = [f["input_ids"] + [0] * (max_len - len(f["input_ids"])) for f in batch]
    input_mask = [[1.0] * len(f["input_ids"]) + [0.0] * (max_len - len(f["input_ids"])) for f in batch]
    input_ids = torch.tensor(input_ids, dtype=torch.long)
    input_mask = torch.tensor(input_mask, dtype=torch.float)
    entity_pos = [f["entity_pos"] for f in batch]

    labels = [f["labels"] for f in batch]
    hts = [f["hts"] for f in batch]
    sent_pos = [f.get("sent_pos", []) for f in batch]
    evidences = [f.get("evidence", [[] for _ in f["hts"]]) for f in batch]
    output = (input_ids, input_mask, labels, entity_pos, hts, sent_pos, evidences)
    return output
