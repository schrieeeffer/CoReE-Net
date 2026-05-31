#!/usr/bin/env python3
import argparse
import ast
import hashlib
import json
import os
import re
from collections import Counter, defaultdict

import pandas as pd


TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
SENT_END = {".", "?", "!"}


def as_list(value):
    if isinstance(value, str):
        return ast.literal_eval(value)
    return list(value)


def as_dict(value):
    if isinstance(value, dict):
        return value
    return {k: value[k] for k in value.dtype.names}


def tokenize_with_offsets(text):
    return [(m.group(), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


def sentencize(tokens):
    sents = []
    cur = []
    for tok, start, end in tokens:
        cur.append((tok, start, end))
        if tok in SENT_END:
            sents.append(cur)
            cur = []
    if cur:
        sents.append(cur)
    return sents


def token_span(tokens, start, end):
    idx = [i for i, (_, s, e) in enumerate(tokens) if not (e <= start or s >= end)]
    if not idx:
        return None
    return idx[0], idx[-1] + 1


def split_rows(df, dev_size):
    train_rows, test_rows = [], []
    for row in df.to_dict("records"):
        tags = as_list(row["tags"])
        if "test" in tags:
            test_rows.append(row)
        elif "train" in tags:
            train_rows.append(row)
    train_rows = sorted(train_rows, key=lambda r: r["id"])
    test_rows = sorted(test_rows, key=lambda r: r["id"])
    dev_rows = train_rows[-dev_size:]
    train_rows = train_rows[:-dev_size]
    return train_rows, dev_rows, test_rows


def build_rel2id(rows):
    rels = set()
    for row in rows:
        for rel in as_list(row["relations"]):
            rels.add(as_dict(rel)["p"])
    return {"1:NR:2": 0, **{r: i + 1 for i, r in enumerate(sorted(rels))}}


def concept_type(concept):
    tags = [str(t) for t in as_list(concept.get("tags", []))]
    for tag in tags:
        if tag.startswith("type::") and tag not in {"type::entity", "type::misc", "type::object"}:
            return tag.split("::", 1)[1]
    for tag in tags:
        if tag.startswith("type::"):
            return tag.split("::", 1)[1]
    return "entity"


def convert_row(row, rel2id, negative_stride):
    text = row["content"]
    tokens = tokenize_with_offsets(text)
    if not tokens:
        return None

    concepts = {int(as_dict(c)["concept"]): as_dict(c) for c in as_list(row["concepts"])}
    mentions_by_concept = defaultdict(list)
    for mention in as_list(row["mentions"]):
        mention = as_dict(mention)
        cid = int(mention["concept"])
        span = token_span(tokens, int(mention["begin"]), int(mention["end"]))
        if span is not None and cid in concepts:
            mentions_by_concept[cid].append((mention, span))
    if len(mentions_by_concept) < 2:
        return None

    rel_map = defaultdict(list)
    for rel in as_list(row["relations"]):
        rel = as_dict(rel)
        h, t, label = int(rel["s"]), int(rel["o"]), rel["p"]
        if h in mentions_by_concept and t in mentions_by_concept and label in rel2id:
            rel_map[(h, t)].append(label)

    cids = sorted(mentions_by_concept)
    candidate_pairs = set(rel_map)
    for h in cids:
        for t in cids:
            if h == t or (h, t) in rel_map:
                continue
            digest = hashlib.md5(f"{row['id']}:{h}:{t}".encode("utf-8")).hexdigest()
            if (int(digest[:8], 16) % negative_stride) == 0:
                candidate_pairs.add((h, t))
    if not candidate_pairs:
        return None

    text_field = "|".join(" ".join(tok for tok, _, _ in sent) for sent in sentencize(tokens))
    out = [row["id"], text_field]
    stats = Counter()
    for h, t in sorted(candidate_pairs):
        labels = rel_map.get((h, t), ["1:NR:2"])
        label = labels[0]
        stats["pos" if label != "1:NR:2" else "neg"] += 1
        h_mentions = mentions_by_concept[h]
        t_mentions = mentions_by_concept[t]
        h_starts = ":".join(str(s) for _, (s, _) in h_mentions)
        h_ends = ":".join(str(e) for _, (_, e) in h_mentions)
        t_starts = ":".join(str(s) for _, (s, _) in t_mentions)
        t_ends = ":".join(str(e) for _, (_, e) in t_mentions)
        h_concept = concepts[h]
        t_concept = concepts[t]
        out.extend(
            [
                label,
                "L2R",
                "CROSS",
                "0-0",
                "0-0",
                str(h),
                "|".join(str(m["text"]) for m, _ in h_mentions),
                concept_type(h_concept),
                h_starts,
                h_ends,
                "0",
                str(t),
                "|".join(str(m["text"]) for m, _ in t_mentions),
                concept_type(t_concept),
                t_starts,
                t_ends,
                "0",
            ]
        )
    return "\t".join(out), stats


def write_split(rows, rel2id, output, negative_stride):
    os.makedirs(os.path.dirname(output), exist_ok=True)
    stats = Counter()
    with open(output, "w", encoding="utf-8") as fh:
        for row in rows:
            converted = convert_row(row, rel2id, negative_stride)
            if converted is None:
                continue
            line, row_stats = converted
            fh.write(line + "\n")
            stats["docs"] += 1
            stats.update(row_stats)
    print(f"wrote {output}: docs={stats['docs']} positives={stats['pos']} negatives={stats['neg']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--dev_size", type=int, default=100)
    parser.add_argument("--negative_stride", type=int, default=8)
    args = parser.parse_args()

    df = pd.read_parquet(args.input)
    train_rows, dev_rows, test_rows = split_rows(df, args.dev_size)
    rel2id = build_rel2id(train_rows + dev_rows + test_rows)
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "rel2id.json"), "w", encoding="utf-8") as fh:
        json.dump(rel2id, fh, indent=2, sort_keys=True)
    write_split(train_rows, rel2id, os.path.join(args.output_dir, "train.data"), args.negative_stride)
    write_split(dev_rows, rel2id, os.path.join(args.output_dir, "dev.data"), args.negative_stride)
    write_split(test_rows, rel2id, os.path.join(args.output_dir, "test.data"), args.negative_stride)
    print(f"relations={len(rel2id)} train={len(train_rows)} dev={len(dev_rows)} test={len(test_rows)}")


if __name__ == "__main__":
    main()
