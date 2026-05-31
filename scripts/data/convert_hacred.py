#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict


def load_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def sent_offsets(sents):
    offsets = []
    cur = 0
    for sent in sents:
        offsets.append(cur)
        cur += len(sent)
    return offsets


def stable_keep(doc_id, h, t, stride):
    if stride <= 1:
        return True
    digest = hashlib.md5(f"{doc_id}:{h}:{t}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % stride == 0


def convert_doc(doc, rel2id, negative_stride):
    sents = doc["sents_char"]
    vertex = doc["vertex_char"]
    labels = doc["labels_char"]
    offsets = sent_offsets(sents)
    rel_map = defaultdict(list)
    for label in labels:
        r = label["r"]
        if r in rel2id:
            rel_map[(int(label["h"]), int(label["t"]))].append(r)

    candidates = set(rel_map)
    for h in range(len(vertex)):
        for t in range(len(vertex)):
            if h == t or (h, t) in rel_map:
                continue
            if stable_keep(doc["id"], h, t, negative_stride):
                candidates.add((h, t))
    if not candidates:
        return None, Counter()

    row = [str(doc["id"]), "|".join(" ".join(sent) for sent in sents)]
    stats = Counter()
    for h, t in sorted(candidates):
        rels = rel_map.get((h, t), ["NA"])
        label = rels[0]
        stats["pos" if label != "NA" else "neg"] += 1
        h_mentions = vertex[h]
        t_mentions = vertex[t]
        h_starts = ":".join(str(offsets[m["sent_id"]] + m["pos"][0]) for m in h_mentions)
        h_ends = ":".join(str(offsets[m["sent_id"]] + m["pos"][1]) for m in h_mentions)
        t_starts = ":".join(str(offsets[m["sent_id"]] + m["pos"][0]) for m in t_mentions)
        t_ends = ":".join(str(offsets[m["sent_id"]] + m["pos"][1]) for m in t_mentions)
        row.extend(
            [
                label,
                "L2R",
                "CROSS",
                "0-0",
                "0-0",
                str(h),
                "|".join(m["name"] for m in h_mentions),
                h_mentions[0].get("type", "entity"),
                h_starts,
                h_ends,
                "0",
                str(t),
                "|".join(m["name"] for m in t_mentions),
                t_mentions[0].get("type", "entity"),
                t_starts,
                t_ends,
                "0",
            ]
        )
    return "\t".join(row), stats


def write_split(rows, rel2id, output, negative_stride):
    stats = Counter()
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "w", encoding="utf-8") as fh:
        for doc in rows:
            line, doc_stats = convert_doc(doc, rel2id, negative_stride)
            if line is None:
                continue
            fh.write(line + "\n")
            stats["docs"] += 1
            stats.update(doc_stats)
    print(f"wrote {output}: docs={stats['docs']} positives={stats['pos']} negatives={stats['neg']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--train_negative_stride", type=int, default=1)
    parser.add_argument("--eval_negative_stride", type=int, default=1)
    args = parser.parse_args()

    rel2id = json.load(open(os.path.join(args.source_dir, "rel2id.json"), encoding="utf-8"))
    if rel2id.get("NA") != 0:
        raise ValueError("Expected rel2id['NA'] == 0 for HacRED.")
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "rel2id.json"), "w", encoding="utf-8") as fh:
        json.dump(rel2id, fh, ensure_ascii=False, indent=2)
    for split, stride in [
        ("train", args.train_negative_stride),
        ("dev", args.eval_negative_stride),
        ("test", args.eval_negative_stride),
    ]:
        rows = load_jsonl(os.path.join(args.source_dir, f"{split}.json"))
        write_split(rows, rel2id, os.path.join(args.output_dir, f"{split}.data"), stride)
    print(f"relations={len(rel2id)}")


if __name__ == "__main__":
    main()
