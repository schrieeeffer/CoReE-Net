#!/usr/bin/env python3
import argparse
import json
import os
from collections import OrderedDict
from time import sleep

import requests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--article_map", required=True)
    parser.add_argument("--annos", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    article_map = json.load(open(args.article_map, encoding="utf-8"))
    if args.limit:
        article_map = article_map[: args.limit]

    ok = 0
    failed = []
    for idx, item in enumerate(article_map, 1):
        article_id = item["id"]
        out_path = os.path.join(args.output, article_id + ".json")
        if os.path.exists(out_path):
            ok += 1
            continue
        anno_path = os.path.join(args.annos, article_id + ".json")
        try:
            anno = json.load(open(anno_path, encoding="utf-8"))
            data = requests.get(item["url"], timeout=20, allow_redirects=True).json()
            content = "{}\n{}\n{}".format(data.get("name", ""), data.get("teaser", ""), data.get("text", ""))
            merged = OrderedDict(
                {
                    "id": anno["id"],
                    "content": content,
                    "tags": anno["tags"],
                    "mentions": anno["mentions"],
                    "concepts": anno["concepts"],
                    "relations": anno["relations"],
                    "frames": anno.get("frames", []),
                    "iptc": anno.get("iptc", []),
                }
            )
            json.dump(merged, open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
            ok += 1
        except Exception as exc:
            failed.append((article_id, repr(exc)))
        if idx % 50 == 0:
            print(f"processed={idx} ok={ok} failed={len(failed)}")
        sleep(0.05)
    print(f"done ok={ok} failed={len(failed)}")
    if failed:
        print(failed[:20])


if __name__ == "__main__":
    main()
