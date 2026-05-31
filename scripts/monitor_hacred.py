#!/usr/bin/env python3
import glob
import json
import os
import re
import subprocess


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LOGDIR = os.path.join(ROOT, "logs", "hacred")


def run(cmd):
    return subprocess.run(cmd, shell=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT).stdout.strip()


def best_from_log(path):
    best = None
    pat = re.compile(r"dev_output:(\{.*?\}) \| test_output:(\{.*?\})")
    for line in open(path, encoding="utf-8", errors="ignore"):
        m = pat.search(line)
        if not m:
            continue
        dev = eval(m.group(1), {"__builtins__": {}})
        test = eval(m.group(2), {"__builtins__": {}})
        score = float(next(v for k, v in dev.items() if k.endswith("_F1")))
        if best is None or score > best[0]:
            best = (score, dev, test)
    return best


def main():
    print("== GPU ==")
    print(run("nvidia-smi --query-gpu=index,name,memory.used,memory.total,temperature.gpu,utilization.gpu --format=csv,noheader,nounits"))
    print("\n== Processes ==")
    ps = run("ps -eo pid,cmd | grep -E 'train_bio.py|bio_fusion_eval.py' | grep -v grep")
    print(ps or "no matching process")
    print("\n== Status ==")
    for path in sorted(glob.glob(os.path.join(LOGDIR, "*.status"))):
        base = os.path.splitext(path)[0]
        text = open(path, encoding="utf-8", errors="ignore").read()
        bad = run(f"grep -Ei 'Traceback|OOM|nan|RuntimeError|CUDA out of memory' {base}.log {base}.out 2>/dev/null | tail -5")
        print(os.path.basename(path), "done" if "END " in text else "running/pending", "bad=" + (bad or "none"))
    print("\n== Best Logs ==")
    for path in sorted(glob.glob(os.path.join(LOGDIR, "*.log"))):
        best = best_from_log(path)
        if best:
            print(os.path.basename(path), {"dev": best[1], "test": best[2]})
    print("\n== Fusion ==")
    for path in sorted(glob.glob(os.path.join(LOGDIR, "*fusion*.json"))):
        d = json.load(open(path, encoding="utf-8"))
        print(os.path.basename(path), {k: v.get("F1") for k, v in d.items() if isinstance(v, dict)})


if __name__ == "__main__":
    main()
