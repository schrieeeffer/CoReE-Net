#!/usr/bin/env python3
from transformers import AutoModel, AutoTokenizer

for path in ["models/pubmedbert", "models/scibert"]:
    print("loading", path)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModel.from_pretrained(path)
    print("ok", path, "vocab", len(tok), "hidden", model.config.hidden_size)
