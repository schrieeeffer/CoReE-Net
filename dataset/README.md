# Dataset Layout

Raw benchmark files are not tracked by git. Prepare datasets locally with this layout:

```text
dataset/
  Re-DocRED/
    train_annotated.json
    train_distant.json
    train_augmented_hn.json
    dev.json
    test.json
    rel_info.json
  dwie/
    train.data
    dev.data
    test.data
    rel2id.json
  hacred/
    train.data
    dev.data
    test.data
    rel2id.json
```

Feature cache files such as `*.pkl` are generated automatically by the preprocessing readers and should not be committed.
