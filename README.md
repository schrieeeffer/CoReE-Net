# CoReE-Net

Code release for **CoReE-Net: Complementary Relation Extraction Network for Document-Level Relation Extraction**.

CoReE-Net studies whether two structurally different DocRE reasoning branches are complementary:

- **Pair-map CNN branch**: a DocuNet-style entity-pair map with CNN/U-Net reasoning, attention residual fusion, fallback gating, relation bias, and pair interaction.
- **No-CNN Axial Relation Transformer branch**: relation-pair reasoning over the entity-pair map without convolution, using axial attention and attention residual connections.
- **CNN--Transformer fusion**: score-level fusion with threshold calibration, used as the final CoReE-Net decision layer.

The release is organized around the experiments reported in the paper on Re-DocRED, DWIE, and HacRED.

## Repository Layout

```text
docunet/
  train_balanceloss.py              # Re-DocRED training/evaluation entry
  train_bio.py                      # Converted DWIE/HacRED training entry
  model_balanceloss.py              # Main CoReE-Net model components
  relation_axial_transformer.py     # No-CNN Axial Relation Transformer
  attn_unet.py                      # Pair-map CNN/U-Net decoder
  prepro.py                         # Dataset readers and feature caching
  evaluation.py                     # Re-DocRED official-style metrics
  scripts/                          # Reproducibility launch/evaluation scripts
  scripts/data/                     # Dataset conversion utilities
  tools/postprocess/                # Historical score extraction and ensemble tools
  docs/                             # Reproduction notes, script inventory, results
  logs/                             # Preserved experiment logs
```

Large datasets, pretrained encoders, and checkpoints are intentionally not tracked by git. See `docs/REPRODUCIBILITY.md` for the expected local layout.

## Environment

The original experiments used Python 3.8, PyTorch 1.10 with CUDA 11.3, and Transformers 4.20.1. Install the dependencies with:

```bash
pip install -r requirement.txt
```

If your CUDA version differs, install the matching PyTorch build first, then install the remaining packages.

## Minimal Reproduction

Prepare datasets under:

```text
dataset/Re-DocRED/
dataset/dwie/
dataset/hacred/
```

Run the Re-DocRED pair-map CNN branch:

```bash
PYTHON_BIN=python DOCUNET_MODEL_PATH=/path/to/bert-base-cased bash scripts/run_paper_attnres.sh
```

Run DWIE or HacRED branch training and same-threshold fusion:

```bash
PY=python MODEL=/path/to/bert-base-cased bash scripts/launch_dwie_queue.sh
PY=python MODEL=/path/to/bert-base-chinese bash scripts/launch_hacred_queue.sh
```

Run the cross-branch overlap analysis after both checkpoints are available:

```bash
python scripts/ab_overlap_analysis.py \
  --dataset dwie \
  --data_dir ./dataset/dwie \
  --checkpoint_a ./checkpoint/dwie/dwie_branch_a_seed2027.pt \
  --checkpoint_b ./checkpoint/dwie/dwie_branch_b_seed2027.pt \
  --model_name_or_path /path/to/bert-base-cased \
  --split dev \
  --threshold 0.0 \
  --lambda_a 0.45 \
  --output logs/dwie/dwie_ab_overlap_dev.json
```

For complete commands and script meanings, read `docs/SCRIPTS.md`.

## Reported Results

The paper-level result summary is stored in `docs/RESULTS.md`. The main Re-DocRED result is the calibrated CNN--Transformer fusion, which reaches **78.05 dev F1** and **76.88 Ign F1** in the server run used for the manuscript. DWIE and HacRED are used as additional DocRE-style datasets to validate complementarity rather than as leaderboard-optimized submissions.

## Notes

- `logs/` is preserved as experiment evidence.
- `checkpoint/`, raw datasets, feature caches, and pretrained encoders are ignored by git because they are large or machine-specific.
- Historical exploratory scripts that were unrelated to the final CoReE-Net paper path have been removed from the release tree.
