# Script Inventory

This file explains the scripts kept in the release tree. Scripts not listed here were exploratory or cluster-specific early trials and have been removed from the reproducibility release.

## Main Training Scripts

| Script | Purpose |
| --- | --- |
| `train_balanceloss.py` | Main Re-DocRED training/evaluation entry. Supports the pair-map CNN branch, attention residual fusion, fallback gate, relation bias, pair interaction, and No-CNN axial relation variants. |
| `train_bio.py` | Generic converted-dataset training entry used for DWIE and HacRED. It shares the CoReE-Net model implementation with `train_balanceloss.py` but uses converted `.data` files and simplified metrics. |

## Model and Utility Files

| File | Purpose |
| --- | --- |
| `model_balanceloss.py` | Defines the DocRE model, pair-map CNN branch, branch flags, classifiers, and loss path. |
| `relation_axial_transformer.py` | Implements the No-CNN Axial Relation Transformer branch. |
| `attn_unet.py` | CNN/U-Net pair-map decoder used by the pair-map CNN branch. |
| `losses.py` | Balanced loss utilities. |
| `utils_sample.py` | Random seed setup, collate functions, and negative sampling utilities. |
| `prepro.py` | Re-DocRED, DWIE/HacRED-style converted data readers, and feature cache generation. |
| `evaluation.py` | Re-DocRED official-style evaluation conversion and metrics. |
| `long_seq.py` | Long-sequence encoding helpers. |
| `element_wise.py` | Element-wise neural layers used by the model. |

## Release Scripts

| Script | Purpose |
| --- | --- |
| `scripts/run_paper_baseline.sh` | Re-DocRED baseline pair-map CNN training on `train_annotated.json`. Kept for baseline comparison. |
| `scripts/run_paper_hn.sh` | Re-DocRED hard-negative training path. Kept for ablation comparison. |
| `scripts/run_paper_attnres.sh` | Re-DocRED pair-map CNN branch with attention residual fusion, fallback gate, relation bias, and pair interaction. |
| `scripts/run_paper_attnres_nogate.sh` | Re-DocRED ablation without fallback gate. |
| `scripts/run_nohn_two_seeds.sh` | Re-DocRED no-hard-negative ablation for two seeds. |
| `scripts/run_nightly_paper_experiments.sh` | Batch launcher for the manuscript ablation queue. |
| `scripts/launch_dwie_queue.sh` | Trains DWIE pair-map CNN and No-CNN axial branches, then runs same-threshold fusion. |
| `scripts/launch_hacred_queue.sh` | Trains HacRED pair-map CNN and No-CNN axial branches, then runs same-threshold fusion. |
| `scripts/bio_fusion_eval.py` | Loads two checkpoints, searches the best dev threshold for each branch and the fused scores, and reports dev/test metrics under one threshold protocol. |
| `scripts/ab_overlap_analysis.py` | Computes branch disagreement/overlap statistics for DWIE and HacRED. |
| `scripts/monitor_dwie.py` | Lightweight DWIE log/status monitor used during long server runs. |
| `scripts/monitor_hacred.py` | Lightweight HacRED log/status monitor used during long server runs. |
| `scripts/check_backbone_models.py` | Checks whether expected pretrained backbone directories/files exist. |

## Dataset Conversion Scripts

| Script | Purpose |
| --- | --- |
| `scripts/data/convert_dwie_hf.py` | Converts DWIE-style Hugging Face/downloaded records into the `.data` format expected by `train_bio.py`. |
| `scripts/data/fetch_dwie_content.py` | Fetches DWIE document content from article mappings when only annotation metadata is present. |
| `scripts/data/convert_hacred.py` | Converts HacRED JSON files into the `.data` format and emits `rel2id.json`. |

## Postprocessing Tools

| Script | Purpose |
| --- | --- |
| `tools/postprocess/ensemble_vote.py` | Historical same-architecture checkpoint voting utility for Re-DocRED. |
| `tools/postprocess/ensemble_eval.py` | Historical union ensemble evaluator. |
| `tools/postprocess/ensemble_3model.py` | Compatibility wrapper for three-checkpoint ensemble evaluation. |
| `tools/postprocess/extract_base_scores.py` | Extracts base checkpoint scores for candidate triples. |
| `tools/postprocess/extract_verifier_scores.py` | Extracts verifier probabilities aligned to candidate order. |
| `tools/postprocess/combine_results.py` | Combines candidate and verifier outputs with a fixed threshold. |
| `tools/postprocess/combine_results_multi_threshold.py` | Threshold sweep version of `combine_results.py`. |

## Logs

`logs/` is intentionally retained. It contains historical evidence for model selection, failed trials, and successful paper runs. Logs are not executable scripts and are not cleaned aggressively.
