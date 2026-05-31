# Postprocessing Tools

This directory keeps lightweight postprocessing utilities that are useful for reproducing historical Re-DocRED ensemble and verifier-style runs.

For the current CoReE-Net manuscript, the primary release path is:

1. train branch checkpoints with the scripts under `scripts/`;
2. evaluate same-threshold fusion with `scripts/bio_fusion_eval.py` for DWIE/HacRED;
3. compute branch overlap with `scripts/ab_overlap_analysis.py`;
4. use the preserved `logs/` and `docs/RESULTS.md` for the exact server-side Re-DocRED result summary.

The tools here are retained for traceability and additional analysis, not as the preferred entry point for new runs.
