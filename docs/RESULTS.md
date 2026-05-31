# Reported Experiment Results

This file summarizes the server-side results used for the manuscript tables.

## Re-DocRED

| Setting | Dev F1 | Ign F1 | Notes |
| --- | ---: | ---: | --- |
| Pair-map CNN single model | 76.60 | 75.44 | Strongest single-model branch. |
| No-CNN Axial Relation Transformer single model | 76.19 | 75.11 | Structurally different branch. |
| Pair-map CNN calibrated ensemble | 77.91 | 76.74 | Same-branch calibrated ensemble. |
| Axial Transformer calibrated ensemble | 77.79 | 76.65 | Same-branch calibrated ensemble. |
| CNN--Transformer global threshold fusion | 77.79 | 76.60 | Cross-branch fusion with one global threshold. |
| CNN--Transformer constrained calibration | 77.97 | 76.78 | Cross-branch fusion with constrained calibration. |
| CoReE-Net relation-wise calibration | **78.05** | **76.88** | Final reported Re-DocRED setting. |

## DWIE

| Setting | Dev P | Dev R | Dev F1 | Test F1 | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| Pair-map CNN branch | 76.83 | 70.34 | 73.44 | 74.93 | Same-threshold protocol. |
| No-CNN Axial Relation Transformer branch | 78.68 | 70.45 | 74.34 | 76.80 | Same-threshold protocol. |
| CoReE-Net fusion | 79.60 | 70.83 | **74.96** | 76.43 | `lambda_cnn=0.45`. |

## HacRED

| Setting | Dev P | Dev R | Dev F1 | Test P | Test R | Test F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pair-map CNN branch | 75.35 | 78.68 | 76.98 | 75.69 | 77.40 | 76.54 |
| No-CNN Axial Relation Transformer branch | 76.29 | 78.66 | 77.46 | 76.52 | 77.42 | 76.97 |
| CoReE-Net fusion | 77.13 | 78.94 | **78.02** | 77.58 | 77.89 | **77.73** |

## Complementarity Statistics

| Dataset | Gold | CNN correct | Axial correct | Shared correct | CNN-unique | Axial-unique | CoReE-Net correct | Jaccard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Re-DocRED | 17284 | 12871 | 12843 | 12225 | 646 | 618 | 13035 | 0.906 |
| DWIE | 1834 | 1290 | 1292 | 1201 | 89 | 91 | 1299 | 0.870 |
| HacRED | 10828 | 8520 | 8517 | 7922 | 598 | 595 | 8548 | 0.869 |

These numbers support the paper's main claim: the final improvement is better explained by complementary branch decisions and calibrated operating points than by a single isolated architecture change.
