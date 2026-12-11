# Task 5 — OLD vs NEW split-protocol comparison (numbers only)

Same 5 seeds (13/21/42/87/100), same model code, same epochs/optimizer. The ONLY difference per config is the split protocol.

- OLD = leaky augmented-pool split (`load_balanced_offline`, 1050-image test).
- NEW = lesion-level split (`load_balanced_offline_v2`, 517-image test).
NEW cells reused from Task 2 (baseline) and Task 4 Part A (I, J); same harness/seeds.

## Accuracy / Macro F1 / Melanoma recall

| Config | Protocol | Test n | Acc mean±std | Macro F1 | Mel recall |
|---|---|---:|---:|---:|---:|
| Baseline (ResNet50 l3+4, VQC, CE) | OLD | 1050 | 87.45 ± 1.87 | 0.8753 | 75.5 |
| Baseline (ResNet50 l3+4, VQC, CE) | NEW | 517 | 76.17 ± 1.91 | 0.7739 | 63.0 |
| Config I (l2+3+4, focal, TTA, VQC) | OLD | 1050 | 89.20 ± 2.45 | 0.8925 | 76.6 |
| Config I (l2+3+4, focal, TTA, VQC) | NEW | 517 | 78.41 ± 0.74 | 0.8041 | 67.0 |
| Config J (l2+3+4, focal, TTA, MLP-36) | OLD | 1050 | 89.52 ± 2.00 | 0.8968 | 80.6 |
| Config J (l2+3+4, focal, TTA, MLP-36) | NEW | 517 | 78.14 ± 1.70 | 0.7855 | 75.1 |

## Per-seed accuracy (all cells)

| Config | Protocol | s13 | s21 | s42 | s87 | s100 |
|---|---|---:|---:|---:|---:|---:|
| Baseline (ResNet50 l3+4, VQC, CE) | OLD | 86.76 | 89.81 | 86.38 | 88.95 | 85.33 |
| Baseline (ResNet50 l3+4, VQC, CE) | NEW | 77.56 | 76.21 | 77.56 | 76.60 | 72.92 |
| Config I (l2+3+4, focal, TTA, VQC) | OLD | 91.62 | 89.33 | 90.95 | 85.33 | 88.76 |
| Config I (l2+3+4, focal, TTA, VQC) | NEW | 78.14 | 78.14 | 77.76 | 78.34 | 79.69 |
| Config J (l2+3+4, focal, TTA, MLP-36) | OLD | 90.00 | 91.52 | 88.10 | 91.14 | 86.86 |
| Config J (l2+3+4, focal, TTA, MLP-36) | NEW | 78.72 | 79.69 | 78.72 | 78.34 | 75.24 |

## Leakage audit (train↔test boundary)

| Protocol | Test images | image_ids crossing | lesion_ids crossing |
|---|---:|---:|---:|
| OLD (leaky) | 1050 | 511 | 570 |
| NEW (lesion-level) | 517 | 0 | 0 |

(OLD any-split crossings: 1095 image_ids, 1114 lesion_ids. NEW verified in Task 1b.)
