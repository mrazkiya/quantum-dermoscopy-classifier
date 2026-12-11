# Phase 4: CLAHE Preprocessing Comparison

| Config | CLAHE Params | Val Acc | Test Acc | Macro F1 |
|--------|-------------|---------|----------|----------|
| C0_no_clahe | None | 0.9329 | 0.9457 | 0.9465 |
| C1_clahe_2_8 | (2.0, (8, 8)) | 0.9324 | 0.9429 | 0.9436 |
| C2_clahe_4_8 | (4.0, (8, 8)) | 0.9229 | 0.9324 | 0.9332 |
| C3_clahe_2_16 | (2.0, (16, 16)) | 0.9186 | 0.9324 | 0.9332 |
| C4_hist_eq | heq | 0.9100 | 0.9086 | 0.9083 |
