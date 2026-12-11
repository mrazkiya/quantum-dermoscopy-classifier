# Phase 1: Classical vs Quantum Baselines

| Name | Quantum? | Fusion? | Val Acc | Test Acc | Macro F1 | Delta vs 1a |
|------|----------|---------|---------|----------|----------|--------------|
| 1a_classical_linear | False | False | 0.8886 | 0.8905 | 0.8906 | +0.00pp |
| 1b_classical_mlp | False | False | 0.6495 | 0.6610 | 0.5711 | -22.95pp |
| 1c_classical_fusion | False | True | 0.8890 | 0.8914 | 0.8926 | +0.10pp |
| 1d_quantum_v1_no_fusion | True | False | 0.8752 | 0.8705 | 0.8721 | -2.00pp |
| 1e_quantum_v2_weighted | True | True | 0.8986 | 0.8905 | 0.8908 | +0.00pp |
| 1e_quantum_v2_concat_BEST | True | True | 0.9033 | 0.9048 | 0.9063 | +1.43pp |
| 1e_quantum_v2_gated | True | True | 0.8833 | 0.8771 | 0.8782 | -1.33pp |
