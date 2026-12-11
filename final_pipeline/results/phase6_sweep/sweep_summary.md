# Phase 6: Quantum Architecture Sweep

## Part A: Qubit Sweep
| Qubits | Val Acc | Test Acc | Macro F1 |
|--------|---------|----------|----------|
| 2 | 0.8729 | 0.8714 | 0.8713 |
| 4 | 0.8919 | 0.9029 | 0.9040 |
| 6 | 0.8967 | 0.8867 | 0.8872 |
| 8 | 0.8590 | 0.8562 | 0.8561 |

## Part B: Depth Sweep
| Depth | Q Params | Val Acc | Test Acc | Macro F1 |
|-------|----------|---------|----------|----------|
| 1 | 12 | 0.8224 | 0.8295 | 0.8255 |
| 2 | 24 | 0.8514 | 0.8600 | 0.8599 |
| 3 | 36 | 0.8986 | 0.9048 | 0.9063 |
| 5 | 60 | 0.8981 | 0.8924 | 0.8938 |
| 7 | 84 | 0.8962 | 0.8943 | 0.8948 |

## Part C: Ansatz Comparison
| Ansatz | Val Acc | Test Acc | Macro F1 |
|--------|---------|----------|----------|
| StronglyEntangling | 0.8971 | 0.8819 | 0.8830 |
| BasicEntangler | 0.8924 | 0.8914 | 0.8922 |
| RandomLayers | 0.8933 | 0.8829 | 0.8832 |
