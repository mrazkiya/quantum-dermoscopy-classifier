# Task 4 — Reviewer-requested experiments (numbers only)

Branch: `revision/task4-reviewer-experiments`
All training through the 5-seed harness, lesion-level
`load_balanced_offline_v2`, 517-image test set unchanged. No overall
conclusions are drawn here — figures only.

---

## Part A — Classical control for the quantum branch (Reviewer 1 / Comment 1)

Config I pipeline held fixed (ResNet50 layer2+3+4, focal γ=2, TTA, concat
fusion); only the second fusion branch changes. Seeds 13/21/42/87/100.
The classical branches receive the SAME input the VQC receives
(tanh(classical)·π) and emit the same 4-dim vector, so concat fusion is
byte-identical apart from the branch.

| Config | Second branch | Branch params | Acc mean±std | Macro F1 | Mel recall |
|---|---|---:|---:|---:|---:|
| Hybrid (VQC) | 4q / depth-3 StronglyEntangling | 36 | 78.41 ± 0.74 | 0.804 | 67.0 |
| J | MLP, parameter-matched | **36** | 78.14 ± 1.70 | 0.786 | 75.1 |
| K | MLP, classical | 292 | 77.33 ± 1.48 | 0.783 | 71.6 |

J's parameter count is exactly 36 (Linear(4,4)+Tanh+Linear(4,4,bias=False)
= 20 + 16), matching the VQC.

Pairwise paired tests (seed-aligned, n=5):

| Comparison | Δacc (hybrid − classical) | 95% CI | paired t-p | Wilcoxon p |
|---|---:|---:|---:|---:|
| Hybrid vs J (36-param MLP) | +0.27 pp | [−1.84, +2.38] | 0.813 | 0.875 |
| Hybrid vs K (292-param MLP) | +1.08 pp | [−0.29, +2.45] | 0.196 | 0.313 |

Pooled per-class recall (Wilson 95% CI), all three configs:

| Class | n/seed | Hybrid (VQC) [CI] | J (MLP-36) [CI] | K (MLP-292) [CI] |
|---|---:|---:|---:|---:|
| mel | 114 | 67.0 [63.1–70.8] | 75.1 [71.4–78.5] | 71.6 [67.7–75.1] |
| akiec | 37 | 57.8 [50.6–64.7] | 53.5 [46.3–60.6] | 59.5 [52.3–66.3] |
| df | 9 | 84.4 [71.2–92.3] | 77.8 [63.7–87.5] | 75.6 [61.3–85.8] |
| vasc | 14 | 87.1 [77.3–93.1] | 85.7 [75.7–92.1] | 88.6 [79.0–94.1] |

(Full per-class precision+recall CIs for all configs in
`partA_comparison.json`.)

Per-seed accuracy:

| Seed | Hybrid (VQC) | J (MLP-36) | K (MLP-292) |
|---|---:|---:|---:|
| 13 | 78.14% | 78.72% | 76.40% |
| 21 | 78.14% | 79.69% | 78.92% |
| 42 | 77.76% | 78.72% | 77.95% |
| 87 | 78.34% | 78.34% | 75.24% |
| 100 | 79.69% | 75.24% | 78.14% |

---

## Part B — VQC gradient variance: offline vs online augmentation (Comment 5)

Config I hybrid trained under two conditions differing ONLY in
augmentation mode (offline = `dataset_augmented2/`; online = same
training-split lesion originals with the same flip/rot45/jitter pipeline
applied fresh each step). 3 seeds each, 400 optimizer steps logged. The
36 VQC gradients are read each step; on the exact `default.qubit`
simulator the backprop gradient equals the parameter-shift gradient.

| Metric | Offline | Online | Online / Offline |
|---|---:|---:|---:|
| Mean VQC grad L2 norm | 0.0435 | 0.0540 | 1.24× |
| Std of grad norm (over steps) | 0.0200 | 0.0248 | 1.24× |
| Mean within-step variance (across 36 params) | 6.21e-05 | 9.57e-05 | 1.54× |
| Mean across-seed variance of grad norm | 1.53e-04 | 3.75e-04 | 2.44× |

Final-step grad norm per seed: offline {0.032, 0.054, 0.068};
online {0.038, 0.029, 0.030}.

Plain statement (Part B question): the data **supports** the direction of
the "online augmentation destabilises the VQC gradients" claim — online
augmentation yields higher per-step gradient variance (1.54×) and notably
higher across-seed variance of the gradient norm (2.44×). The magnitude
is moderate, not extreme.

Artifacts: `gradvar_steps.csv`, `gradvar_summary.json`, `gradvar.png`.

---

## Part C — Noisy-simulator trainability sweep (Comment 2)

Barren-plateau diagnostic over 60 random inits × 3 seeds. Noisy =
`default.mixed` + depolarizing channel (p=0.01) after every gate;
cost = ⟨Z₀⟩; AngleEmbedding(Y) + StronglyEntanglingLayers, parameter-shift
gradients (float64).

**Metric correction.** The first version of this sweep estimated the
gradient variance from a *single* fixed weight component, `g[0,0,0]` —
the first `Rz(φ)` on the measured qubit 0. That component is a *structural
zero at depth 1*: all three rotations on the measured qubit and the
trailing `Rz(ω)` on every wire commute through to the ⟨Z₀⟩ measurement
and have exactly zero gradient when there is only one layer (verified
numerically: the depth-1 4-qubit gradient vector has these six components
at ~1e-17, while non-degenerate components are ~1e-2). The resulting
~1e-33 depth-1 point was therefore a metric artifact, **not** a barren
plateau. The metric is now:

> **mean over ALL parameters** of each parameter's gradient variance
> across the random initialisations.

This averages out per-parameter degeneracies and is the standard
barren-plateau estimator. Diagnostic in `diagnose_gradmetric.py`;
regenerated data/figure written to NEW files (originals retained).

Depth sweep (4 qubits), all-parameter metric:

| Depth | Noiseless Var | Noisy Var | Noisy / Noiseless |
|---|---:|---:|---:|
| 1 | 1.642e-02 ± 1.1e-03 | 1.598e-02 ± 1.1e-03 | 0.973 |
| 2 | 1.252e-02 ± 1.5e-03 | 1.219e-02 ± 1.4e-03 | 0.974 |
| **3** | **2.318e-02 ± 1.1e-03** | **2.257e-02 ± 1.1e-03** | 0.974 |
| 5 | 2.189e-02 ± 1.2e-03 | 2.131e-02 ± 1.2e-03 | 0.974 |
| 7 | 2.606e-02 ± 2.8e-04 | 2.537e-02 ± 2.7e-04 | 0.974 |

Qubit sweep (depth 3), all-parameter metric:

| Qubits | Noiseless Var | Noisy Var | Noisy / Noiseless |
|---|---:|---:|---:|
| 2 | 7.569e-02 ± 8.7e-03 | 7.368e-02 ± 8.5e-03 | 0.974 |
| **4** | **2.318e-02 ± 1.1e-03** | **2.257e-02 ± 1.1e-03** | 0.974 |
| 6 | 4.395e-03 ± 1.7e-04 | 4.279e-03 ± 1.7e-04 | 0.974 |

For cross-reference, the three depth-sweep metrics side by side
(noiseless): single degenerate param `g[0,0,0]` = {6.3e-33, 7.24e-03,
1.15e-02, 1.72e-02, 1.44e-02}; single non-degenerate param `[0,2,1]` =
{4.46e-02, 5.00e-02, 2.24e-02, 2.64e-02, 2.48e-02}; all-param mean (used
above) = {1.64e-02, 1.25e-02, 2.32e-02, 2.19e-02, 2.61e-02}. Both the
non-degenerate-param and all-param metrics remove the depth-1 collapse.

Plain statement (Part C question): with a non-degenerate metric, **depth
does not drive a plateau** — gradient variance is flat (~1.2e-2–2.6e-2)
across depths 1–7. The plateau is driven by **qubit count**: variance
falls ~exponentially (7.57e-02 → 2.32e-02 → 4.40e-03 over 2 → 4 → 6
qubits, ≈ 3–5× per +2 qubits). The **4-qubit / depth-3 operating point
does not shift under noise** — noisy gradient variance tracks the
noiseless value within ~3% at *every* swept point (constant
noisy/noiseless ≈ 0.974). Depolarizing noise at p=0.01 leaves the
trainability landscape unchanged at this scale.

Artifacts (regenerated): `noise_sweep_fixed.csv`, `noise_sweep_fixed.json`,
`noise_sweep_fixed.png`, generated by `run_noise_sweep_fixed.py`. The
original single-component artifacts (`noise_sweep.*`) are retained
unchanged for provenance.

---

STOP — Task 4 experiments complete; numbers reported, no conclusions
drawn. Awaiting instructions.
