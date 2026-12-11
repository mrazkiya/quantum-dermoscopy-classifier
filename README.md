# Hybrid Quantum-Classical Skin Lesion Classification on HAM10000

[![Paper](https://img.shields.io/badge/Paper-IEEE%20Access-00629B)](https://ieeexplore.ieee.org/document/11579778/)
![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C)
![PennyLane](https://img.shields.io/badge/PennyLane-VQC-6C3FC7)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

Code for the IEEE Access paper
**[Evaluation Integrity in Hybrid Quantum-Classical Skin Lesion Classification: A Data-Leakage Audit and Lesion-Level Correction on HAM10000](https://ieeexplore.ieee.org/document/11579778/)**.

The model pairs a ResNet50 backbone with a 4-qubit variational quantum circuit (PennyLane) and fuses both
feature streams by concatenation to classify dermoscopy images into 7 classes. The repository covers the
whole study. That includes a systematic ablation of the hybrid architecture, a **data-leakage audit** that
found the original evaluation was inflated, and a re-evaluation on a leakage-free, lesion-level split
across 5 random seeds.

## Key results (leakage-free, lesion-level split, 5 seeds)

| Model | Accuracy | Macro F1 | Melanoma recall | Macro AUC |
|-------|---------:|---------:|----------------:|----------:|
| **Config I**: ResNet50 (layers 2–4) + 4-qubit VQC, concat fusion, focal loss, TTA | **78.41% ± 0.74** | **0.804** | **67.0%** | **0.964** |
| Same architecture as originally submitted, re-evaluated | 76.17% ± 1.91 | 0.774 | 63.0% | — |
| Parameter-matched classical MLP (36 params) in place of the VQC | 78.14% ± 1.70 | 0.786 | 75.1% | — |

Test set: 517 original HAM10000 images. No lesion appears in more than one split.

<p align="center">
  <img src="final_pipeline/revision_results/final_configI_paper/confusion_matrix_configI.png" width="45%">
  <img src="final_pipeline/revision_results/final_configI_paper/roc_configI.png" width="45%">
</p>

## Findings

1. **Data leakage audit.** The first pipeline split an already-augmented image pool, so augmented copies of
   test lesions ended up in training. 1,095 original images crossed split boundaries, 511 of them between
   train and test. This inflated test accuracy from about 76% to 94.57%.
2. **Lesion-level correction.** HAM10000 has 10,015 images of only 7,470 lesions. The corrected split groups
   on `lesion_id` before any augmentation, which leaves zero cross-split leakage.
3. **Honest ceiling of about 78.4%.** An optimisation sweep over 9 configurations found that only
   test-time augmentation helped every seed. Focal loss raised melanoma recall by about 4 pp.
   EfficientNet-B4, ViT-B/16, full fine-tuning and cosine scheduling did not help.
4. **The quantum branch is not the driver.** A 36-parameter classical MLP matches the VQC
   (+0.27 pp, p = 0.81). Fusing the two branches is what matters: concat fusion beats the backbone
   without fusion by about 20 pp.
5. **Trainability.** A barren-plateau diagnostic shows gradient variance decays with qubit count but not with
   circuit depth. Depolarising noise at p = 0.01 does not change the operating point.

Per-class recall (Config I, pooled over 5 seeds):

| akiec | bcc | bkl | df | mel | nv | vasc |
|------:|----:|----:|---:|----:|---:|-----:|
| 57.8% | 87.3% | 80.4% | 84.4% | 67.0% | 85.0% | 87.1% |

## Repository layout

```
final_pipeline/
  configs/            hyperparameters and paths
  data/               lesion-level split builder, offline augmentation, data loaders
  models/             hybrid ResNet50 + VQC models and fusion variants
  training/           training scripts for each study phase
  evaluation/         Grad-CAM and quantum-circuit analysis
  splits_v2/          lesion-level train/val/test manifests (used for all reported results)
  revision_results/   leakage audit, corrected multi-seed experiments, final Config I figures
    REVISION_FULL_REPORT.md   consolidated report of the audit and all corrected experiments
  results/, notebooks/ original ablation study (pre-correction, kept for reference)
thesis-website/       Streamlit and Flask demo with Grad-CAM explanations
```

> `results/` and `notebooks/` hold the original ablation phases, which were run on the leaky split. Their
> absolute numbers are inflated. Use `revision_results/` for valid figures.

## Setup

```bash
git clone https://github.com/mrazkiya/quantum-dermoscopy-classifier.git
cd quantum-dermoscopy-classifier
pip install -r thesis-website/requirements.txt
```

**Dataset.** Download HAM10000 from the
[Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T) and extract the images to `MNIST10000/dataset_raw/`
next to `final_pipeline/`. The dataset is licensed CC BY-NC 4.0 and is not included here. The sample images in
`thesis-website/assets/sample_images/` come from HAM10000 under the same license.

**Build the lesion-level split and the augmented training pool:**

```bash
cd final_pipeline
python -m data.splits_v2
python -m data.generate_augmented_v2
```

## Demo app

```bash
cd thesis-website
cp .env.example .env              # optional: LLM provider for patient-friendly explanations
streamlit run streamlit_app/app.py
# or: python flask_app/app.py
```

Model weights are not stored in git. Download `C0_no_clahe_best.pth` from the
[Releases](https://github.com/mrazkiya/quantum-dermoscopy-classifier/releases) page into
`thesis-website/assets/model_weights/`. The demo model comes from the original pipeline, so treat its
predictions as illustrative.

## Citation

If you use this code, please cite the IEEE Access paper linked above.

## Disclaimer

This is a research prototype. It is not a medical device and must not be used for clinical diagnosis.
