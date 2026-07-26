# Accuracy vs. Robustness: Transfer Learning Strategies for Histopathology Patch Classification Under Stain Variability

[![Status](https://img.shields.io/badge/status-under%20revision-yellow)]()
[![Conference](https://img.shields.io/badge/MICAD-2026-blue)]()
[![License](https://img.shields.io/badge/license-MIT-green)]()

> A controlled, convergence-fair comparison of four ResNet-18 transfer-learning strategies on **PatchCamelyon (PCam)**, evaluated for sensitivity to synthetic stain perturbation — with two of the paper's own hypotheses tested quantitatively and honestly reported as **negative results**.

---

## Abstract

Transfer learning from ImageNet-pretrained CNNs is the dominant paradigm for histopathology patch classification, yet how different fine-tuning strategies tolerate stain variability — a major obstacle to multi-site deployment — remains little studied. We present a controlled synthetic stain-perturbation sensitivity study comparing four ResNet-18 transfer learning strategies on PCam ($327{,}680$ lymph node patches):

- **S1** — Frozen backbone (feature extraction)
- **S2** — Partial fine-tuning
- **S3** — Full fine-tuning
- **S4** — Training from scratch

Each strategy is evaluated over three independent runs, **trained to convergence with per-strategy early stopping**, on clean data and under four levels of colour-jitter perturbation simulating cross-scanner stain variability.

---

## Key Finding

An accuracy–perturbation-tolerance trade-off:

$$
\text{AUC}_{S3}^{\text{clean}} = 0.9327 \pm 0.0092 \quad \text{(highest, but } \Delta_{S3} = 0.255 \text{, largest degradation)}
$$

$$
\Delta_{S1} = \text{AUC}(L0) - \text{AUC}(L3) = 0.038 \quad \text{(smallest degradation, most tolerant)}
$$

at **31% lower training cost** than S3. Under this fair, convergence-based protocol, S3 and S4 ($\Delta_{S4} = 0.265$) are much closer in sensitivity than an earlier fixed-epoch comparison suggested — and this gap is smaller than either strategy's own run-to-run standard deviation, so it should be read as a statistical tie, not a reliable ranking.

| Strategy | Clean AUC | $\Delta$ (L0→L3) | Std ($\Delta$, L3) |
|---|---|---|---|
| S1 Frozen | $0.8514 \pm 0.0017$ | **0.038** | 0.0012 |
| S2 Partial | $0.9132 \pm 0.0031$ | 0.140 | 0.0238 |
| S3 Full | $\mathbf{0.9327 \pm 0.0092}$ | 0.255 | 0.0507 |
| S4 Scratch | $0.8892 \pm 0.0067$ | 0.265 | 0.0342 |

---

## Two Hypotheses, Tested Quantitatively — Both Rejected

This project doesn't just report favorable results — it tests its own explanatory hypotheses and reports what actually happened, including when the data disagreed with the initial qualitative impression.

### 1. Grad-CAM attention-stability hypothesis — **not supported**

**Hypothesis:** S1's diffuse Grad-CAM attention (vs. S3's concentrated attention) explains its lower perturbation sensitivity.

**Test:** Clean-vs-severe-perturbation SSIM between Grad-CAM maps, $n=200$ patches per strategy.

$$
\text{SSIM}(\text{CAM}_{\text{clean}}, \text{CAM}_{\text{severe}})
$$

| Strategy | Mean SSIM | Std |
|---|---|---|
| S3 Full | **0.7195** (most stable) | 0.3982 |
| S2 Partial | 0.6960 | 0.3874 |
| S4 Scratch | 0.5891 | 0.2756 |
| S1 Frozen | **0.5726** (least stable) | 0.2898 |

**Result:** The *opposite* of the hypothesis — S3's attention is most stable, S1's is least stable, yet S1 remains the most robust strategy at the prediction level. The mechanism behind S1's robustness remains unidentified.

### 2. Clinical triage threshold ($p<0.50$) — **not deployment-ready**

**Test:** Sensitivity, specificity, NPV, and false-negative rate at the triage system's low-priority cutoff, full test split.

| Strategy | Sens. | Spec. | NPV | FN rate | Missed tumours |
|---|---|---|---|---|---|
| S1 Frozen | 0.708 | 0.844 | 0.743 | 29.3% | 4,791 / 16,377 |
| S2 Partial | 0.697 | 0.947 | 0.758 | 30.3% | 4,964 / 16,377 |
| **S3 Full** | **0.725** | **0.957** | **0.777** | **27.5%** | 4,508 / 16,377 |
| S4 Scratch | 0.619 | 0.950 | 0.714 | 38.1% | 6,245 / 16,377 |

**Result:** Even under S3 (the best strategy), roughly **1 in 4** patches labeled "low priority" are actually missed tumours. We do **not** recommend this threshold for clinical deprioritization.

---

## Repository Structure

```
.
├── manuscript/
│   ├── Revised_Manuscript_Paper544.docx      # Word version
│   ├── latex/
│   │   ├── main.tex                          # Springer LNCS source
│   │   └── figs/                             # all figures (PNG)
│   └── Response_to_Reviewers_Paper544.docx   # point-by-point reviewer response
├── notebooks/
│   ├── DNN_Project_Final_Analysis.ipynb      # training, evaluation, Grad-CAM, triage
│   └── DNN_Project_Final_Testing_training.ipynb
├── scripts/
│   ├── retrain_with_checkpointing.py         # per-strategy early-stopping training loop
│   ├── fixed_table6_stain_eval.py            # 3-run, full-test-split stain evaluation
│   ├── gradcam_ssim_analysis.py              # quantitative Grad-CAM stability test
│   ├── triage_metrics_analysis.py            # NPV/sensitivity/specificity at threshold
│   ├── plot_learning_curves_fixed.py         # variable-length early-stopping curves
│   └── gpu_diagnostic.py
├── results/                                  # CSV exports of all tables above
└── README.md
```

---

## Reproducing the Results

```bash
# 1. Environment
pip install torch torchvision pyarrow scikit-learn tqdm opencv-python matplotlib scikit-image

# 2. Train all strategies with early stopping (checkpoints saved incrementally)
#    See scripts/retrain_with_checkpointing.py — safe to re-run after interruption,
#    automatically skips completed runs found in /workspace/checkpoints/
python scripts/retrain_with_checkpointing.py

# 3. Recompute Table 5 (clean) — from the notebook's summary cell, using EXPERIMENTS

# 4. Recompute Table 6/7 (stain perturbation, full test split, 3-run mean ± std)
python scripts/fixed_table6_stain_eval.py

# 5. Quantitative Grad-CAM test (200 patches, clean vs. severe SSIM)
python scripts/gradcam_ssim_analysis.py

# 6. Triage metrics (NPV/sensitivity/specificity at p<0.50)
python scripts/triage_metrics_analysis.py
```

**Hardware used:** single NVIDIA RTX 5090 (32GB). Training is lightweight (ResNet-18, $96\times96$ inputs) — any GPU with $\geq 6$–8GB VRAM is sufficient; inference-only scripts (Grad-CAM, triage) run on CPU as well, just slower.

---

## Methodology Summary

| Component | Detail |
|---|---|
| Dataset | PatchCamelyon (PCam), $327{,}680$ patches, $96\times96$ H&E |
| Backbone | ResNet-18, ImageNet-1K pretrained (S1–S3), random init (S4) |
| Training | Adam, differential LR ($10^{-4}$ backbone / $10^{-3}$ head), per-strategy early stopping (patience $=3$) |
| Runs | 3 seeds per strategy (1001, 1002, 1003) |
| Perturbation | ColorJitter, 4 severity levels, fixed deterministic seed per sample |
| Evaluation | Full official test split ($n=32{,}768$), mean $\pm$ std across runs |

---

## Status

This manuscript is currently **under revision** for MICAD 2026 (Springer LNCS). It has not yet been presented or published. All results in this repository reflect the fully revised, convergence-fair, quantitatively-tested version of the analysis.

---

## Citation

```bibtex
@inproceedings{banerjee2026accuracy,
  title     = {Accuracy vs. Robustness: A Systematic Study of Transfer Learning Strategies for Histopathology Patch Classification Under Stain Variability},
  author    = {Banerjee, Soumya Sekhar},
  booktitle = {MICAD 2026 (under revision)},
  year      = {2026}
}
```

## License

MIT — see [LICENSE](LICENSE) for details.
