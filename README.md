# DeepRespire: A Multi-Branch Reliability Audit of Respiratory Sound Classification

<!-- Replace the badge below after linking to Zenodo -->
[![DOI](https://zenodo.org/badge/github/1512903629.svg)](https://doi.org/10.5281/zenodo.25870705)

Official codebase, benchmark scripts, and evaluation artifacts for **DeepRespire: A Multi-Branch Reliability Audit of Segmentation, Calibration, Stethoscope Signatures, and External Generalization in Respiratory Sound Classification** (submitted to *Machine Learning and Knowledge Extraction*, MDPI).

## Overview
DeepRespire is a two-tier, multi-branch empirical benchmark and reliability audit for automated respiratory sound analysis:
* **Tier 1 (Exploratory Multi-Branch Screening):** Evaluates Adaptive Respiratory Cycle Extraction (ARCE) and FP32 Log-Mel encoding across four respiratory cohorts—Obstructive, Restrictive/ILD, Pleural, and Infectious—under strict pre-segmentation subject/session-disjoint splits.
* **Tier 2 (Standardized Reliability Stress Tests):** Audits segmentation parity (ARCE vs. Fixed 2.0 s vs. 1D U-Net), post-hoc temperature calibration, split conformal triage, sub-band Grad-CAM saliency, learnable front-ends (SincNet, LEAF), AudioSet-pretrained AST, four-device stethoscope confounding on **ICBHI 2017**, and zero-shot external pediatric validation on **SPRSound** (12,527 events).

## Key Audit Findings
* **Segmentation Parity:** On strictly sample-matched ICBHI 2017 cycles, label-free ARCE (49.22%), 1D U-Net (49.69%), and Fixed 2.0 s windows (50.25%) perform comparably.
* **Calibration Boundaries:** L2-regularized temperature scaling substantially reduces ECE on overconfident backbones (e.g., EfficientNet-B0: 0.2878 → 0.0693; AST: 0.2001 → 0.0402), whereas unconstrained scaling collapses on small separable cohorts ($n = 16$).
* **External Generalization & Hardware Confounding:** All tested models scored below 50% ICBHI Score zero-shot on pediatric SPRSound, and patient-grouped linear probes recovered the recording stethoscope at 55.42%–56.63% balanced accuracy (chance: 25.0%).

## Upstream ARCE Module
This repository builds upon our openly archived ARCE segmentation library:
* **Lungbeat_DLBEA:** [https://github.com/supriyabrao/Lungbeat_DLBEA](https://github.com/supriyabrao/Lungbeat_DLBEA)
* **Zenodo DOI:** [https://doi.org/10.5281/zenodo.24860307](https://doi.org/10.5281/zenodo.25870705)

## Datasets
Raw audio files are excluded from this repository due to third-party licensing. All public datasets used in this study (ICBHI 2017, SPRSound, Asthma Detection Dataset V2, Respiratory Database@TR, KAUH, BRACETS, HLS-CMDS, Pulmonary Sound DB, and Coswara) can be accessed via the links in Table 16 of the manuscript.

## Citation
If you use this codebase or audit protocol, please cite:

```bibtex
@article{rao2026deeprespire,
  title   = {DeepRespire: A Multi-Branch Reliability Audit of Segmentation, Calibration, Stethoscope Signatures, and External Generalization in Respiratory Sound Classification},
  author  = {Rao, Supriya B and D'Souza, Sonia Maria and K, Kamaraj and T V, Raghu and S, Shailesh Shetty},
  journal = {Machine Learning and Knowledge Extraction},
  year    = {2026},
  note    = {Submitted}
}
