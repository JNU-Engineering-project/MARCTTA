# MARCTTA: Source-Referenced and Consequence-Aware Memory for Continual Fundus Segmentation

[![Python 3.9](https://img.shields.io/badge/Python-3.9-blue.svg)](https://www.python.org/downloads/release/python-390/)
[![PyTorch 2.1](https://img.shields.io/badge/PyTorch-2.1.2-ee4c2c.svg)](https://pytorch.org/)
[![Status](https://img.shields.io/badge/Paper-Under%20Review%20(ESWA)-brightgreen.svg)](#citation)

Official implementation and reproduction package for the manuscript:

> **MARCTTA: Source-Referenced and Consequence-Aware Memory for Continual Fundus Segmentation**  
> Rui Mou\*, Ruijin Zhao\*, Chongwei He, Zhi-Ri Tang†  
> *School of Intelligent Systems Science and Engineering, Jinan University, Zhuhai 519070, China*  
> (\*Equal contribution; †Corresponding author: `tangzhiri@jnu.edu.cn`)

---

## Overview

In continual multi-source colour fundus optic disc (OD) and optic cup (OC) segmentation, acquisition-dependent camera appearance shifts and evolving historical streams degrade frozen source models. **MARCTTA** is a source-referenced, consequence-aware memory framework for single-image continual test-time adaptation (CTTA) that operates online **without target annotations or parameter updates**.

MARCTTA integrates three coordinated stages around a frozen 2D U-Net segmentation backbone:

1. **Source-Referenced Appearance Alignment & Anatomical Memory Admission**
   - Aligns incoming optic-nerve-head ROI RGB channel moments to source-domain (Drishti-GS / RIM-ONE-r3) statistics.
   - Screens candidate memory entries using Class Compact Density (CCD) together with four source-derived disc–cup anatomical descriptors: cup-to-disc area ratio, normalised centre distance, OD largest-connected-component connectedness, and OC largest-connected-component connectedness.
2. **Consequence-Aware Memory (CAM) Retrieval & Independent Source Anchor**
   - Constructs `KEEP` and single-entry `SWAP` candidate historical subsets (up to 25 swaps for $J=10, K=5$) from pre-update memory $\mathcal{M}_{t-1}$.
   - Scores candidate actions using a 108-dimensional, label-free consequence evaluator trained offline exclusively on source A/B five-fold out-of-fold predictions and kept frozen during target deployment.
   - Feeds the selected context into SABE/SFF to produce a memory-conditioned prediction and fuses it with the frozen-source prediction through an independent anatomy-weighted **Source Anchor**.
3. **Bounded Memory Maintenance (FD + QDR)**
   - Applies exact-content **Fingerprint Deduplication (FD)** before capacity competition so repeated appearances update occurrence counts without consuming extra slots.
   - Ranks non-duplicate entries via **Quality–Diversity–Residence (QDR)** utility so complementary historical cases remain retrievable across source switches and revisits.

---

## Main Experimental Results

All main results in the paper are averaged across three independent Source V2 checkpoints (`Seed 1`, `Seed 2`, `Seed 3`) evaluated on continuous single-image streams without target-stream gradient updates:

### 1. Two-Visit REFUGE C/D Continual Stream (1,600 Scored Visits)

| Setting | Baseline (SicTTA) | MARCTTA (Ours) | Improvement |
| :--- | :---: | :---: | :---: |
| Original source weights — C/D Macro Dice (%) | 78.06 ± 8.35 | **87.47 ± 0.18** | **+9.41 pp** |
| Original source weights — Macro IoU (%) | 67.30 | **78.68** | **+11.38 pp** |
| Matched Source V2 weights — Macro Dice (%) | 78.235 ± 2.090 | **87.468 ± 0.180** | **+9.233 pp** |
| Matched Source V2 weights — NTR (%) ↓ | 30.188 ± 9.698 | **8.396 ± 1.058** | **−21.792 pp** |

### 2. 3,640-Step Context-Interference Stress Stream (REFUGE C/D + 1,020 Unscored G1020)

| Method | capped ASSD (px) ↓ | HD95 (px) ↓ | vCDR Error ↓ | NTR (%) ↓ | Severe NTR (%) ↓ | $L_{\mathrm{NT}}$ (pp) ↓ | Dice P10 (%) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Source-only | 8.350 | 71.756 | 0.2194 | 0.00 | 0.00 | 0.00 | 33.37 |
| PTBN | 7.801 | 75.300 | 0.2697 | 21.08 | 17.88 | 2.04 | 42.11 |
| TENT | 7.674 | 26.954 | 0.0999 | 41.29 | 39.10 | 7.04 | 52.16 |
| CoTTA | 6.653 | 46.238 | 0.1748 | 11.31 | 8.21 | 0.53 | 60.58 |
| VPTTA | 8.205 | 66.127 | 0.2098 | 30.10 | 23.81 | 1.60 | 45.06 |
| SicTTA | 7.080 | 33.600 | 0.1353 | 35.17 | 32.71 | 3.43 | 65.27 |
| **MARCTTA (Ours)** | **4.556** | **11.805** | **0.0667** | **8.46** | **6.23** | **0.29** | **76.73** |

### 3. Complementarity & Long-Term Source Revisits
- **Alignment-strength analysis ($\alpha = 1.0$)**: Historical memory improves Macro Dice by **+8.78 percentage points** over the matched no-memory RGB-aligned baseline (`77.83% → 86.61%`).
- **PAPILA patient-grouped revisits (244 patients, 488 eyes, 2,958-step warm stream)**: Between-method history effect favours MARCTTA over SicTTA by **+1.857 Dice points** (`95% CI [+1.407, +2.394]`).
- **Independent REFUGE C/D revisits (QDR vs. FIFO)**: QDR retains first-visit entries across long intervening streams (`47.3%` hits on C return; `91.3%` hits on D return) and improves Macro Dice by **+0.185 pp** (C) and **+0.586 pp** (D), with larger early-window gains (`+0.782 pp` / `+1.249 pp` on the first 50 return cases).

---

## Repository Structure

The current release in `MARC/` provides the self-contained **Seed 1 A/B-only C/D reference package** (frozen Source V2 Seed 1 weights, A/B-only five-fold HGB CAM evaluator, fixed native Source Anchor, manifests, verification receipts, and runnable scripts). The complete multi-seed, context-stress, and source-revisit code suite will be added upon publication.

```text
MARCTTA/
├── README.md                                  # Project overview and usage guide
└── MARC/                                      # Packaged Seed 1 A/B-only C/D reference release
    ├── environment.yml                        # Conda environment specification (Python 3.9, PyTorch 2.1.2, CUDA 12.1)
    ├── PACKAGE_CONTENTS.md                    # Detailed scope of included and excluded assets
    ├── README.md                              # Detailed Chinese notes for the Seed 1 package
    ├── SHA256SUMS                             # Cryptographic checksums for package verification
    ├── scripts/
    │   ├── run_seed1_cd.sh                    # End-to-end reproduction wrapper (inference + receipt check + scoring)
    │   ├── run_memory_only_cd.py              # Label-free online inference entry point (1,600-step C/D stream)
    │   ├── score_memory_only_cd.py            # Post-inference independent evaluator with receipt & hash checks
    │   └── ab_only/run_memory_only_inference.py
    ├── src/                                   # Core MARCTTA runtime modules (RGB alignment, anatomy gate, CAM, Source Anchor, FD/QDR)
    ├── third_party/                           # 2D U-Net backbone and SicTTA reference utilities
    ├── checkpoints/seed1/source.pt            # Frozen Source V2 Seed 1 segmentation model
    ├── artifacts/ab_only_rebuild/             # Frozen A/B-only 5-fold HGB CAM evaluator and archived Seed 1 outputs
    ├── configs/                               # Feature schema, HGB training config, source anatomical bounds, release protocol
    ├── manifests/                             # Source A/B lists, 5-fold split, and 1,600-step C/D stream manifest
    ├── audit/                                 # Source-only training and label-isolation audit reports
    └── results/                               # Archived Seed 1 metrics, per-case CSV, predictions, and run logs
```

---

## Installation

Create and activate the Conda environment (tested with Python 3.9.25, PyTorch 2.1.2, and CUDA 12.1):

```bash
git clone https://github.com/JNU-Engineering-project/MARCTTA.git
cd MARCTTA/MARC
conda env create -f environment.yml
conda activate marc-seed1-cd
```

---

## Datasets

Raw medical images and ground-truth masks are **not** redistributed in this repository. Please obtain the public colour fundus datasets directly from their original providers:

| Dataset | Role in Study | Reference | Data access |
| :--- | :--- | :--- | :--- |
| **Drishti-GS** (`Domain1`) | Source A/B training, validation, RGB & anatomy statistics | Sivaswamy et al., *ISBI 2014* | [Dataset website](https://cvit.iiit.ac.in/projects/mip/drishti-gs/mip-dataset2/Home.php) / [DoFE package](https://github.com/emma-sjwang/Dofe) |
| **RIM-ONE-r3** (`Domain2`) | Source A/B training, validation, RGB & anatomy statistics | Fumero et al., *CBMS 2011* | [Official releases (select r3)](https://medimrg.webs.ull.es/) / [r3 ZIP](https://medimrg.webs.ull.es/RIM-ONE-r3.zip) |
| **REFUGE C & D** (`Domain3`, `Domain4`) | Target evaluation groups (via the DoFE preprocessing package) | Orlando et al., *MedIA 2020*; Wang et al., *TMI 2020* | [Challenge](https://refuge.grand-challenge.org/Details/) / [DoFE package](https://github.com/emma-sjwang/Dofe) / [DoFE download](https://drive.google.com/file/d/1p33nsWQaiZMAgsruDoJLyatoq5XAH-TH/view?usp=sharing) |
| **G1020** | Unlabelled external context in stress & revisit streams | Bajwa et al., *IJCNN 2020* | [Original publication](https://doi.org/10.1109/IJCNN48605.2020.9207664) / [Third-party mirror (G1020 folder)](https://www.kaggle.com/datasets/arnavjain1/glaucoma-datasets?select=G1020) |
| **ORIGA** | Unlabelled interval context in PAPILA revisit protocol | Zhang et al., *EMBC 2010* | [Original publication](https://doi.org/10.1109/IEMBS.2010.5626137) / [Third-party archive (ORIGA.rar)](https://zenodo.org/records/10674885) |
| **PAPILA** | Patient-grouped returning source (both eyes, 244 patients) | Kovalyk et al., *Scientific Data 2022* | [Figshare dataset v1](https://doi.org/10.6084/m9.figshare.14798004.v1) |

See [Datasets and access links](DATASETS.md) for release versions, original providers, preprocessing downloads and access conditions. Third-party mirrors are explicitly identified; the original providers' terms apply.

For the packaged Seed 1 C/D runner in `MARC/`, organise the DoFE-preprocessed fundus directory as follows:

```text
/path/to/Fundus-doFE/
├── Domain1/   # Drishti-GS (source RGB reference)
├── Domain2/   # RIM-ONE-r3 (source RGB reference)
├── Domain3/   # REFUGE C (target images & masks for post-inference scoring)
└── Domain4/   # REFUGE D (target images & masks for post-inference scoring)
```

---

## Quick Start (Seed 1 C/D Reproduction)

Run the end-to-end reproduction script from inside `MARC/`. Online inference reads **only** unlabelled target images and writes `inference_receipt.json` and `predictions.npz`; the independent scorer (`scripts/score_memory_only_cd.py`) verifies SHA-256 hashes and label-isolation flags before opening target ground-truth masks.

```bash
cd MARCTTA/MARC
conda activate marc-seed1-cd

export MARC_DATA_ROOT=/path/to/Fundus-doFE
export MARC_GPU=0

bash scripts/run_seed1_cd.sh
```

Outputs are written to timestamped directories under `MARC/results/reproductions/<MARC_RUN_TAG>/` without overwriting existing runs.

> **Evaluation note:** The standalone diagnostic scorer `MARC/scripts/score_memory_only_cd.py` reports 3-class rim/cup channel Dice (`m['ring']`, `m['cup']`) on the 320×320 ROI grid for Seed 1 (`83.17%` rim/cup Macro Dice; see `MARC/results/seed1_memory_only_metrics.json`), whereas the main manuscript tables evaluate complete optic disc (`rim ∪ cup`) and optic cup Dice averaged across three Source V2 seeds (`87.468%` Macro Dice). Full multi-seed and native-coordinate evaluation scripts will be published alongside the final version of the paper.

---

## Audit & Integrity Verification

To verify the integrity of the packaged checkpoints, manifests, and audit logs:

```bash
cd MARCTTA/MARC
sha256sum -c SHA256SUMS
```

Detailed source-only training isolation checks are documented in [`MARC/audit/PACKAGE_AUDIT.md`](MARC/audit/PACKAGE_AUDIT.md) and [`MARC/audit/memory_training_audit.json`](MARC/audit/memory_training_audit.json).

---

## Acknowledgements

This codebase builds upon the open-source implementations and public datasets provided by [SicTTA](https://doi.org/10.1016/j.media.2025.103859), [DoFE](https://doi.org/10.1109/tmi.2020.3015224), and the creators of Drishti-GS, RIM-ONE-r3, REFUGE, G1020, ORIGA, and PAPILA.

---

## Citation

If you find this work or repository useful in your research, please consider citing:

```bibtex
@article{mou2026marctta,
  title   = {{MARCTTA}: Source-Referenced and Consequence-Aware Memory for Continual Fundus Segmentation},
  author  = {Mou, Rui and Zhao, Ruijin and He, Chongwei and Tang, Zhi-Ri},
  journal = {Expert Systems with Applications},
  year    = {2026},
  note    = {Under review}
}
```

---

## Contact

For questions regarding the paper or implementation, please contact the corresponding author:  
**Zhi-Ri Tang** — `tangzhiri@jnu.edu.cn`
