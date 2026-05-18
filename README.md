# NSD-ACL

**Method name:** NSD-ACL  **Full name:** Node Smoothing Deviation guided Asymmetric Contrastive Learning  **Task:** Unsupervised Graph Anomaly Detection

## Overview

NSD-ACL addresses the fact that structural priors can be unreliable in unsupervised graph anomaly detection.
Instead of directly using Node Smoothing Deviation (NSD) as anomaly supervision, we treat NSD as a *soft structural prior*.
A learnable prior-guided augmentor calibrates the influence of this prior to construct:

- a **normal view** (structurally stable / low-NSD nodes emphasized)
- an **abnormal view** (structurally atypical / high-NSD nodes preserved or amplified)

We then apply **asymmetric contrastive learning**:

1. **Node Smoothing Deviation as a soft structural prior**
2. **Learnable prior-guided augmentor**
3. **Normal / abnormal dual-view construction**
4. **Asymmetric contrastive learning**
   - low-NSD nodes: cross-view consistency alignment
   - high-NSD nodes: cross-view difference preservation/enhancement
5. **Anomaly score head** producing per-node anomaly scores

## Installation

This repository is Python-based.

```bash
pip install -r requirements.txt
```

## Dataset Preparation

- Put datasets under `./datasets/`.
- Example structure:
  - `./datasets/tfinance/`
  - `./datasets/Tsocial/`

Some datasets in this repo are already provided under `./datasets/`.

## Training

Main entry (paper method):

```bash
python train_nsd_acl.py --device cuda:0 --dataset tfinance --param local:tfinance.json --drop_scheme nsd
```

Notes:
- `--drop_scheme nsd` is an alias of `--drop_scheme isp` kept for backward compatibility.
- `--nsd_hop/--nsd_use_hop` are available (and `--isp_hop/--isp_use_hop` are accepted as aliases).

## Evaluation

`train_nsd_acl.py` reports (Val) AUC/AP/F1 during training and runs final test evaluation using the best validation threshold.
The output files are saved under:

- `./runs/nsd_acl/<DATASET>/`

## Reproducibility

All random seeds and hyperparameters are kept in configs.
In particular, `fixed_seeds` and all hyperparameters used by the training scripts are preserved.

## Utilities

- Plot NSD vs. label alignment:

```bash
python plot_nsd_label_alignment.py --dataset tfinance --device cuda:0 --data_root ./datasets
```
