# PharynFuseFormer

A PyTorch research implementation of the three-stream throat-photograph classifier described by Md Anwar Hossain and colleagues in *Discover Computing* (2026). The output is an image-level score for the Pharyngitis class. Repository maintainer and intended GitHub owner: Md Anwar Hossain (`anwarcse7`). See the citation file for the full author list. [Published article](https://doi.org/10.1007/s10791-026-10220-y)

[![CPU verification](https://github.com/anwarcse7/PharynFuseFormer/actions/workflows/ci.yml/badge.svg)](https://github.com/anwarcse7/PharynFuseFormer/actions/workflows/ci.yml)

> **Status:** the software is tested on synthetic data. No model has been trained on the real images here, and the published metrics have not been reproduced. The public dataset contains repeated photographs, including one shared by its `train` and `test` folders. Read [verification and reproduction status](docs/REPRODUCTION_STATUS.md) before training.

## What can be reproduced

The model, comparisons, transforms, grouping logic and metrics are inspectable. A new run can establish its own results. Exact replication of the authors’ split and weights requires the original curated manifest, fold assignments, initialization and checkpoints. The article reports 98.73% mean CV accuracy. Its separate 33-image test set is a different analysis. This software is for research and has no established clinical operating threshold.

| Decision | Implementation |
|---|---|
| Cohort | Table 1 reports 134 positive and 195 negative development images, plus 13 positive and 20 negative held-out images. Sections 3.1/3.5 describe 339 original images, 511 after augmentation and approximately 409/102 per fold. Version 1 of the public download matches the Table 1 counts ([details](docs/REPRODUCTION_STATUS.md#dataset-check)). Inventory the download, link repeated photographs, and preserve documented source assignments where they respect those links. Use the observed cohort with its own name if the author-curated manifest is unavailable. |
| Observation and grouping | Each row represents one verified original image. Group connected patient and source IDs across all partitions. Audit exact decoded-pixel duplicates and review perceptual-hash candidates before fitting. Missing patient IDs limit any claims about patient independence. |
| Multi-scale stream | Parallel 3, 5 and 7 kernels, 32 channels each. Align, concatenate, normalize, use 7-by-7 four-head attention, add the residual and apply a ratio-4 channel gate. Stride 4 and GELU after scale convolutions are reconstruction choices. |
| Separable stream | Table 2 default uses two double-separable blocks, widths 32 and 64, channel LayerNorm, eight-group GroupNorm, GELU and ratio-8 SE. The prose alternative uses 32, 64 and 96 channels. Select it with `--depth 3`. The placement of SE, strides and group count are reconstruction choices. |
| Transformer stream | A stride-4 patch projection feeds two 96-channel local-attention refinement blocks with four heads, window 7, ratio-4 pointwise/depthwise mixing, dropout and stochastic depth of 0.10. The patch projection is a reconstruction choice. |
| Fusion and loss | Concatenate streams, global average pool, 128-unit hidden layer, GELU, dropout 0.30, one logit. Train with BCE-with-logits and apply sigmoid once at prediction time. The fixed research threshold is 0.5. A 224-pixel input gives a 56×56 fused map with 256 channels by default. The paper’s illustration mentions 128 maps. Our visualization records its actual layer and channel count. |
| Fine-tuning | Full-network optimization. Proposed-model initialization is random. Baselines default to random initialization for offline runs. Optional explicit torchvision ImageNet weights are available for a separately labelled baseline comparison. No original proposed-model transfer checkpoint was supplied. |
| Other choices | Swin-T is the selected Swin size. The dual baseline concatenates pooled ResNet50 and MobileNetV2 features. SGD uses zero momentum, baseline AdamW uses weight decay 0.0001 and baseline schedules are constant. Last scheduled epoch supplies the checkpoint. These are explicit reconstruction choices. |

## Install and run the tests

Use Python 3.10 in a fresh virtual environment. The following pair reproduces the paper's torch and torchvision versions. Use this historical environment for controlled replication with locally produced weights. For CUDA 12.1 use the official cu121 wheel index in place of the CPU index. Record the actual package and driver versions with every run. [Official PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/)

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -v -s tests
```

Tests generate seeded noise images locally. The command-level integration test uses 2 development folds, 1 epoch, batch size 2 and 28-pixel inputs. These settings only exercise the pipeline. CI also checks forward passes at 224 pixels, gradients for ablations and aggregate coverage with an 80% threshold.

## Acquire and audit data

Obtain the exact dataset named in the paper. Read its current version, layout and access terms. For a browser download, keep the version, archive checksum and extraction root in a private receipt. Alternatively use the following commands after assigning the version number shown on Kaggle to `DATASET_VERSION`. Keep Kaggle credentials in the usual local credential manager. [Kaggle dataset](https://www.kaggle.com/datasets/bebeaa/pharyngitis-images-dataset) · [KaggleHub](https://github.com/Kaggle/kagglehub)

```bash
python -m pip install kagglehub
python download_data.py --version "${DATASET_VERSION:?set dataset version}" --receipt private/download.json
```

Set `DATA_ROOT` to the image root. The printed path from the download helper is one candidate. Inspect the actual folder tree and metadata first. If an original split or fold file exists, import it in the schema below. For a simple class-folder release, set `NEGATIVE_FOLDER` and `POSITIVE_FOLDER` to the verified relative class directories. In version 1 the `test` folder is flat, so add its rows by hand as described in [the dataset check](docs/REPRODUCTION_STATUS.md#dataset-check). For a release with class folders inside each split, inventory each split separately, merge its rows locally with the source split preserved, and reconcile repeated IDs. Inventory assigns provisional IDs from paths, so build a consistent cross-split identity map before using independently generated inventories.

```bash
python dataset.py inventory --root "$DATA_ROOT" --negative "$NEGATIVE_FOLDER" --positive "$POSITIVE_FOLDER" --out private/inventory.csv
```

Create `private/originals.csv` from reviewed metadata. Inventory deliberately marks every candidate `unreviewed`. Set `kind=original` only for originals whose provenance you verified. Remove stored augmentations from the evaluation cohort. Preserve the reconciliation/exclusion log privately. If identities are unavailable, document this and use `--allow-image-level` on the plan and each experiment command. Record the number of missing patient IDs and review near-duplicates locally. Visual similarity is a review signal, and a small hash distance alone cannot establish identity.

| Column | Meaning |
|---|---|
| image_id | Unique opaque image identifier |
| path | Image path relative to the private data root |
| label | 0 for Healthy/Non-Pharyngitis, 1 for Pharyngitis |
| source_id | Stable acquisition/original family identifier, linked across related views or encodings |
| patient_id | Opaque patient key when documented. Leave blank when unknown |
| kind | `original` after provenance review |
| split | Optional complete source assignment on every row, `dev` or `test` |
| fold | Optional complete author fold on every row, development `0..4` or test `-1` |

```bash
python dataset.py plan --root "$DATA_ROOT" --manifest private/originals.csv --out private/plan.csv --test-count 33 --folds 5 --seed 42
```

With supplied assignments the planner preserves them and validates group boundaries and both-class representation. Otherwise it creates a new split. The requested holdout count is a target for grouped sampling. Inspect observed counts by class and split plus near-duplicate pairs in `private/plan.audit.json`. Resolve uncertain provenance before training, using a new plan path after corrections. Exact file hashes in the plan are checked against the data at every stage. The planner never expands the cohort to meet a target count.

## Train and evaluate

Run from the repository root, using Bash. Choose CPU or CUDA explicitly. Add `--allow-image-level` to the shared options only when the data audit documents missing patient IDs.

```bash
set -euo pipefail
common=(--root "$DATA_ROOT" --plan private/plan.csv --device cuda)
for model in pharyn swin_t convnext_tiny resnet50_mobile resnet50
do
  python experiment.py cv "${common[@]}" --model "$model" --out "runs/$model"
done
python reports.py --plan private/plan.csv --runs runs/pharyn runs/swin_t runs/convnext_tiny runs/resnet50_mobile runs/resnet50 --out runs/comparison.json
for variant in no_vit no_texture no_multiscale no_gate no_attention no_se
do
  python experiment.py cv "${common[@]}" --model pharyn --variant "$variant" --out "runs/$variant"
done
python experiment.py refit "${common[@]}" --model pharyn --cv-run runs/pharyn --out runs/final
python experiment.py test "${common[@]}" --run runs/final
```

The proposed model uses AdamW, learning rate 0.0035, weight decay 0.0001, batch size 16, 100 epochs, five-epoch warmup, cosine decay and gradient clipping at 1.0. CUDA enables AMP. Swin-T and ConvNeXt-Tiny use AdamW, batch size 32 and learning rates 0.001 and 0.0001. The two ResNet-based baselines use SGD, batch size 16 and learning rate 0.0001. Seed 42 and the frozen split are shared. Each fold starts with newly initialized parameters. CPU is supported for verification.

Only training samples get randomized augmentation. Deterministic preprocessing uses luminance CLAHE (clip 2, 8×8 grid), bilateral denoising (5, 25, 25), bilinear resize and ImageNet normalization. The reconstruction applies augmentation with probability 0.75 for positives and 0.25 for negatives. Transforms include horizontal flip, ±8° rotation, 0.95–1.05 zoom, brightness jitter and Gaussian noise with SD 0.01 on [0,1] tensors. The paper leaves these parameter values open.

Freeze the architecture, threshold, training budget and refit configuration using development results. Each new run requires a fresh output directory. Failed runs leave their partial outputs for inspection. Retry into another empty directory. A refit consumes all development images and verifies the matching CV configuration. Its held-out command scores only test rows and refuses an existing test output. Use the final test set once for the prespecified analysis.

## Outputs and interpretation

| Artifact | How to interpret it |
|---|---|
| `config.json`, `fold-N/history.csv`, `weights.pt` | Training settings, dataset-plan digest, environment, epoch history and model state |
| `predictions.csv` in the CV directory | One out-of-fold probability per development image |
| `metrics.json` in the CV directory | Per-fold metrics, unweighted mean and sample SD of fold accuracies, and separately pooled out-of-fold metrics |
| `final/heldout/predictions.csv`, `metrics.json` | Final held-out scores, confusion counts, accuracy, sensitivity, specificity, precision, F1, AUROC and average precision. Scalar rates use the 0–1 scale. Confusion counts are TN, FP, FN, TP |
| `comparison.json` | Percentage-point accuracy differences, approximate Welch intervals and tests, Holm adjustment across four baselines, pooled-SD Cohen’s d. Shared folds and overlapping training partitions induce dependence. Interpret this replication of the article’s comparison descriptively |
| `roc_confusion.png`, `gradcam_overlay.png` | ROC and confusion plot from the corresponding saved predictions, or class-specific qualitative explanation from the final checkpoint |

```bash
python curves.py runs/pharyn/fold-0/history.csv runs/pharyn/fold-0/curves.png
python inspect_image.py --run runs/final --image "$IMAGE_PATH" --out private/prediction
python inspect_image.py --run runs/final --image "$IMAGE_PATH" --out private/explanation --explain --target 1
```

The explanation command saves a class-specific Grad-CAM overlay, averaged-activation overlay and all final fused-channel activations. Treat overlays and local predictions as restricted data. Upload only reviewed code, documentation, tests and aggregate results approved for public release.
