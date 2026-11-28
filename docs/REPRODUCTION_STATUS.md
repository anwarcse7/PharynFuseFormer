# Verification and reproduction status

Three separate questions, with separate answers.

| Question | Status |
|---|---|
| Does the software run and pass its tests? | Yes, verified on synthetic fixtures |
| Have models been trained on the real images? | **No. Pending** |
| Have the published metrics been reproduced? | **No. Not attempted** |

Numbers quoted from the article, such as the 98.73% mean cross-validation accuracy, are the values reported by its authors. No run from this repository has produced them.

## Software verification

Local environment: Windows 11, CPU only, Python 3.10, torch 2.2.2, torchvision 0.17.2, numpy 1.26.4, scikit-learn 1.4.2, opencv-python-headless 4.9.0.80, scipy 1.12.0, Pillow 10.3.0, matplotlib 3.8.4. CUDA, mixed precision and the GPU workstation described in the article were not exercised. The CI workflow repeats the suite on Ubuntu 22.04.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -v -s tests
```

Result: 17 tests, 17 passed. Line coverage with CLI subprocesses included: 91% (`download_data.py` has no test because it needs the network).

A separate run of the public commands used 16 generated noise images, 224-pixel inputs, 2 folds, 2 epochs and batch size 4: plan, cross-validation, refit, held-out scoring and Grad-CAM for both classes. Accuracy, ROC AUC, confusion counts and the fold mean and sample SD were recomputed from the saved predictions and matched. A second held-out scoring attempt was refused. Grad-CAM maps were not blank, and the fused representation was 256 x 56 x 56. Scores on noise images carry no scientific meaning.

### Parameter counts (this reconstruction, binary head)

| Model | Parameters |
|---|---|
| PharynFuseFormer, depth 2 | 330,179 |
| PharynFuseFormer, depth 3 | 354,287 |
| Swin-T | 27,520,123 |
| ConvNeXt-Tiny | 27,820,897 |
| ResNet50 + MobileNetV2 | 25,735,233 |
| ResNet50 | 23,510,081 |

These are counts for the code in this repository. No original model definition was available to compare them with.

### Fixes made during verification

1. `contrast` guarded the undefined Welch case with `variance == 0`. Identical floating-point fold accuracies can have a variance near 1e-30, which produced p-values near 1e-66 and Cohen's d near 1e16. It now checks the range of the raw values. A regression test failed before the fix and passes after it.
2. `comparison.json` did not record which models used ImageNet weights. It now has an `imagenet_pretrained` field. The new assertion failed before the change and passes after it.
3. One test required an adjusted p-value for every comparison, including an undefined one. It now checks the defined and undefined cases and the Holm step-down values.
4. `coverage report` failed on an OpenCV loader file that is not part of the project. The coverage configuration omits it.

## Dataset check

Source: [Kaggle, `bebeaa/pharyngitis-images-dataset`](https://www.kaggle.com/datasets/bebeaa/pharyngitis-images-dataset), version 1, listed licence MIT. Archive SHA-256 `d11036e2dc7c08b955494a85d7fcb4d65a96a0d0f44b13555c32e283b26c4fb6`. No images or file manifests are redistributed here.

| Distributed folder | Pharyngitis | Non-pharyngitis | Total |
|---|---|---|---|
| `train` | 134 | 195 | 329 |
| `test` (labels taken from file names) | 13 | 20 | 33 |
| Total | 147 | 215 | 362 |

These counts match Table 1 of the article. Sections 3.1 and 3.5 describe a different composition (339 originals expanded to 511).

All 362 files decoded. There were no byte-identical or decoded-pixel-identical duplicates.

**Repeated photographs are present.** A difference-hash screen (distance 4 or less) returned 18 candidate pairs. On visual review, each pair showed the same photograph with a different crop or scale. They form 16 families covering 34 files (15 pairs and one family of four). **One family spans the distributed `train` and `test` folders**, so using those folders as they are places a copy of a test photograph in the training data. The screen is a lower bound: crops, flips or stronger edits can escape it. This check says nothing about how the article's authors curated their own copy.

What to do before training:

1. Run the near-duplicate screen and review the candidates yourself.
2. Give all files in a family the same `source_id`.
3. With linked families, the planner rejects the distributed split because a family crosses partitions. This was confirmed on the real files. Remove the `split` column to create a new grouped split, and report it as a new split, not as the article's holdout. In the software check, this produced a 33-image holdout (13 pharyngitis, 20 non-pharyngitis) with no family crossing partitions.

That check used a provisional manifest only to exercise the planner. Image provenance has not been verified, no patient identifiers were found in the files or folder structure, and no training plan has been frozen.

The distributed `test` folder is flat, so `dataset.py inventory` (which expects one folder per class) covers only `train`. Add the test rows to the manifest yourself, taking labels from the `no_pharyngitis` and `pharyngitis` file-name prefixes and keeping IDs consistent across both folders.

## What is still missing for reproduction

- The authors' curated manifest, exclusions, source or patient identities and fold assignments
- Original checkpoints and the initialization or pretrained weights used
- The Swin variant and the fusion point of the dual-backbone baseline
- Denoiser settings, augmentation ranges and probabilities
- A choice between the two-block (Table 2) and three-block (Section 3.4.6) texture branch
- A GPU run of the full schedule: five models and six ablations, five folds, 100 epochs each

## Dependency advisories

`pip-audit` on the pinned versions (checked 28 November 2026) reports published advisories for `torch==2.2.2` and `Pillow==10.3.0`. The pins are kept to match the software stack in the article. Use this environment only for controlled research: load only checkpoints you produced yourself, decode only images from sources you trust, and do not expose it as a service. Moving to patched releases changes the replication environment and should be recorded.

## Licence

No software licence has been chosen yet, so this repository does not grant reuse rights. The article licence and the dataset licence do not license this code.
