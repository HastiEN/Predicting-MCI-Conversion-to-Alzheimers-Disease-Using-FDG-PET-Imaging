# ADNI FDG-PET MCI-to-AD Pipeline

This repository is the modular version of the V8 and V8.1 experiments. It trains a subject-level 3D CNN to distinguish stable MCI (`0`) from MCI that later converts to AD (`1`) using one FDG-PET scan per subject.

The original V8 and V8.1 scripts are not modified. This pipeline combines them through one explicit option: V8 is `attention=on`; V8.1 is `attention=off`.

## Data used

The default cohort manifest is:

`D:\University\Uni Project\ADNI\1. new try\final_cohort_mci_sc_bl_fdg\dicom_to_nifti_manifest.csv`

The validated cohort contains 615 unique subjects: 388 stable MCI and 227 converter MCI. Every accepted row must have status `SUCCESS`, tracer `18F-FDG`, a binary label, a unique subject identifier, and an existing image.

Two input representations are supported:

| Mode | Tensor per subject | Meaning |
|---|---:|---|
| `whole` | `(1, 96, 160, 160)` | Full standardized FDG-PET volume used by V8/V8.1 |
| `roi` | `(1, 48, 96, 96)` | Fixed common-mean Grad-CAM ROI, identical geometry for every subject |

The NIfTI data are not copied into this repository. Paths are read from the manifest, with a portable fallback to the configured `raw_nifti_dir` using the original file name.

## Folder layout

```text
ADNI_final/
├── main.py
├── README.md
├── requirements.txt
├── configs/
│   ├── whole_attention.json
│   ├── whole_no_attention.json
│   ├── roi_attention.json
│   └── roi_no_attention.json
├── pipeline/
│   ├── config.py
│   ├── data.py
│   ├── data_handler.py
│   ├── cache_builder.py
│   ├── model.py
│   ├── metrics.py
│   ├── training.py
│   ├── workflow.py
│   └── utils.py
├── data/
│   ├── raw/                   # optional portable copy of source data
│   ├── preprocessed/          # derived whole/ROI arrays; excluded from Git
│   └── cache/                 # indexes and signatures; excluded from Git
└── outputs/                   # timestamped runs; excluded from Git
```

## Main run modes

`main.py` is the only required entry point.

| Mode | Action |
|---|---|
| `audit` | Validate all 615 source files and write pass/fail reports |
| `prepare` | Build or verify the selected whole/ROI cache |
| `train` | Build a missing cache automatically, then train all folds |
| `evaluate` | Read and summarize a completed run |
| `all` | Audit, prepare/cache, train, test, and summarize |

Examples:

```powershell
python main.py --mode all --experiment whole_attention
python main.py --mode all --experiment whole_no_attention
python main.py --mode all --experiment roi_attention
python main.py --mode all --experiment roi_no_attention
```

The same choices can be given directly:

```powershell
python main.py --mode train --data whole --attention off
python main.py --mode prepare --data roi --attention on --rebuild-cache
python main.py --mode evaluate --run-dir "D:\path\to\completed_run"
```

`--experiment` supplies a preset. `--data` and `--attention` override that preset. A custom JSON file supplied through `--config` can override any setting in `pipeline/config.py`.

## Preprocessing

The mathematical whole-volume input handling matches V8:

1. Load NIfTI with NiBabel.
2. Read the orientation and reorient to closest canonical RAS orientation.
3. Require a true 3D finite volume.
4. Convert XYZ storage order to the model's DHW order with transpose `(2, 1, 0)`.
5. Resize only when needed, using trilinear interpolation with `align_corners=False`.
6. Keep FDG voxel values as float32. No per-image z-score, max normalization, histogram equalization, smoothing, sharpening, or augmentation is applied.
7. Save the prepared DHW array in a cache; the dataset adds the channel dimension at load time.

The source ADNI scans already report a standardized 160 x 160 x 96 grid at 1.5 mm spacing. The checks remain necessary because silent shape or orientation differences would invalidate a 3D CNN comparison.

## Cache behavior

Prepared arrays are local derived files under `data/preprocessed/whole` or `data/preprocessed/common_mean_roi`. `data/cache/<mode>` contains `cache_index.csv` and `cache_meta.json`. The metadata holds a SHA-256 signature derived from the data mode, preprocessing configuration, subject IDs, and source paths.

`cache_preprocessed_arrays` is enabled, so exact float32 arrays are stored under `data/preprocessed`. On this computer, the `whole` and `common_mean_roi` folders are NTFS junctions backed by `E:\ADNI_final_preprocessed_data`, because drive D did not have enough free space. The project-facing paths remain unchanged. On another computer, ordinary local folders are sufficient; junctions are not required.

`pipeline/data_handler.py` exposes manifest loading, NIfTI handling, integrity checks, the PyTorch dataset, and deterministic fold creation. `pipeline/cache_builder.py` exposes whole-volume caching and common-mean ROI construction. `main.py --mode prepare` is the supported command-line interface for both modules.

### Prepared data currently included

Both model inputs have been fully materialized and validated:

| Cache | Subjects | Class 0 / 1 | Array shape | Type | Size |
|---|---:|---:|---:|---|---:|
| Whole brain | 615 | 388 / 227 | `(96, 160, 160)` | `float32` | 5.63 GiB |
| Common-mean ROI | 615 | 388 / 227 | `(48, 96, 96)` | `float32` | 1.01 GiB |

The complete verification found no missing, malformed, wrong-shape, wrong-type, NaN, or infinite cached arrays. The machine-readable inventory is `data/preprocessed/preprocessing_inventory.json`.

The cache is reused only when its signature matches, all 615 rows are present, and all files exist. It is rebuilt when inputs/configuration change, files are missing, or `--rebuild-cache` is used. On another computer, running `prepare`, `train`, or `all` creates a new cache on that computer after the source paths are configured.

## Common-mean ROI

The ROI mode reads the V8 out-of-fold Grad-CAM mapping and uses each subject's class-1 (converter-evidence) map. It then:

1. Resizes every map to `(96, 160, 160)` if required.
2. Averages all 615 maps voxel by voxel.
3. Normalizes the mean map by its maximum.
4. Thresholds positive values at the configured percentile (default 90th).
5. Applies 3D opening, closing, component filtering, and dilation.
6. Computes one bounding box with a fixed margin.
7. Applies that same binary mask and bounding box to every PET scan.
8. Resizes each crop to `(48, 96, 96)`.

The template, binary mask, geometry, component sizes, and threshold are saved under `data/preprocessed/common_mean_roi/roi_template`.

### Scientific limitation of the historical ROI

The historical common-mean ROI is made from all 615 subjects. Validation and test images therefore contribute to the location of the ROI, even though their labels are not used directly to train the second-stage CNN. This is transductive and must be reported as an exploratory experiment, not an unbiased held-out estimate. A strict confirmatory experiment should derive a separate common mask from training-subject Grad-CAM maps inside every fold.

## Model architecture

Both versions use the same `PETCNN` class.

```text
Input: 1 x D x H x W
Optional multi-center Gaussian depth attention
Conv3D 1 -> 8  + GroupNorm + ReLU + MaxPool(1,2,2) + Dropout3D(0.04)
Conv3D 8 -> 16 + GroupNorm + ReLU + MaxPool(1,2,2) + Dropout3D(0.06)
Conv3D 16 -> 32 + GroupNorm + ReLU + MaxPool(1,2,2) + Dropout3D(0.10)
Conv3D 32 -> 48 + GroupNorm + ReLU
Adaptive average pooling and adaptive maximum pooling
Concatenate -> 96 features
GroupNorm + Dropout(0.20)
Linear 96 -> 32 + ReLU + Dropout(0.10)
Linear 32 -> 2 logits
```

Attention on uses five Gaussian depth profiles and learns only their mixture weights (five parameters). Attention off uses `nn.Identity`, so the convolutional and classifier architecture remains unchanged. Expected trainable counts are 62,543 with attention and 62,538 without attention.

For whole volumes the attention centers are `[16, 32, 48, 64, 80]` with sigma 15. For 48-slice ROI inputs they are scaled to `[8, 16, 24, 32, 40]` with sigma 8.

## Splitting and reproducibility

The default split follows V8:

- one seed (`42`) is used for Python, NumPy, PyTorch, CUDA, fold generation, validation splitting, and model initialization;
- five stratified outer folds are created from all 615 subjects;
- in each outer fold, 20% is test data;
- 20% of the remaining 80% becomes validation data;
- approximate composition per fold is 64% training, 16% validation, and 20% test;
- every subject appears in an outer test set exactly once;
- the seed does not change between folds.

Deterministic cuDNN is enabled, cuDNN benchmarking is disabled, and deterministic algorithms are requested with warnings rather than hard failure.

## Training and model selection

Training uses weighted cross-entropy, AdamW, gradient clipping, and cosine learning-rate decay. Class weights are computed only from each fold's training data. Defaults are batch size 2, learning rate `1e-4`, weight decay `3e-4`, 85 epochs, gradient clip 2, and patience 18.

The validation threshold is selected by maximum Youden index using validation probabilities only. Test data never select the threshold. The checkpoint score combines validation AUROC, balanced accuracy, loss, and the sensitivity-specificity gap:

```text
score = 0.70 * AUROC
      + 0.30 * balanced_accuracy
      - 0.05 * loss
      - 0.10 * abs(sensitivity - specificity)
```

Epochs before 12 cannot become the best checkpoint. Early stopping starts at epoch 20.

## Metrics

Each epoch records loss, AUROC, PR-AUC, accuracy, balanced accuracy, sensitivity/recall, specificity, precision/PPV, NPV, positive-class F1, Brier score, 10-bin Expected Calibration Error, confusion matrix, gradient norms, threshold, learning rate, selection score, and epoch duration.

The confusion matrix is always:

```text
[[TN, FP],
 [FN, TP]]
```

## Outputs

Each run receives a timestamped folder such as:

```text
outputs/whole_attention_2026-10-03_12-30-00/
├── config.json
├── environment.json
├── run_status.json
├── run.log
├── subjects.csv
├── split_verification.csv
├── fold_results.csv
├── train_validation_test_results.csv
├── kfold_metrics_summary.csv
├── source/                    # exact code and config snapshot
├── fold_1/
│   ├── config.json
│   ├── fold_status.json
│   ├── train.csv
│   ├── validation.csv
│   ├── test.csv
│   ├── metrics_per_epoch.json
│   ├── metrics_per_epoch.csv
│   ├── checkpoints/epoch_001.pt ...
│   ├── best_model.pt
│   ├── last_model.pt          # full resumable state
│   ├── best_validation_predictions.csv
│   ├── train_predictions.csv
│   ├── validation_predictions.csv
│   ├── test_predictions.csv
│   ├── split_metrics.csv
│   ├── threshold_search_validation.csv
│   ├── final_results.json
│   ├── final_results.csv
│   ├── training_loss_curve.png
│   ├── training_accuracy_curve.png
│   ├── training_auc_curve.png
│   ├── training_f1_curve.png
│   └── confusion_matrix_best_validation.png
├── fold_2/ ... fold_5/
└── kfold_results.json
```

Previous runs are never overwritten.

Every epoch checkpoint contains the model, optimizer, learning-rate scheduler,
best-score state, early-stopping counter, metric history, split/config hashes,
and Python/NumPy/PyTorch random-number-generator states. Checkpoints are written
atomically so an interruption cannot leave a partial `last_model.pt`.

## Installation

From the project root:

```powershell
python -m pip install -r requirements.txt
python main.py --help
python main.py --mode audit --experiment whole_attention
```

`requirements-lock.txt` records the exact package versions used for the
portable-package and resume validation. The unpinned `requirements.txt` remains
the simpler installer; use the lock file when reproducing the validated software
environment and install the matching PyTorch CUDA wheel when applicable.

### Resume an interrupted run

Resume from the same timestamped run directory. The saved `config.json` is
loaded automatically; architecture or training overrides are rejected during
resume so the experiment cannot silently change.

```powershell
python main.py --mode train --resume-run-dir "outputs\whole_attention_YYYY-MM-DD_HH-MM-SS"
```

Completed folds are skipped. An incomplete fold resumes at the epoch after its
latest valid `last_model.pt`. Use the per-epoch files under `checkpoints/` if a
specific earlier recovery point is needed; copy the chosen file to
`last_model.pt` before issuing the resume command.

CUDA is selected automatically when PyTorch reports it available. Otherwise training runs on CPU and will be substantially slower.

## Moving to another computer

The portable package includes the cohort manifest and Grad-CAM mapping under
`data/metadata`, plus 615 whole-volume and 615 common-mean ROI NPY arrays under
`data/preprocessed`. Cache indexes are remapped to the current project location
using `PTID`, so historical absolute paths do not need to exist on another PC.

Use `--rebuild-cache` only when intentionally regenerating preprocessing from
source NIfTI files. Rebuilding requires valid `paths.raw_nifti_dir` and, for ROI
mode, valid Grad-CAM source paths. Without that flag, the pipeline validates and
uses the packaged arrays by subject ID, label, shape, and dtype.

## Recommended reporting

Report whole-attention and whole-no-attention as the primary V8/V8.1 comparison. Report common-mean ROI experiments separately and include the transductive-template limitation. Use fold mean and standard deviation, all fold-level values, and the predeclared model-selection rule; do not choose a method from its held-out test performance.
