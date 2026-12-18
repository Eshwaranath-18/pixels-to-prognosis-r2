# Pixels to Prognosis, Round 2: Glioma Segmentation

3D brain-tumour segmentation (whole tumour, tumour core, enhancing tumour) from four MRI modalities
(T1n, T1c, T2w, T2-FLAIR). A SegResNet (4.7 M parameters), trained from scratch on the competition data only,
within the 9 T4 GPU-hour budget (final run: 1.5 GPU-hours on one T4).

## Files
| File | Purpose |
|---|---|
| `common.py` | file discovery, preprocessing, region masks, Dice and HD95 metrics |
| `prep.py` | preprocesses every labelled training case once and caches it as `.npy` |
| `train.py` | trains the model (time-budgeted, resumable, logs to CSV) |
| `infer.py` | `tune`: picks post-processing settings on the validation split. `predict`: writes `<case_id>.nii.gz` masks and `predictions.zip` |

## Environment
Python 3.10+ (tested on 3.13), a CUDA GPU (tested on a Kaggle T4), and:

```
pip install torch monai nibabel scipy numpy
```

## Data layout expected
The competition folder with `train/R2-xxxx/` (four scans plus `_seg`), `test_inputs/R2-xxxx/` and `test_case_ids.csv`.
Files are found by their suffix: `_t1n`, `_t1c`, `_t2w`, `_t2f`, `_seg`; `.nii` and `.nii.gz` both work.
Cases with an empty or unreadable file are skipped during training (they are listed in `skipped.json`).
At inference, an unreadable test case gets an all-background mask so the zip stays complete.

## Run inference on a folder of cases
```
python infer.py predict \
    --test_dir <folder containing test_inputs/> \
    --ids <test_case_ids.csv> \
    --run <folder with final.pt and postproc.json> \
    --out predictions
```
This writes `predictions/<case_id>.nii.gz` (240 x 240 x 155, labels 0 to 3, original affine) and `predictions.zip`,
then re-opens every mask to check shape and labels.
The weights are `final.pt`; the post-processing settings are in `postproc.json` (if missing, defaults are used).

## Reproduce the training run
```
python prep.py <competition_folder>/train prep_out --workers 8
python train.py --prep prep_out --out run --budget_hours 1.5 --session_hours 1.5   # seed 42, patch 128, batch 2
python infer.py tune --prep prep_out --run run
python infer.py predict --test_dir <competition_folder> --ids <test_case_ids.csv> --run run --out predictions
```
`train.py` stores the seed and all hyper-parameters in `config.json`, per-epoch logs in `train_log.csv`
and session start/end times and GPU type in `sessions.csv`. The train/validation split (85 / 15, seed 42) is saved in `split.json`.

## Method in brief
- **Preprocessing:** crop to the brain bounding box; per modality, clip to the 0.5 to 99.5 percentile of brain voxels and z-score on brain voxels only.
- **Model:** MONAI SegResNet (init_filters 16, default group normalisation, dropout 0.2), 3 sigmoid outputs for TC, WT, ET (region-based, not 4-class softmax).
- **Loss:** squared Dice + binary cross-entropy. **Optimiser:** AdamW, lr 3e-4, weight decay 1e-5, cosine decay over wall-clock time, mixed precision.
- **Sampling:** random 128^3 patches, 40% centred on enhancing tumour, 30% on any tumour, 30% random.
- **Augmentation (on GPU):** flips, in-plane axis swap, intensity scale and shift, Gaussian noise, random modality dropout (4%).
- **Inference:** sliding window (128^3, overlap 0.5, Gaussian weighting), flip test-time augmentation.
- **Post-processing:** enforce ET inside TC inside WT; remove whole-tumour islands smaller than `comp_min` voxels; relabel ET with fewer than `et_min` voxels as necrotic core. Both values are chosen on the validation split.

## Rules compliance
Trained only on the provided training data; all weights randomly initialised; no pretrained models, no external data, no distillation, no pseudo-labelling; test inputs are used only for inference.
