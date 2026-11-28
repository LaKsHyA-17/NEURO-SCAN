# Neuro Scan: Brain MRI Tumor Classification

Deep learning project that classifies 2D brain MRI slices into four classes:
**glioma, meningioma, no tumor, pituitary tumor**.

> **Disclaimer:** Neuro Scan is an educational research project. It is not a
> clinically validated system and must not be used for diagnosis or any medical decision.

## Highlights

- Audited the dataset for duplicates before trusting any accuracy number.
- Built a leakage-resistant train/validation/test split.
- Compared a custom CNN against a fine-tuned ResNet18 on the same clean split.
- Analysed errors and added Grad-CAM visualisations.
- Streamlit app for upload, prediction, probabilities and Grad-CAM overlay.

## Dataset

Public 4-class brain MRI dataset, 7,200 images, balanced (1,800 per class in the original
Training/Testing folders: 5,600 train, 1,600 test). Image sizes differ (512x512 and 225x225),
and all images are resized to 224x224. No corrupted files were found.

### Data quality audit

| Finding | Result |
|---|---|
| Near-duplicate pairs (pHash, Hamming distance <= 5) | 5,893 |
| Similarity groups | 1,103 |
| Candidate Training-Testing pairs | 2,027 |
| Pixel-identical Training-Testing pairs | 121 |

The near-duplicate pairs are candidates found by perceptual hashing. Only the pixel-identical
pairs are confirmed copies.

### Leakage-resistant split (`data/processed/leakage_resistant_v1`)

| Split | Images |
|---|---|
| Train | 5,137 |
| Validation | 1,028 |
| Test | 1,027 |

Similar images were grouped and each group was kept inside a single split
(`Notebook/build_clean_split.py`).

- **TODO (fill in):** similarity threshold used for grouping: `___`
- **TODO (fill in):** number of groups and number of images excluded (see `manifest.csv` and
  the excluded-images CSV in the split folder): `___`

The groups are image-similarity groups, not patient groups. The dataset has no patient IDs,
so patient-level independence cannot be guaranteed.

## Results (clean test set, 1,027 images)

| Model | Test accuracy | Macro F1 |
|---|---|---|
| Custom CNN (`BrainTumorCNN`) | 90.65% | 0.907 |
| ResNet18 (fine-tuned) | **96.69%** | **0.967** |

Per-class recall:

| Class | Custom CNN | ResNet18 |
|---|---|---|
| Glioma | 86.8% | 96.1% |
| Meningioma | 87.5% | 93.0% |
| No Tumor | 91.4% | 98.8% |
| Pituitary | 96.9% | 98.8% |

ResNet18 confusion matrix (rows = true class, columns = predicted; glioma, meningioma,
no tumor, pituitary):

```
[[247   8   2   0]
 [ 11 238   3   4]
 [  0   1 254   2]
 [  1   1   1 254]]
```

An earlier baseline trained on the original split reached 86.25% on the original test set.
That number is **not** directly comparable, because the test sets differ and the original
split contained cross-split duplicates.

### Error analysis (ResNet18)

- 34 of 1,027 test images were misclassified.
- 19 of the 34 errors were glioma/meningioma swaps.
- 6 tumor images were predicted as No Tumor.
- Mean confidence was 0.984 when correct and 0.806 when wrong, but 16 errors had confidence >= 0.90.

Grad-CAM maps are coarse (7x7 feature map upsampled) and are broad rather than tightly
centred on lesions. They are a visual aid, not evidence that the model reasons like a clinician.

## Project structure

```
Neuro Scan/
  data/raw/                      original dataset (Training/Testing)
  data/processed/leakage_resistant_v1/   train / validation / test + manifest
  Notebook/                      training, audit, evaluation and analysis scripts
    build_clean_split.py         leakage-resistant split
    train_model_clean.py         custom CNN on the clean split
    train_resnet18_clean.py      ResNet18 transfer learning
    error_gallery_resnet18.py    misclassified-image gallery
    gradcam_resnet18.py          Grad-CAM figures
  models/resnet18_clean.pth      trained ResNet18 weights
  results/                       metrics, confusion matrices, figures
  neuro_scan_app.py              Streamlit app
  requirements.txt
```

## Setup

Python 3.12 with a virtual environment.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Train ResNet18 on the clean split:

```
python Notebook\train_resnet18_clean.py
```

Run the app (from the project root, using the terminal, not the editor run button):

```
streamlit run neuro_scan_app.py
```

## Limitations

- Image-similarity groups are not patient groups, so test results may still be somewhat optimistic.
- Single training run per model, no cross-validation or confidence intervals.
- 2D slices only; no external validation on other scanners or hospitals.
- The model may use acquisition differences (imaging plane, sequence) that correlate with class.
- Confidence values are not calibrated, and the app cannot tell whether an image is a valid brain MRI.
- The test set was used for final evaluation of both models only.

## Future work

- Patient-level splitting if patient metadata becomes available.
- Higher-resolution Grad-CAM, other architectures, calibration, external validation.