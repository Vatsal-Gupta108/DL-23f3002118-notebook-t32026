# SurfaceGuard AI — Steel Surface Defect Segmentation

**Course:** Introduction to Deep Learning and Generative AI (BSDA2001P), IIT Madras BS, T3 2026  
**Name:** Vatsal Gupta | **Roll Number:** 23F3002118  
**W&B Project:** `23f3002118-t32026` | **Kaggle Notebook:** `dl-23f3002118-notebook-t3-2026`  
**Final Report:** [View Project Report](reports/SurfaceGuard-AI-Report-23F3002118%20.pdf)

---

## Problem

Data: Kaggle competition *SurfaceGuard AI: Industrial Surface Anomaly Segmentation*.

There are 11,393 labelled and 3,000 test grayscale steel images (128 × 800). For each image and each of 4 defect classes (`defect_a` through `defect_d`), the task is to predict a segmentation mask stored as 1-based, column-major run-length encoding (RLE).

One pixel can belong to several classes, making this a **multi-label semantic segmentation** problem with 4 sigmoid outputs.

**Evaluation Metric:**

\[
0.70 \times \text{ForegroundDice}
+ 0.20 \times \text{FalsePositiveScore}
+ 0.10 \times \text{EmptyAccuracy}
\]

The implementation evaluates this as:

\[
0.7 \times \text{mean Dice}
+ 0.3 \times (1 - \text{false positive rate})
\]

Predicting nothing scores 0.30.

**Dataset observations:**
- 48.4% of images are clean.
- 84.2% of image × class pairs are empty.
- `defect_c` is the most common class (36.0% of images).
- `defect_b` is rare (2.7%, 313 images).

## Results

| # | Model | Type | Validation Score | Mean Dice | False Positive Rate |
|---|---|---|---:|---:|---:|
| 1 | My U-Net | Built from scratch | 0.5814 | 0.449 | 11.0% |
| 2 | U-Net + EfficientNet-B3, 2× input | Pretrained (ImageNet) | 0.7105 | — | — |
| 3 | FPN + EfficientNet-B3, 2× input | Pretrained (ImageNet) | 0.7202 | 0.615 | 3.4% |
| 4 | **DefectNet, 3-fold ensemble + flip TTA + tuned post-processing** | **Final model** | **0.7473** | **0.658** | **4.5%** |

- Models 1–3 were compared on the same fixed 80/20 split (9,114 training / 2,279 validation images) for 20 epochs each.
- Model 2 comes from the Milestone 3 comparison and is not part of the final report.
- The score for Model 4 is out-of-fold on 6,837 images (folds 0–2). Post-processing was tuned on the same predictions, so the score is slightly optimistic.
- Single-fold DefectNet scores: 0.7337 / 0.7367 / 0.7359 (see [`models/README.md`](models/README.md)).

**Best Kaggle leaderboard score:** 0.72654

## Methodology

### Input Processing
- The grayscale channel is repeated 3 times and normalized using ImageNet statistics.
- Input images are upsampled 2× to 256 × 1600 for the pretrained encoder.
- Model output is resized back to 128 × 800.

### Model Architecture
- **DefectNet:** U-Net with an ImageNet-pretrained EfficientNet-B3 encoder.
- Includes a classification head with dropout 0.2 to predict whether each defect class is present.

### Loss Function
- Mask loss: 0.5 × BCE + 0.5 × Dice.
- Presence classification loss: 0.2 × BCE.

### Training
- Optimizer: AdamW (weight decay 1e-4).
- Learning rate scheduler: OneCycleLR, peaking at 2e-4.
- Mixed precision training (AMP).
- Gradient clipping at 5.0.
- 22 epochs.

### Handling Class Imbalance
`WeightedRandomSampler` with weight:

`1 + 1·a + 3·b + 0.5·d`

### Data Augmentation
- Horizontal and vertical flips.
- Brightness adjustment between 0.8 and 1.2.

### Validation
- Stratified 5-fold split based on each image's class combination.
- Folds 0–2