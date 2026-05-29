# 1st Krones Vision AI Challenge

Binary image classification solution for the [1st Krones Vision AI Challenge](https://www.kaggle.com/competitions/1st-krones-vision-ai-challenge) on Kaggle -- classifying returnable glass bottles as **Reusable (0)** or **Not Reusable (1)** based on visual inspection for defects such as cracks, chips, contamination, and foreign objects.

---

## Table of Contents

- [Dataset](#dataset)
- [Solution Architecture](#solution-architecture)
- [Version Progression](#version-progression)
- [Key Techniques](#key-techniques)
- [Repository Structure](#repository-structure)
- [Tech Stack](#tech-stack)
- [How to Run](#how-to-run)
- [Acknowledgements](#acknowledgements)

---

## Dataset

| Property            | Detail                                      |
|---------------------|----------------------------------------------|
| Total Images        | 39,760 (35,342 train / 4,418 test)           |
| Image Format        | PNG                                          |
| Dataset Size        | 21.94 GB                                     |
| Task                | Binary Classification                        |
| Bottle Types        | 0.33L Vichy, 0.5L Euro, 0.5L NRW (all brown, crown cap) |

### Files Provided

- **train_images/** -- 35,342 labeled training images.
- **test_images/** -- 4,418 unlabeled test images.
- **train.csv** -- Maps each training image to its ground-truth label (0 or 1).
- **sample_submission.csv** -- Template for predictions on the test set.
- **train_annotations.json** -- COCO-format annotations with segmentation polygons, bounding boxes, defect categories, and ROI per image.
- **test_annotations_roi_only.json** -- ROI bounding boxes for test images (no labels or defect annotations).
- **bottletypes.csv** -- Maps each image to its bottle type and data split.

### Label Categories

Labels in the COCO annotations fall into three groups:

- **Always Reusable (0):** Embossing, Foam residue, No fault, Water drop.
- **Conditionally Faulty (1 if above size threshold):** Air bubble (>500px), Chip (>200px), Contamination light (>180px), Glass imperfection (>100px), Scuffing (>75,000px), Scuffing heavy (>1,200px).
- **Always Not Reusable (1):** Break/Crack, Circlip, Contamination dark, Crown cap, Foil/Semitransparent, Foreign object (manual cleaning), Foreign object (washing machine), Glass shard, Insect, Label, Liquid, Mold, No base visible, Paint residue, Straw, Yeast residue.

---

## Solution Architecture

The final solution (Version 2) employs a **multi-model weighted ensemble** with three architecturally diverse backbones trained using 3-fold stratified cross-validation (9 total training runs):

```
Input Image
    |
    v
ROI Extraction (COCO annotations)
    |
    v
+---------------------------+---------------------------+---------------------------+
|   EfficientNetV2-M        |   ConvNeXt-Base           |   ViT-Base (patch16)      |
|   (Modern CNN)            |   (Modern CNN)            |   (Vision Transformer)    |
|   384x384, BS=28          |   384x384, BS=20          |   384x384, BS=20          |
+---------------------------+---------------------------+---------------------------+
    |                           |                           |
    v                           v                           v
         3-Fold Stratified CV per model (9 total runs)
    |                           |                           |
    v                           v                           v
         Weighted Ensemble (weights proportional to fold F1)
    |
    v
6-Variant TTA (original, h-flip, v-flip, h+v-flip, zoom-in, zoom-out)
    |
    v
OOF-Optimized Threshold
    |
    v
Binary Prediction (0 or 1)
```

---

## Version Progression

The repository documents an iterative development process across five notebook versions, each introducing targeted improvements:

### Version 5 -- Baseline

- **Backbone:** EfficientNetV2-S (pretrained, 320x320 input)
- **Training:** 5-fold Stratified CV, 10 epochs per fold, batch size 64
- **Loss:** CrossEntropyLoss with label smoothing (0.1)
- **Optimizer:** AdamW (lr=1e-4)
- **Inference:** 2-way TTA (original + horizontal flip), weighted fold ensemble
- **Threshold:** OOF-optimized, with dual submission (default 0.50 and optimized)
- **Selection Criterion:** Best validation accuracy

### Version 4 -- Scheduler Upgrade

- Inherits all components from Version 5.
- **Added:** CosineAnnealingWarmRestarts learning rate scheduler for smoother convergence.
- **Added:** 3-way TTA (original + horizontal flip + vertical flip).
- **Selection Criterion:** Changed to best validation F1-score.

### Version 3 -- Loss Function Upgrade

- Inherits improvements from Version 4.
- **Changed:** Replaced CrossEntropyLoss with **Focal Loss** (gamma=2.0, label smoothing=0.1) to better handle class imbalance and focus on hard examples.

### Version 1 -- Model and Training Upgrade

- **Backbone:** Upgraded to EfficientNetV2-M (384x384 input) for improved feature extraction.
- **Added:** Mixup data augmentation (alpha=0.2, applied with 50% probability).
- **Added:** Exponential Moving Average (EMA) with decay=0.999 for more stable validation.
- **Added:** Extended augmentation pipeline (HorizontalFlip, VerticalFlip, ShiftScaleRotate, CLAHE, MotionBlur, CoarseDropout).
- **Training:** 15 epochs, batch size 32, CosineAnnealingLR scheduler.
- **Validation:** Performed on EMA model weights.

### Version 2 -- Final Ensemble Pipeline

- **Multi-model ensemble:** EfficientNetV2-M + ConvNeXt-Base + ViT-Base (patch16, 384).
- **ROI extraction:** Leverages COCO annotations to crop bottles from background for cleaner inputs.
- **Training:** 3-fold CV per model (9 total training runs), 20 epochs with early stopping (patience=5).
- **Augmentation:** CutMix (42%) + Mixup (28%) + standard (30%), plus industry-specific augmentations (Gaussian blur, sharpness, brightness).
- **Optimization:** Differential learning rates (lower for backbone, higher for classification head), OneCycleLR scheduler, gradient clipping.
- **Loss:** Focal Loss (gamma=2.0, label smoothing=0.05).
- **EMA:** Decay=0.9995, used for both validation and final inference.
- **Sampling:** WeightedRandomSampler to address class imbalance.
- **Inference:** 6-variant TTA, F1-score-weighted model ensemble.
- **Threshold:** OOF-optimized with fine-grained search (step=0.005).
- **Export:** ONNX model export (opset 17) with runtime verification via ONNX Runtime.
- **Target F1:** 0.98+ (starting from 0.97324).

---

## Key Techniques

### Data Augmentation
- **Albumentations:** Resize, RandomBrightnessContrast, CLAHE, RandomGamma, ShiftScaleRotate, MotionBlur, CoarseDropout, HorizontalFlip, VerticalFlip.
- **Torchvision (Version 2):** RandomCrop, ColorJitter, RandomPerspective, RandomErasing.
- **Industry-Specific (Version 2):** Gaussian blur, sharpness enhancement, and brightness adjustment simulating real production-line variation.
- **Mixing Strategies:** Mixup (blends two images) and CutMix (pastes a patch from one image onto another) to improve generalization.

### Regularization
- **Focal Loss:** Down-weights well-classified samples; focuses training on ambiguous/hard examples.
- **Label Smoothing:** Prevents overconfident predictions (0.05--0.10).
- **Exponential Moving Average (EMA):** Maintains a running average of model weights for more stable and generalizable inference.
- **Dropout and DropPath:** Applied within backbone architectures.
- **Gradient Clipping:** Max norm of 1.0 to prevent training instability.

### Inference Optimization
- **Test-Time Augmentation (TTA):** Up to 6 variants (original, horizontal flip, vertical flip, combined flip, zoom-in crop, zoom-out resize).
- **Multi-Model Ensemble:** Architecturally diverse models (CNN + Transformer) reduce correlated errors.
- **Weighted Averaging:** Fold and model contributions weighted by validation F1-score.
- **OOF Threshold Tuning:** Optimizes the classification threshold on out-of-fold predictions to maximize F1-score without data leakage.

### Efficiency Considerations
- **Mixed Precision Training:** FP16 via `torch.cuda.amp` / `torch.amp` for faster training and reduced memory usage.
- **ROI Cropping:** Removes irrelevant background, reducing effective input size and inference FLOPs.
- **ONNX Export:** Enables deployment on optimized inference runtimes.
- **Aggressive Memory Management:** Explicit garbage collection and CUDA cache clearing between folds and models.

---

## Repository Structure

```
1st_Krones_Vision_AI_Challenge/
|
|-- 5_thversion.ipynb      # V5: Baseline (EfficientNetV2-S + CrossEntropy + 2-way TTA)
|-- 4_thversion.ipynb      # V4: + Cosine scheduler + 3-way TTA
|-- 3_rdversion.ipynb      # V3: + Focal Loss upgrade
|-- 1_stversion.ipynb      # V1: + EfficientNetV2-M + Mixup + EMA
|-- 2_ndversion.ipynb      # V2: Multi-model ensemble (final solution)
|-- README.md              # This file
```

> **Note:** Development order was V5 -> V4 -> V3 -> V1 -> V2, progressing from a simple baseline to the full ensemble pipeline.

---

## Tech Stack

| Category         | Tools / Libraries                                              |
|------------------|----------------------------------------------------------------|
| Framework        | PyTorch                                                        |
| Model Library    | timm (PyTorch Image Models)                                    |
| Augmentation     | Albumentations, torchvision.transforms                         |
| CV Strategy      | scikit-learn (StratifiedKFold)                                 |
| Metrics          | scikit-learn (F1-score, accuracy, classification report)       |
| Image I/O        | OpenCV (cv2), PIL/Pillow                                       |
| Export           | ONNX, ONNX Runtime                                            |
| Environment      | Kaggle Notebooks (NVIDIA Tesla T4 GPU)                         |
| Language         | Python 3.10+                                                   |

---

## How to Run

1. Access the competition data on Kaggle:
   ```
   https://www.kaggle.com/competitions/1st-krones-vision-ai-challenge
   ```
2. Open any notebook in a Kaggle environment with GPU acceleration enabled (T4 recommended).
3. Ensure internet access is enabled for downloading pretrained model weights.
4. Run all cells sequentially. The notebook will:
   - Train models using stratified k-fold cross-validation.
   - Optimize the classification threshold on out-of-fold predictions.
   - Generate test predictions with TTA and ensemble averaging.
   - Save `submission.csv` for Kaggle submission.
5. For the final solution (Version 2), an ONNX model is also exported for efficiency evaluation.

---

## Acknowledgements

- **Krones AG** for organizing the challenge and providing real-world industrial inspection data from the Linatronic AI system.
- **Technische Hochschule Deggendorf (THD)** for academic partnership and support.
- **Kaggle** for hosting the competition platform and providing GPU compute resources.
