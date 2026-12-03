# Skin Cancer Classification Pipeline: Image Enhancement, Deep Learning, Attention Mechanisms, Vision Transformers & Hybrid Metaheuristic Optimization

A comprehensive AI/ML research repository investigating automated dermatological lesion classification across CNN baselines, transfer learning, optimizer dynamics, Convolutional Block Attention Modules (CBAM), Vision Transformers (ViT & Swin), and hybrid metaheuristic image enhancement.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Research Motivation](#research-motivation)
- [Research Objectives](#research-objectives)
- [Research Contributions and Technical Novelty](#research-contributions-and-technical-novelty)
- [Overall System Architecture](#overall-system-architecture)
- [Research Methodology](#research-methodology)
- [Image Preprocessing and Enhancement](#image-preprocessing-and-enhancement)
- [Deep Learning Architectures](#deep-learning-architectures)
- [Vision Transformer and Attention Mechanisms](#vision-transformer-and-attention-mechanisms)
- [Hybrid Optimization Framework](#hybrid-optimization-framework)
- [Experimental Setup](#experimental-setup)
- [Dataset Description](#dataset-description)
- [Experimental Results and Comparative Analysis](#experimental-results-and-comparative-analysis)
- [Performance Evaluation](#performance-evaluation)
- [Repository Structure](#repository-structure)
- [Technology Stack](#technology-stack)
- [Installation and Environment Setup](#installation-and-environment-setup)
- [Dataset Configuration](#dataset-configuration)
- [Training Instructions](#training-instructions)
- [Model Evaluation Instructions](#model-evaluation-instructions)
- [Inference Instructions](#inference-instructions)
- [Research Publications](#research-publications)
- [Patent Application](#patent-application)
- [Limitations](#limitations)
- [Future Research Directions](#future-research-directions)
- [Contributing](#contributing)
- [Disclaimer](#disclaimer)
- [License](#license)

---

## Project Overview

This repository consolidates ~78 documented Jupyter notebook experiments, hybrid metaheuristic optimization pipelines, pretrained checkpoints, CLI diagnostic utilities, and Flask-based local web inference prototypes developed for automated skin lesion classification.

Across the codebase, experimentation spans two primary problem formulations:
1. **Binary Malignancy Classification (`benign` vs. `malignant`)** on a 3,297-image dermoscopic dataset (evaluated predominantly on an 80/20 split of 2,637 training / 660 validation images, and a 70/30 split of 2,307 training / 990 validation images in token-CBAM runs).
2. **14-Class Dermatological & Viral Skin Condition Classification** (`AK`, `BCC`, `BKL`, `Chickenpox`, `Cowpox`, `DF`, `HFMD`, `Healthy`, `MEL`, `Measles`, `Monkeypox`, `NV`, `SCC`, `VASL`) on a 36,656-image dataset (29,322 training / 7,334 validation images).

---

## Problem Statement

Visual screening of skin lesions is challenging due to subtle inter-class morphological overlap (e.g., early melanoma vs. benign nevi), intra-class visual variability, uneven clinical illumination, low lesion-to-skin contrast, hair/ruler artifacts, and strong class imbalance in multi-class dermatological datasets. Standard convolutional backbones rely on localized receptive fields and often overfit or degrade under contrast variations unless paired with systematic regularization, global context modeling, or domain-tuned preprocessing.

---

## Research Motivation

- **Clinical Screening Support:** Early differentiation between benign and malignant skin lesions improves clinical triage and referral prioritization.
- **Architectural Trade-offs:** Understanding how classical CNNs, lightweight mobile backbones, channel/spatial attention (CBAM), and patch/windowed self-attention (ViT, Swin) behave under controlled training regimes informs accuracy vs. compute trade-offs.
- **Image Quality Sensitivity:** Raw dermoscopic and clinical images vary widely in brightness, contrast, and edge sharpness; manual tuning of enhancement filters is suboptimal across heterogeneous image distributions.

---

## Research Objectives

1. Benchmark foundational CNN architectures (custom CNN, DenseNet201, EfficientNetB0, InceptionV3, MobileNetV3Large, ResNet152) under baseline training, two-stage fine-tuning, and early-stopping regularization.
2. Evaluate optimizer sensitivity across 20 model-optimizer pairings (`Adamax`, `AdamW`, `Nadam`, `SGD`) on identical binary validation splits.
3. Implement and evaluate attention-augmented models, including 2D convolutional CBAM on `ResNet50` and token-level 1D CBAM (`CBAMTokens`) integrated with `ViT`.
4. Iteratively engineer Vision Transformer (`vit_base_patch16_224`, `vit_base_patch8_224`, `vit_large_patch16_224`) and Swin Transformer (`swin_base_patch4_window7_224`) training pipelines using MixUp, CutMix, Focal Loss, Label Smoothing, EMA/SWA, AMP, and enhanced inputs.
5. Formulate a sequential hybrid metaheuristic optimization framework (`PSO -> GWO -> WOA -> GA -> HHO`) to optimize no-reference image enhancement parameters (including CLAHE) across large image collections.
6. Scale `ViT` training with differential learning rates and class-balanced sampling to the 14-class, 36,656-image dataset.
7. Package inference workflows into TorchScript export utilities and Flask web interfaces for local demonstration.

---

## Research Contributions and Technical Novelty

> **Scope Note:** Existing algorithms (CLAHE, ResNet, DenseNet, EfficientNet, InceptionV3, MobileNetV3, ViT, Swin, CBAM, PSO, GWO, WOA, GA, HHO) are standard methods from the literature. The project's contributions lie in their **adaptation, integration, empirical benchmarking, and optimization** as verified in the codebase:

| Research Dimension | Verified Contribution & Implementation | Location in Repository |
| :--- | :--- | :--- |
| **Hybrid Metaheuristic Enhancement HPO** | Sequential `PSO -> GWO -> WOA -> GA -> HHO` search over an 11-parameter image enhancement vector (CLAHE blend/clip/tile, brightness, contrast, saturation, hue, Gaussian blur, unsharp mask, Gaussian noise) using a two-stage subset-search (`3,000` images) followed by full-dataset (`36,656` images) re-evaluation against a weighted no-reference quality objective (Shannon entropy, contrast std, Sobel edge strength). | [Untitled0.ipynb](skin%20cancer%20metaheriquest/Untitled0.ipynb), [vit_aug.ipynb](skin%20cancer%20metaheriquest/a2/vit_aug.ipynb) |
| **Token-Adapted CBAM for ViT** | Adapted standard 2D CBAM into `CBAMTokens` (`ChannelAttentionToken` + `SpatialAttentionToken` via 1D convolution over patch tokens) wrapped around `vit_base_patch16_224` (`ViTWithTokenCBAM`), alongside 2D `ResNet50` + CBAM (`layer3`/`layer4` and post-backbone variants). | [CBAM and other/](CBAM%20and%20other) |
| **Systematic CNN & Optimizer Matrix** | Controlled empirical evaluation across baseline training, two-stage fine-tuning (`MixUp`, `AdamW`), early stopping, and a 20-configuration optimizer matrix (`Adamax`, `AdamW`, `Nadam`, `SGD`) across 5 architectures. | [6 models normal training/](6%20models%20normal%20training), [5 model with finetune/](5%20model%20with%20finetune), [5 model with finetune early stopage/](5%20model%20with%20finetune%20early%20stopage), [5 models with 4 optimizers/](5%20models%20with%204%20optimizers) |
| **Progressive ViT Training Engineering** | Iterative refinement across 21 documented ViT/CNN-variant notebooks (and 1 plot-only peak run) exploring adapter bottleneck modules (`Adapter`), `patch8` vs. `patch16`, `OneCycleLR`, `CosineAnnealingLR` with linear warmup, `MixUp`/`CutMix`, `LabelSmoothingCrossEntropy`, `FocalLoss`, `SWA`/`EMA`, `SAM` support, and preprocessed dataset variants (`edited.zip`). | [VIT/](VIT) |
| **14-Class Scaled ViT Pipeline** | Single-phase differential-LR `AdamW` + `CosineAnnealingLR` + `WeightedRandomSampler` pipeline on 36,656 images spanning 14 neoplastic, benign, and viral skin conditions. | [37k dataset train models/](37k%20dataset%20train%20models) |

---

## Overall System Architecture

```mermaid
flowchart TD
    A["Raw Dermatological Datasets<br/>(Binary 3,297 imgs / Multi-class 36,656 imgs)"] --> B["Dataset Stratification & Preparation<br/>(split_dataset.py / Colab Archive Extraction)"]
    B --> C["Hybrid Metaheuristic Image Enhancement<br/>(PSO -> GWO -> WOA -> GA -> HHO on 11 params)"]
    C --> D["Enhanced Image Corpus<br/>(CLAHE + Color Jitter + Blur/Unsharp + Noise)"]
    
    B --> E["Training & Benchmarking Tracks"]
    D --> E

    E --> F1["Track 1: CNN Baselines & Fine-Tuning<br/>(Custom CNN, DenseNet201, EfficientNetB0,<br/>InceptionV3, MobileNetV3Large, ResNet152)"]
    E --> F2["Track 2: Optimizer Matrix<br/>(20 runs: Adamax, AdamW, Nadam, SGD)"]
    E --> F3["Track 3: Attention Hybrids<br/>(ResNet50+CBAM, ViT+CBAMTokens, Swin+AMP)"]
    E --> F4["Track 4: Progressive ViT & 14-Class ViT<br/>(Adapters, MixUp/CutMix, SWA/EMA, Diff-LR)"]

    F1 --> G["Validation Evaluation<br/>(Accuracy, Classification Report, Confusion Matrix, ROC-AUC)"]
    F2 --> G
    F3 --> G
    F4 --> G

    G --> H["Saved Weights & Export<br/>(.keras / .pt state_dict -> export_to_torchscript.py)"]
    H --> I["Local Inference Interfaces<br/>(Flask Web UI: server.py, d1/d2/d5/df & CLI Checkers)"]
```

---

## Research Methodology

Each experimental track follows a consistent research workflow implemented across Google Colab notebooks and local Python scripts:

1. **Data Partitioning:** Images are organized in class-subdirectories (`train/<class>` and `val/<class>`). Most binary experiments use `2,637` training and `660` validation images (80/20); token-CBAM experiments shuffle and split into `2,307` training and `990` validation images (70/30); 14-class experiments use `29,322` training and `7,334` validation images.
2. **Preprocessing & Augmentation:** Standard resizing (`224x224`, `128x128` for custom CNN, `299x299` for baseline `InceptionV3`), ImageNet normalization (PyTorch) or `[0, 1]` rescaling (Keras), random flips, rotations, affine transforms, random resized cropping, and optional `MixUp` / `CutMix`.
3. **Optimization & Regularization:** Head-first warmup followed by backbone unfreezing (two-stage fine-tuning) or single-phase differential learning rates (`BACKBONE_LR=1e-5`, `HEAD_LR=2e-4`), paired with `ReduceLROnPlateau`, `CosineAnnealingLR`, or `OneCycleLR`, class weights / `WeightedRandomSampler`, and checkpointing on best validation accuracy or validation loss.
4. **Evaluation:** Classification reports (`precision`, `recall`, `F1-score`, `support`), confusion matrices, training/validation accuracy and loss curves, and per-class / macro ROC-AUC curves computed on the validation split.

---

## Image Preprocessing and Enhancement

Implemented in [skin cancer metaheriquest/Untitled0.ipynb](skin%20cancer%20metaheriquest/Untitled0.ipynb) and applied across the 36,656-image corpus in [skin cancer metaheriquest/a2/vit_aug.ipynb](skin%20cancer%20metaheriquest/a2/vit_aug.ipynb):

- **LAB-Space CLAHE (`apply_clahe_bgr`):** Converts BGR images to CIELAB, applies `cv2.createCLAHE` exclusively to the luminance (`L`) channel with configurable `clipLimit` and `tileGridSize`, merges back, and alpha-blends with the original image using `clahe_prob`.
- **Color Jitter Blending (`color_jitter_bgr`):** Adjusts brightness, contrast, saturation (via `PIL.ImageEnhance`), and HSV hue shift, blended at `0.6 * original + 0.4 * jittered`.
- **Gaussian Blur & Unsharp Masking:** Applies `cv2.GaussianBlur` followed by `unsharp_mask` (`cv2.addWeighted`), blended via `unsharp_prob`.
- **Controlled Gaussian Noise:** Optional additive zero-mean Gaussian perturbation clipped to `[0, 255]`.
- **Verification Preview (`vit_aug.ipynb` Cell 1):** Evaluates paired original vs. enhanced samples using Shannon entropy, grayscale standard deviation (contrast), Sobel edge magnitude, SSIM, and PSNR, exporting `preview_metrics.csv`.

---

## Deep Learning Architectures

### TensorFlow / Keras CNNs
- **Custom Sequential CNN** (`128x128` input, `Conv2D(32/64/128)` + `BatchNormalization` + `MaxPooling2D` + `Dropout`): [cnn_enh.ipynb](6%20models%20normal%20training/cnn/cnn_enh.ipynb) and [5 models with 4 optimizers/CNN-*](5%20models%20with%204%20optimizers).
- **DenseNet201** (`224x224`, ImageNet pretrained, `GlobalAveragePooling2D` + dense head): [desnet_enh.ipynb](6%20models%20normal%20training/desnet/desnet_enh.ipynb), [densnet-ft](5%20model%20with%20finetune/densnet-ft/desnet_enh.ipynb), [densenet-ft-e](5%20model%20with%20finetune%20early%20stopage/densenet-ft-e/desnet_enh.ipynb), and `DenseNet201-*` optimizer runs.
- **EfficientNetB0** (`224x224`, ImageNet pretrained): [efficientnetB0.ipynb](6%20models%20normal%20training/efficientnet/efficientnetB0.ipynb), [efficient-ft](5%20model%20with%20finetune/efficient-ft/efficientnetB0.ipynb), [cnn-ft](5%20model%20with%20finetune/cnn-ft/cnn.ipynb) *(Note: `cnn-ft` and `CNN-ft-e` internally instantiate `EfficientNetB0`)*, and `EfficientNetB0-*` optimizer runs.
- **InceptionV3** (`299x299` in baseline/optimizer runs; `224x224` or default in fine-tuning): [inceptionv3_enh.ipynb](6%20models%20normal%20training/inception/inceptionv3_enh.ipynb), [inception-ft](5%20model%20with%20finetune/inception-ft/inceptionv3_enh.ipynb), and `InceptionV3-*` optimizer runs.
- **MobileNetV3Large** (`224x224`): [MobileNetV3.ipynb](6%20models%20normal%20training/mobilenet/MobileNetV3.ipynb), [mobilenet-ft](5%20model%20with%20finetune/mobilenet-ft/mobilenet.ipynb), `MobileNetV3Large-*` optimizer runs (includes saved checkpoint [best_mobilenetv3large_model.keras](5%20models%20with%204%20optimizers/MobileNetV3Large-SGD/best_mobilenetv3large_model.keras)), and PyTorch implementation in [VIT/vit-87.88%/vit.ipynb](VIT/vit-87.88%25/vit.ipynb).
- **ResNet152** (`224x224`, `Nadam`): [resnet152NADAM.ipynb](6%20models%20normal%20training/resnet/resnet152NADAM.ipynb).

---

## Vision Transformer and Attention Mechanisms

### Attention Mechanisms (`CBAM and other/`)
1. **ResNet50 + 2D CBAM:** Implements `ChannelAttention` (shared `1x1` Conv bottleneck over `AdaptiveAvgPool2d` and `AdaptiveMaxPool2d`) and `SpatialAttention` (`7x7` Conv over channel-wise mean/max pooling). Applied after `layer3` and `layer4` in [resnet + CBAM 89.85%](CBAM%20and%20other/resnet%20+%20CBAM%2089.85%25/resnet%20+%20CBAM.ipynb) and post-backbone in [resnet + CBAM 90.76%](CBAM%20and%20other/resnet%20+%20CBAM%2090.76%25/resnet%20+%20CBAM.ipynb).
2. **ViT + Token-Adapted CBAM (`CBAMTokens`):** Implements `ChannelAttentionToken` (MLP over token channels) and `SpatialAttentionToken` (`Conv1d` across patch tokens) wrapped in `ViTWithTokenCBAM` on `vit_base_patch16_224` ([CBAM 87.47%](CBAM%20and%20other/CBAM%2087.47%25/inception_enh.ipynb) – [CBAM 89.09%](CBAM%20and%20other/CBAM%2089.09%25/inception.ipynb); *note: despite `.ipynb` filenames, `BACKBONE = "vit"` is executed*).

### Vision Transformers (`VIT/`, `CBAM and other/`, `37k dataset train models/`)
- **ViT Backbones (via `timm`):** `vit_base_patch16_224` (including `DermaViT224` and `SkinViT224` aliases), `vit_base_patch8_224` (finer `8x8` patch grid), and `vit_large_patch16_224`.
- **Swin Transformer:** `swin_base_patch4_window7_224` trained with `AdamW` ([Swin 90.45%](CBAM%20and%20other/Swin%20%2090.45%25/vit_enh.ipynb)) and with Automatic Mixed Precision + `FocalLoss` / imbalance-aware sampling ([Swin + AMP 91.36%](CBAM%20and%20other/Swin%20+%20AMP%2091.36%25/Swin%20+%20AMP.ipynb)).
- **Parameter-Efficient Adapters:** Bottleneck residual `Adapter` (`Linear -> ReLU -> Linear + Dropout`) integrated into ViT in [VIT/vit-88.3%](VIT/vit-88.3%25/vit%20%281%29.ipynb) and [VIT/vit-89.39%](VIT/vit-89.39%25/vit.ipynb).

---

## Hybrid Optimization Framework

Located in [skin cancer metaheriquest/](skin%20cancer%20metaheriquest), the hyperparameter optimization pipeline searches an **11-dimensional continuous/discrete enhancement space** (`[0, 1]^11` decoded to `clahe_prob`, `clahe_clip`, `clahe_tile`, `brightness`, `contrast`, `saturation`, `hue`, `blur_sigma`, `sharpen`, `noise_std`, `unsharp_prob`).

```mermaid
flowchart LR
    Init["Initialize Population (N=12)<br/>& Sample Subset (3,000 images)"] --> Eval1["Evaluate No-Reference Fitness<br/>(0.45*Entropy + 0.30*Contrast + 0.25*SobelEdge)"]
    Eval1 --> Loop{"Iter 1..8"}
    Loop --> PSO["PSO Update<br/>(w=0.7, c1=1.5, c2=1.5)"]
    PSO --> GWO["GWO Update<br/>(alpha, beta, delta leadership)"]
    GWO --> WOA["WOA Update<br/>(encircling / spiral search)"]
    WOA --> GA["GA Operators<br/>(crossover=0.75, mutation=0.08)"]
    GA --> HHO["HHO Update<br/>(escaping energy E)"]
    HHO --> Eval2["Subset Fitness Evaluation"]
    Eval2 --> Loop
    Loop -->|Done| TopK["Select Top-K (K=3) Candidates"]
    TopK --> Full["Full-Dataset Evaluation (36,656 images)"]
    Full --> Out["Best Params JSON & .npy Vectors<br/>(best_fitness = 2.1329)"]
```

- **Verified Search Output (11-parameter, 36,656-image full eval):** `fitness_subset = 2.110052`, `fitness_full = 2.132938` with `clahe_prob=1.0`, `clahe_clip=8.0`, `clahe_tile=[32, 32]`, `brightness=1.2759`, `contrast=0.9493`, `saturation=1.6998`, `hue=0.1672`, `blur_sigma=0.3271`, `sharpen=2.0`, `noise_std=0.0373`, `unsharp_prob=1.0` (archived in `Enhancement_HPO_sample_then_full-*.zip`).
- **Earlier 9-parameter Run:** Recorded in [hpo_best_image_enhancement.json](skin%20cancer%20metaheriquest/hpo_best_image_enhancement.json) (`best_fitness = 1.7029`, `pop_size = 10`, `max_iter = 8`, `sample_images = 200`).
- **Distinction on Downstream Coupling:** The HPO objective optimizes **unsupervised no-reference image quality metrics** (entropy, contrast, Sobel edge strength), and the resulting parameters are then applied offline to produce an enhanced dataset (`vit_aug.ipynb`) prior to classifier training—not end-to-end validation-accuracy-in-the-loop optimization.

---

## Experimental Setup

- **Execution Environment:** Google Colab with GPU acceleration (`torch.cuda.is_available()`), Google Drive dataset archives (`d.zip`, `edited.zip`, `n.zip`), and local Windows/Python environments for CLI & Flask deployment.
- **Evaluation Protocol:** All reported metrics in the repository's notebooks are computed on the **validation partition** (`val_loader` / `val_ds`), not an independent held-out test set. Accordingly, metrics below are labeled strictly as **Validation Accuracy** and **Validation ROC-AUC**.
- **Reproducibility Status:** Notebooks preserve cell execution outputs (epoch logs, final validation accuracy, classification reports, Macro/Binary ROC-AUC). However, raw dataset archives (`d.zip`, `edited.zip`, `n.zip`) are external to the repository (stored on Google Drive during training), and `VIT/vit-97.70%/` contains only evaluation plots without its training notebook.

---

## Dataset Description

Datasets are not committed to this repository (see [used dataset/.gitkeep](used%20dataset/.gitkeep)); however, notebook outputs verify the exact dataset structures used:

### 1. Binary Malignancy Dataset (`d.zip` and `edited.zip`)
- **Total Verified Samples:** **3,297 images** across **2 classes**: `benign` and `malignant`.
- **Standard 80/20 Split (used by CNN, optimizer, Swin, ResNet+CBAM, and ViT tracks):**
  - Training: **2,637 images**
  - Validation: **660 images** (`360` benign, `300` malignant)
- **70/30 Split (used by Token-CBAM runs `CBAM 87.47%`–`89.09%`):**
  - Training: **2,307 images**
  - Validation: **990 images** (`561` benign, `429` malignant)
- **`edited.zip` Variant:** Used in `VIT/vit-94.70%` through `VIT/vit-96.06%`, maintaining the exact `2,637 / 660` (`360 benign / 300 malignant`) split with preprocessed/edited images.

### 2. Multi-Class 37k Dataset (`n.zip`)
- **Total Verified Samples:** **36,656 images** across **14 classes**:
  - Training: **29,322 images**
  - Validation: **7,334 images**
- **Verified Class Labels (14 classes):**
  `AK`, `BCC`, `BKL`, `Chickenpox`, `Cowpox`, `DF`, `HFMD`, `Healthy`, `MEL`, `Measles`, `Monkeypox`, `NV`, `SCC`, `VASL`
- **Verified Training Class Distribution (29,322 samples):**
  `NV` (10,300), `MEL` (3,617), `Monkeypox` (3,408), `BCC` (2,658), `BKL` (2,099), `HFMD` (1,932), `Healthy` (1,368), `Chickenpox` (900), `Cowpox` (792), `AK` (693), `Measles` (660), `SCC` (502), `VASL` (202), `DF` (191).
- *Note:* The multi-class dataset combines dermoscopic skin lesion classes with infectious/viral dermatological classes (e.g., Chickenpox, Cowpox, HFMD, Measles, Monkeypox).

---

## Experimental Results and Comparative Analysis

> All results below are strictly **validation set** metrics extracted from executed notebook outputs (or confusion matrix/ROC plots where noted). Results across different splits (`80/20` vs. `70/30`) or dataset inputs (`d.zip` vs. `edited.zip` vs. `n.zip`) are kept separate.

### 1. CNN Training Strategies (`d.zip`, 80/20 Split, 660 Val Samples)

| Track | Architecture | Input Size | Optimizer | Val Accuracy | Binary ROC-AUC | Notebook |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| **Baseline Training** | Custom CNN | 128×128 | SGD (Nesterov) | 86.36% | — | [cnn_enh.ipynb](6%20models%20normal%20training/cnn/cnn_enh.ipynb) |
| **Baseline Training** | DenseNet201 | 224×224 | Adam → SGD | **89.39%** | — | [desnet_enh.ipynb](6%20models%20normal%20training/desnet/desnet_enh.ipynb) |
| **Baseline Training** | EfficientNetB0 | 224×224 | SGD | 82.73% | — | [efficientnetB0.ipynb](6%20models%20normal%20training/efficientnet/efficientnetB0.ipynb) |
| **Baseline Training** | InceptionV3 | 299×299 | SGD (Nesterov) | 88.79% | — | [inceptionv3_enh.ipynb](6%20models%20normal%20training/inception/inceptionv3_enh.ipynb) |
| **Baseline Training** | MobileNetV3Large | 224×224 | Nadam | 88.33% | — | [MobileNetV3.ipynb](6%20models%20normal%20training/mobilenet/MobileNetV3.ipynb) |
| **Baseline Training** | ResNet152 | 224×224 | Nadam | 82.58% | — | [resnet152NADAM.ipynb](6%20models%20normal%20training/resnet/resnet152NADAM.ipynb) |
| **Fine-Tuning (MixUp)** | EfficientNetB0 (`cnn-ft`) | 224×224 | AdamW | 85.76% | **0.9457** | [cnn.ipynb](5%20model%20with%20finetune/cnn-ft/cnn.ipynb) |
| **Fine-Tuning (MixUp)** | DenseNet201 | 224×224 | AdamW | 83.03% | 0.9180 | [desnet_enh.ipynb](5%20model%20with%20finetune/densnet-ft/desnet_enh.ipynb) |
| **Fine-Tuning (MixUp)** | EfficientNetB0 | 224×224 | AdamW | 85.15% | 0.9417 | [efficientnetB0.ipynb](5%20model%20with%20finetune/efficient-ft/efficientnetB0.ipynb) |
| **Fine-Tuning (MixUp)** | InceptionV3 | 299×299 | AdamW | 81.06% | 0.9182 | [inceptionv3_enh.ipynb](5%20model%20with%20finetune/inception-ft/inceptionv3_enh.ipynb) |
| **Fine-Tuning (MixUp)** | MobileNetV3Large | 224×224 | AdamW | **86.52%** | 0.9444 | [mobilenet.ipynb](5%20model%20with%20finetune/mobilenet-ft/mobilenet.ipynb) |
| **FT + Early Stopping** | EfficientNetB0 (`CNN-ft-e`) | 224×224 | AdamW | 86.67% | — | [cnn.ipynb](5%20model%20with%20finetune%20early%20stopage/CNN-ft-e/cnn.ipynb) |
| **FT + Early Stopping** | DenseNet201 | 224×224 | Adamax | 83.18% | — | [desnet_enh.ipynb](5%20model%20with%20finetune%20early%20stopage/densenet-ft-e/desnet_enh.ipynb) |
| **FT + Early Stopping** | EfficientNetB0 | 224×224 | AdamW | 86.52% | — | [efficientnetB0.ipynb](5%20model%20with%20finetune%20early%20stopage/effficient-ft-e/efficientnetB0.ipynb) |
| **FT + Early Stopping** | InceptionV3 | 299×299 | Adamax | 79.09% | — | [inceptionv3_enh.ipynb](5%20model%20with%20finetune%20early%20stopage/inception-ft-e/inceptionv3_enh.ipynb) |
| **FT + Early Stopping** | MobileNetV3Large | 224×224 | Nadam | **86.97%** | — | [mobilenet.ipynb](5%20model%20with%20finetune%20early%20stopage/Mobilenet-ft-e/mobilenet.ipynb) |

### 2. Multi-Optimizer Benchmark (20 Configurations on `d.zip`, 660 Val Samples)

| Architecture | Input Size | Adamax | AdamW | Nadam | SGD |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Custom CNN** | 128×128 | **87.42%** | **87.42%** | 85.91% | 85.30% |
| **DenseNet201** | 224×224 | 89.39% | 88.33% | **89.85%** | 88.94% |
| **EfficientNetB0** | 224×224 | 88.94% | **89.09%** | 88.94% | 88.64% |
| **InceptionV3** | 299×299 | **88.48%** | 87.73% | 87.27% | 87.27% |
| **MobileNetV3Large** | 224×224 | 87.27% | 87.42% | 85.91% | **88.48%** |

*Observation:* No single optimizer dominated every architecture—`DenseNet201 + Nadam` achieved the highest accuracy in this matrix (**89.85%**), while `EfficientNetB0 + AdamW` (**89.09%**), `InceptionV3 + Adamax` (**88.48%**), and `MobileNetV3Large + SGD` (**88.48%**) led their respective backbones.

### 3. Attention Mechanisms & Transformer Variants (`d.zip`)

| Experiment Folder | Architecture | Split (Train / Val) | Val Accuracy | Macro AUC |
| :--- | :--- | :---: | :---: | :---: |
| [CBAM 87.47%](CBAM%20and%20other/CBAM%2087.47%25) | `ViT-B/16` + `CBAMTokens` | 70/30 (2,307 / 990) | 87.47% | 0.9577 |
| [CBAM 87.88%](CBAM%20and%20other/CBAM%2087.88%25) | `ViT-B/16` + `CBAMTokens` | 70/30 (2,307 / 990) | 87.88% | 0.9562 |
| [CBAM 88.22%](CBAM%20and%20other/CBAM%2088.22%25) | `SkinViT224_CBAM` (`ViT-B/16` + `CBAMTokens`) | 70/30 (2,307 / 990) | 88.18% | 0.9598 |
| [CBAM 88.48%](CBAM%20and%20other/CBAM%2088.48%25) | `ViT-B/16` + `CBAMTokens` | 70/30 (2,307 / 990) | 88.48% | 0.9592 |
| [CBAM 89.09%](CBAM%20and%20other/CBAM%2089.09%25) | `ViT-B/16` + `CBAMTokens` | 70/30 (2,307 / 990) | **89.09%** | 0.9579 |
| [resnet + CBAM 88.03%](CBAM%20and%20other/resnet%20+%20CBAM%2088.03%25) | `ResNet50` + `CBAM` (+ EMA) | 80/20 (2,637 / 660) | 88.03% | 0.9613 |
| [resnet + CBAM 89.85%](CBAM%20and%20other/resnet%20+%20CBAM%2089.85%25) | `ResNet50` + `CBAM` (`layer3`/`layer4`) | 80/20 (2,637 / 660) | 89.85% | **0.9699** |
| [resnet + CBAM 90.76%](CBAM%20and%20other/resnet%20+%20CBAM%2090.76%25) | `ResNet50` + `CBAM` | 80/20 (2,637 / 660) | **90.76%** | 0.9691 |
| [vit 88.94%](CBAM%20and%20other/vit%2088.94%25) | `vit_base_patch4_224` (with fallback) | 80/20 (2,637 / 660) | 88.94% | 0.9675 |
| [Swin 90.45%](CBAM%20and%20other/Swin%20%2090.45%25) | `swin_base_patch4_window7_224` | 80/20 (2,637 / 660) | 90.45% | 0.9735 |
| [skin vit 90.76%](CBAM%20and%20other/skin%20vit%2090.76%25) | `SkinViT224` (`vit_base_patch16_224`) | 80/20 (2,637 / 660) | 90.76% | 0.9699 |
| [Swin + AMP 91.36%](CBAM%20and%20other/Swin%20+%20AMP%2091.36%25) | `swin_base_patch4_window7_224` + AMP + FocalLoss | 80/20 (2,637 / 660) | 91.36% | 0.9757 |
| [Derma vit 91.97%](CBAM%20and%20other/Derma%20vit%2091.97%25) | `DermaViT224` (`vit_base_patch16_224`) | 80/20 (2,637 / 660) | **91.97%** | **0.9781** |

### 4. Vision Transformer Iterative Progression (`VIT/`, 80/20 Split, 660 Val Samples)

Experiments under `VIT/` span two data regimes: raw `d.zip` (87.42%–92.58%) and enhanced/edited `edited.zip` (94.70%–96.21%):

| Folder | Notebook | Dataset | Model & Key Configuration | Val Accuracy | Macro AUC |
| :--- | :--- | :---: | :--- | :---: | :---: |
| [vit-87.42%](VIT/vit-87.42%25) | `vit_enh.ipynb` | `d.zip` | `vit_base_patch16_224`, BS=32, 8+20 ep, layer decay | 87.42% | 0.9461 |
| [vit-87.88%](VIT/vit-87.88%25) | `vit.ipynb` | `d.zip` | `mobilenet_v3_large` (PyTorch baseline, saved `final_vit_pytorch.pt`) | 87.88% | 0.9542 |
| [vit-88.3%](VIT/vit-88.3%25) | `vit (1).ipynb` | `d.zip` | `vit_base_patch16_224` + `Adapter` bottleneck, AMP | 88.03% | 0.9570 |
| [vit-89.09%](VIT/vit-89.09%25) | `vit_enh.ipynb` | `d.zip` | `vit_base_patch8_224`, BS=16, 8+18 ep | 89.09% | 0.9720 |
| [vit-89.39%](VIT/vit-89.39%25) | `vit.ipynb` | `d.zip` | `vit_base_patch16_224` + `Adapter`, Phase 2 continued | 89.39% | 0.9680 |
| [vit-89.55%](VIT/vit-89.55%25) | `vit__8.ipynb` | `d.zip` | `vit_base_patch8_224`, BS=32, 8+18 ep | 89.55% | 0.9687 |
| [vit-90.15%](VIT/vit-90.15%25) | `vit.ipynb` | `d.zip` | `vit_base_patch16_224`, BS=32, 8+18 ep | 90.15% | 0.9708 |
| [vit-90.30%](VIT/vit-90.30%25) | `vit.ipynb` | `d.zip` | `vit_base_patch16_224`, 2-phase (`2e-4` → `1e-5`) | 90.30% | 0.9719 |
| [vit-90.45%](VIT/vit-90.45%25) | `vit_large.ipynb` | `d.zip` | `vit_large_patch16_224`, `OneCycleLR`, SWA, MixUp/CutMix | 90.45% | 0.9615 |
| [vit-90.61%](VIT/vit-90.61%25) | `vit_enh.ipynb` | `d.zip` | `vit_base_patch16_224`, BS=8, 8+18 ep | 90.61% | **0.9781** |
| [vit-90.91%](VIT/vit-90.91%25) | `vit.ipynb` | `d.zip` | `vit_base_patch16_224`, BS=4, 8+18 ep | 90.91% | 0.9749 |
| [vit-91.21%](VIT/vit-91.21%25) | `vit.ipynb` | `d.zip` | `vit_base_patch16_224`, `OneCycleLR`, MixUp, Label Smoothing 0.1 | 91.21% | 0.9742 |
| [vit-91.36%](VIT/vit-91.36%25) | `vit_enh.ipynb` | `d.zip` | ViT + `CosineAnnealingLR`, MixUp/CutMix, EMA, WeightedSampler | 91.36% | 0.9704 |
| [vit-91.52%](VIT/vit-91.52%25) | `vit_enh.ipynb` | `d.zip` | `vit_base_patch16_224`, BS=16, 8+18 ep | 91.52% | 0.9769 |
| [vit-91.52%-variant](VIT/vit-91.52%25-variant) | `vit__8.ipynb` | `d.zip` | ViT + `FocalLoss`, `CosineAnnealingLR`, layer-wise LR decay, EMA | 91.52% | 0.9716 |
| [vit-91.82%](VIT/vit-91.82%25) | `vit_enh.ipynb` | `d.zip` | ViT, BS=24, 8+24 ep, `OneCycleLR`/Cosine, MixUp/CutMix, SWA | 91.82% | 0.9759 |
| [vit-92.12%](VIT/vit-92.12%25) | `vit.ipynb` | `d.zip` | `vit_base_patch16_224`, BS=32, 8+18 ep | 92.12% | 0.9777 |
| [vit-92.58%](VIT/vit-92.58%25) | `vit_enh.ipynb` | `d.zip` | ViT, BS=24, 8+30 ep, `OneCycleLR`, SWA, MixUp/CutMix | **92.58%** | 0.9770 |
| [vit-94.70%](VIT/vit-94.70%25) | `inception_enh.ipynb` | `edited.zip` | `vit_base_patch16_224`, BS=32, 11+21 ep | 94.70% | 0.9925 |
| [vit-95.45%](VIT/vit-95.45%25) | `vit_enh.ipynb` | `edited.zip` | `vit_base_patch8_224`, BS=8, 11+21 ep | 95.45% | 0.9903 |
| [vit-95.76%](VIT/vit-95.76%25) | `inception_enh.ipynb` | `edited.zip` | `vit_base_patch16_224`, BS=32, 8+18 ep | 95.76% | **0.9937** |
| [vit-96.06%](VIT/vit-96.06%25) | `vit.ipynb` | `edited.zip` | `vit_base_patch16_224`, linear warmup + cosine decay, MixUp, LS=0.1 | 96.06% | 0.9924 |
| [vit-94.70%](VIT/vit-94.70%25) | `vit_enh.ipynb` | `edited.zip` | ViT, BS=24, 8+30 ep, `OneCycleLR`, SWA, MixUp/CutMix | **96.21%** | 0.9932 |
| [vit-97.70%](VIT/vit-97.70%25) | *(plots only; no `.ipynb`)* | *Unverified* | Verified from confusion matrix (`645/660` = 97.73%) & ROC plots (class AUC=0.999) | **97.70%** *(plot: 97.73%)* | 0.999 *(per-class plot)* |

### 5. 14-Class Scaled Experiments (`n.zip`, 29,322 Train / 7,334 Val)

All 6 runs in [37k dataset train models/](37k%20dataset%20train%20models) use `vit_base_patch16_224`, `IMG_SIZE=224`, `BATCH_SIZE=32`, differential `AdamW` (`BACKBONE_LR=1e-5`, `HEAD_LR=2e-4`), `CosineAnnealingLR`, and `WeightedRandomSampler`, varying epoch budget:

| Experiment | Epochs | Best Val Accuracy | Macro AUC | Weighted F1 | Notebook |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `89.86% 37k` | 9 | 89.86% | 0.9906 | 0.90 | [skin_meta.ipynb](37k%20dataset%20train%20models/89.86%25%2037k/skin_meta.ipynb) |
| `90.56% 37k` | 11 | 90.56% | 0.9909 | 0.91 | [vit_aug_algo.ipynb](37k%20dataset%20train%20models/90.56%25%2037k/vit_aug_algo.ipynb) |
| `90.67% 37k` | 12 | 90.67% | **0.9924** | 0.91 | [vit_algo.ipynb](37k%20dataset%20train%20models/90.67%25%2037k/vit_algo.ipynb) |
| `90.76% 37k` | 13 | 90.76% | 0.9915 | 0.91 | [vit.ipynb](37k%20dataset%20train%20models/90.76%25%2037k/vit.ipynb) |
| `91.04% 37k` | 15 | 91.04% | 0.9918 | 0.91 | [meta_vit_fun.ipynb](37k%20dataset%20train%20models/91.04%25%2037k/meta_vit_fun.ipynb) |
| `91.11% 37k` | 14 | **91.11%** | 0.9915 | 0.91 *(macro 0.92)* | [meta_vit.ipynb](37k%20dataset%20train%20models/91.11%25%2037k/meta_vit.ipynb) |

---

## Performance Evaluation

- **Confusion Matrices & Error Balance:**
  - In `VIT/vit-96.06%/vit.ipynb` (`edited.zip`, 660 val samples), `benign` achieved `0.97` precision / `0.96` recall / `0.96` F1 (`360` support) and `malignant` achieved `0.95` precision / `0.96` recall / `0.96` F1 (`300` support).
  - In `VIT/vit-97.70%/inception_repl_confusion_matrix.png` (660 val samples), the matrix records `348` true benign, `12` false malignant, `3` false benign, and `297` true malignant (`645 / 660 = 97.73%` accuracy, `99.0%` malignant recall, `96.67%` benign recall).
- **Pretrained Checkpoints Included in Repository:**
  - [best_mobilenetv3large_model.keras](5%20models%20with%204%20optimizers/MobileNetV3Large-SGD/best_mobilenetv3large_model.keras) (~21.1 MB, Keras `MobileNetV3Large`, 88.48% val accuracy in `MobileNetV3Large-SGD`).
  - [final_vit_pytorch.pt](VIT/vit-87.88%25/final_vit_pytorch.pt) (~12.5 MB, PyTorch `OrderedDict` `state_dict` for `torchvision.models.mobilenet_v3_large` with custom `256`-unit classifier head, 87.88% val accuracy from `VIT/vit-87.88%/vit.ipynb`).

---

## Repository Structure

```text
Skin-Cancer-Classification-Pipeline-AIML-Project/
├── .gitignore
├── README.md
├── 37k dataset train models/          # 6 ViT-B/16 experiments on 36,656-image, 14-class dataset
├── 5 model with finetune/             # 5 TF/Keras two-stage fine-tuning notebooks (MixUp + AdamW)
├── 5 model with finetune early stopage/ # 5 TF/Keras fine-tuning notebooks with EarlyStopping
├── 5 models with 4 optimizers/        # 20 notebooks (5 CNNs x 4 optimizers) + MobileNetV3Large checkpoint
├── 6 models normal training/          # 6 baseline TF/Keras CNN notebooks
├── CBAM and other/                    # ResNet50+CBAM, ViT+CBAMTokens, Swin (+AMP), DermaViT224/SkinViT224
├── VIT/                               # 22 ViT/MobileNet experimental directories (87.42% – 97.70%)
├── assets/                            # Existing SVG visual assets
├── skin cancer checker/               # Local CLI Keras prediction scripts, logs, and sample images
├── skin cancer deploy web page/       # Flask REST API, TorchScript exporter, and web UI variants (d1, d2, d5, df)
├── skin cancer metaheriquest/         # Hybrid PSO+GWO+WOA+GA+HHO image enhancement HPO & dataset splitter
└── used dataset/                      # Placeholder directory for local dataset storage
```

---

## Technology Stack

- **Deep Learning Frameworks:** PyTorch, torchvision, `timm` (PyTorch Image Models), TensorFlow / Keras
- **Image Processing & Scientific Computing:** OpenCV (`opencv-python-headless`), Pillow, scikit-image (`shannon_entropy`, `sobel`, `ssim`), NumPy, scikit-learn
- **Visualization & Progress:** Matplotlib, Seaborn, tqdm
- **Web Inference & Deployment:** Flask, Flask-CORS, `gdown`, `huggingface-hub`

---

## Installation and Environment Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project.git
cd Skin-Cancer-Classification-Pipeline-AIML-Project
```

### 2. Create and Activate a Virtual Environment

```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
python -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

For **web inference / TorchScript export** using the pinned deployment dependencies:

```bash
pip install -r "skin cancer deploy web page/requirements.txt"
```

For **research notebooks** (PyTorch/timm, TensorFlow/Keras, OpenCV, scikit-image, scikit-learn):

```bash
pip install torch torchvision timm tensorflow opencv-python-headless scikit-image scikit-learn matplotlib seaborn pillow tqdm jupyter
```

---

## Dataset Configuration

Raw datasets are not stored in this repository. To reproduce the training notebooks locally or in Google Colab:

1. Prepare a directory structured as `train/<class_name>/` and `val/<class_name>/` (or place class folders under a single source directory to split).
2. For automated splitting, inspect and edit the configuration variables inside [skin cancer metaheriquest/d1/split_dataset.py](skin%20cancer%20metaheriquest/d1/split_dataset.py) (`source_directory = "a1"`, `train_ratio = 0.8`, `val_ratio = 0.2`, `random_seed = 42` by default; note that this script uses interactive confirmation and does not accept CLI flags):

```bash
python "skin cancer metaheriquest/d1/split_dataset.py"
```

3. In Google Colab notebooks, update `ZIP_PATH`, `TRAIN_DIR`, and `VAL_DIR` at the top of the notebook cell to point to your local or Google Drive dataset archive.

---

## Training Instructions

All training pipelines are implemented as self-contained Jupyter notebooks designed primarily for Google Colab GPU environments:

1. Launch Jupyter:
   ```bash
   jupyter notebook
   ```
2. Select the experimental track:
   - **Image Enhancement HPO:** [skin cancer metaheriquest/Untitled0.ipynb](skin%20cancer%20metaheriquest/Untitled0.ipynb) (runs `PSO -> GWO -> WOA -> GA -> HHO` search) followed by [skin cancer metaheriquest/a2/vit_aug.ipynb](skin%20cancer%20metaheriquest/a2/vit_aug.ipynb) (applies discovered parameters to the full dataset).
   - **CNN Baselines & Optimizer Matrix:** [6 models normal training/](6%20models%20normal%20training), [5 model with finetune/](5%20model%20with%20finetune), [5 model with finetune early stopage/](5%20model%20with%20finetune%20early%20stopage), [5 models with 4 optimizers/](5%20models%20with%204%20optimizers).
   - **Attention & Swin Models:** [CBAM and other/](CBAM%20and%20other).
   - **Vision Transformers (Binary):** [VIT/vit-96.06%/vit.ipynb](VIT/vit-96.06%25/vit.ipynb) or [VIT/vit-94.70%/vit_enh.ipynb](VIT/vit-94.70%25/vit_enh.ipynb).
   - **Vision Transformers (14-Class 37k):** [37k dataset train models/91.11% 37k/meta_vit.ipynb](37k%20dataset%20train%20models/91.11%25%2037k/meta_vit.ipynb).

---

## Model Evaluation Instructions

Each training notebook automatically runs validation evaluation after training, printing:
- Final validation accuracy (`accuracy_score`)
- Full per-class `classification_report` (`precision`, `recall`, `F1-score`, `support`)
- Per-class and Macro ROC-AUC (`roc_auc_score`)
- Accuracy curves, loss curves, confusion matrix heatmaps, and ROC plots saved to the configured `GRAPH_DIR`.

---

## Inference Instructions

### 1. Exporting a PyTorch Checkpoint to TorchScript

[export_to_torchscript.py](skin%20cancer%20deploy%20web%20page/export_to_torchscript.py) converts a PyTorch `state_dict` into a TorchScript `.pt` file using either a built-in `torchvision` `--preset` or a custom `build_model()` implementation:

```bash
cd "skin cancer deploy web page"
python export_to_torchscript.py --checkpoint path/to/your_vit_state_dict.pt --out model_scripted.pt --image-size 224 --num-classes 2 --preset vit_b_16
```

> **Note:** The checkpoint [VIT/vit-87.88%/final_vit_pytorch.pt](VIT/vit-87.88%25/final_vit_pytorch.pt) uses `torchvision.models.mobilenet_v3_large` with a modified `256`-unit hidden classifier head, so exporting it via `export_to_torchscript.py` requires implementing `build_model(num_classes)` rather than `--preset mobilenet_v3_large`.

### 2. Running the Local Flask Inference Server

Using [skin cancer deploy web page/server.py](skin%20cancer%20deploy%20web%20page/server.py) (requires a TorchScript `.pt` or full `nn.Module` file):

```powershell
cd "skin cancer deploy web page"
$env:MODEL_PATH = "model_scripted.pt"
$env:IMAGE_SIZE = "224"
$env:MEAN = "0.485,0.456,0.406"
$env:STD = "0.229,0.224,0.225"
python server.py
```

Then open `http://localhost:8000` in your browser to upload an image via [static/index.html](skin%20cancer%20deploy%20web%20page/static/index.html) or send a `POST /predict` multipart request with field `image`.

Deployment variants (`d1/`, `d2/`, `d5/`, `df/`) provide additional `timm` `vit_base_patch16_224` Flask servers on port `5000` (with `d2/app1.py` on port `5001` and `d2`/`df` supporting base64 JSON payloads and optional Google Drive/Hugging Face checkpoint fetching). See [skin cancer deploy web page/README.md](skin%20cancer%20deploy%20web%20page/README.md) for deployment-specific notes.

---

## Research Publications

1. **Published Book Chapter (Springer Nature):**
   - **Title:** *Transformer-Enhanced CNN Framework for Automated Skin Cancer Classification*
   - **Venue:** *Emerging Technologies in Automation, Computation and Electronics* (*Lecture Notes in Electrical Engineering*, Vol. 1654), pp. 411–420, Springer Nature Switzerland, Cham
   - **DOI:** [https://doi.org/10.1007/978-3-032-27343-7_35](https://doi.org/10.1007/978-3-032-27343-7_35)
   - **Technical Focus:** Integrates Convolutional Neural Network local feature extraction with Vision Transformer global self-attention and transfer learning strategies for automated skin lesion classification.

2. **Manuscript Under Review:**
   - **Title:** *Parallel Fitness-Driven Adaptive Controller in a Hybrid Metaheuristic Framework for Dermatological Image Enhancement in Skin Cancer Detection*
   - **Status:** *Under Review* (not yet published; venue withheld pending peer-review decision)
   - **Technical Focus:** Investigates hybrid metaheuristic optimization combining PSO, GWO, WOA, GA, and HHO with subset-to-full fitness evaluation to tune CLAHE and spatial/color enhancement parameters for downstream dermatological classification.

---

## Patent Application

A **published patent application** is associated with this body of research work. *(Status note: publication of a patent application does **not** constitute a patent grant. Specific patent application metadata—official application/publication number, title, filing jurisdiction, publication date, and official patent office registry URL—is not yet recorded in this repository and will be added once verified against official registry records.)*

---

## Limitations

- **Validation-Only Metrics:** All notebook metrics are reported on validation splits (`val_loader` / `val_ds`) without an isolated, held-out test set.
- **External Dataset & Weight Dependencies:** Raw datasets (`d.zip`, `edited.zip`, `n.zip`) and most trained model checkpoints are referenced via Google Drive paths and are not bundled in the repository.
- **Missing Peak-Run Notebook:** `VIT/vit-97.70%/` preserves the accuracy, loss, confusion matrix (`645/660` = `97.73%`), and ROC (`AUC = 0.999`) plots, but the corresponding training `.ipynb` file is not present in the repository.
- **Artifact & Hair Occlusion:** Automated DullRazor hair-removal filtering is not implemented in the current preprocessing notebooks.
- **Deployment & Checker Script Compatibility:** Scripts in `skin cancer checker/` target local `.keras` files (`11.keras`, `cnn.keras`, etc.) not present in the repo and include heuristic fallback predictors (`advanced_predictor.py`, `simple_predictor.py`, `ultimate_predictor.py`) created when TensorFlow 2.10 failed to deserialize Keras 3 `.keras` archives.

---

## Future Research Directions

- Conduct external multi-center validation on held-out test cohorts with strict patient-level split verification.
- Integrate explainable AI (Grad-CAM for CNN/CBAM models and Attention Rollout for ViT/Swin) into evaluation and inference outputs.
- Perform ablation studies isolating each metaheuristic operator (`PSO`, `GWO`, `WOA`, `GA`, `HHO`) and downstream classification impact of `edited.zip` vs. raw `d.zip`.
- Standardize reproducibility with a unified PyTorch/Keras training CLI, deterministic seed configs, and tracked experiment manifests.

---

## Contributing

Contributions, bug reports, and documentation improvements are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) and our [Code of Conduct](CODE_OF_CONDUCT.md) before opening a pull request.

---

## Disclaimer

This software and its associated models, notebooks, and web interfaces are provided **strictly for academic research and educational purposes**. They are **not** an approved medical device and must **not** be used for clinical diagnosis, treatment planning, or patient care decisions. Always consult a qualified dermatologist or healthcare professional for medical evaluation.

---

## License

No `LICENSE` file is currently present in this repository (although an earlier version of the documentation referenced the MIT License). Until an explicit `LICENSE` file is added by the repository owner, all rights remain reserved by the author/copyright holder.
