# Experimental Results & Comparative Evaluation

Every figure below is verified directly from executed notebook outputs (or saved evaluation PNG plots where explicitly stated). **All metrics are validation-set metrics** (`val_loader` / `val_gen`); no independent held-out test set exists in the historical notebooks.

> **Evaluation Integrity Note:** `17` TensorFlow/Keras notebooks in `6 models normal training/` (all except custom CNN) and `5 models with 4 optimizers/` (`DenseNet201-*`, `InceptionV3-*`, `MobileNetV3Large-*`) defined `val_gen = ImageDataGenerator(...)` with stochastic augmentations (`rotation_range`, `zoom_range`, flips, brightness shifts). Do **not** compare those validation numbers directly against clean deterministic test splits or claim any historical metric as held-out test accuracy. For new deterministic test evaluations, use [scripts/evaluate_checkpoint.py](../../scripts/evaluate_checkpoint.py).

---

## 1. Protocol A1 — TF/Keras CNN Training Strategies (`d.zip`, 2,637 Train / 660 Val)

| Strategy | Folder | Backbone | Input | Optimizer | Val Acc | Binary AUC | Weighted F1 |
| :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| Baseline | `6 models normal training/cnn` | Custom CNN | 128 | SGD (Nesterov) | 86.36% | — | 0.86 |
| Baseline | `6 models normal training/desnet` | DenseNet201 | 224 | Adam → SGD | **89.39%** | — | 0.89 |
| Baseline | `6 models normal training/efficientnet` | EfficientNetB0 | 224 | SGD | 82.73% | — | 0.83 |
| Baseline | `6 models normal training/inception` | InceptionV3 | 299 | SGD (Nesterov) | 88.79% | — | 0.89 |
| Baseline | `6 models normal training/mobilenet` | MobileNetV3Large | 224 | Nadam | 88.33% | — | 0.88 |
| Baseline | `6 models normal training/resnet` | ResNet152 | 224 | Nadam | 82.58% | — | 0.83 |
| Fine-Tune | `5 model with finetune/cnn-ft` | EfficientNetB0 | 224 | AdamW | 85.76% | **0.9457** | 0.86 |
| Fine-Tune | `5 model with finetune/densnet-ft` | DenseNet201 | 224 | AdamW | 83.03% | 0.9180 | 0.83 |
| Fine-Tune | `5 model with finetune/efficient-ft` | EfficientNetB0 | 224 | AdamW | 85.15% | 0.9417 | 0.85 |
| Fine-Tune | `5 model with finetune/inception-ft` | InceptionV3 | 299 | AdamW | 81.06% | 0.9182 | 0.81 |
| Fine-Tune | `5 model with finetune/mobilenet-ft` | MobileNetV3Large | 224 | AdamW | **86.52%** | 0.9444 | 0.87 |
| FT + EarlyStop | `5 model with finetune early stopage/CNN-ft-e` | EfficientNetB0 | 224 | AdamW | 86.67% | — | 0.87 |
| FT + EarlyStop | `5 model with finetune early stopage/densenet-ft-e` | DenseNet201 | 224 | Adamax | 83.18% | — | 0.83 |
| FT + EarlyStop | `5 model with finetune early stopage/effficient-ft-e` | EfficientNetB0 | 224 | AdamW | 86.52% | — | 0.86 |
| FT + EarlyStop | `5 model with finetune early stopage/inception-ft-e` | InceptionV3 | 299 | Adamax | 79.09% | — | 0.79 |
| FT + EarlyStop | `5 model with finetune early stopage/Mobilenet-ft-e` | MobileNetV3Large | 224 | Nadam | **86.97%** | — | 0.87 |

---

## 2. Protocol A1 — Multi-Optimizer Matrix (`5 models with 4 optimizers/`, `d.zip`, 660 Val)

| Architecture | Input | Adamax | AdamW | Nadam | SGD | Best Optimizer |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Custom CNN** | 128×128 | **87.42%** | **87.42%** | 85.91% | 85.30% | Adamax / AdamW |
| **DenseNet201** | 224×224 | 89.39% | 88.33% | **89.85%** | 88.94% | Nadam |
| **EfficientNetB0** | 224×224 | 88.94% | **89.09%** | 88.94% | 88.64% | AdamW |
| **InceptionV3** | 299×299 | **88.48%** | 87.73% | 87.27% | 87.27% | Adamax |
| **MobileNetV3Large** | 224×224 | 87.27% | 87.42% | 85.91% | **88.48%** | SGD (`best_mobilenetv3large_model.keras`) |

---

## 3. Protocol A2 & A1 — Attention & Swin Variants (`CBAM and other/`, `d.zip`)

### 3A. Split A2 (70/30: 2,307 Train / 990 Val)
| Folder | Architecture | Val Acc | Macro AUC | Weighted F1 |
| :--- | :--- | :---: | :---: | :---: |
| `CBAM 87.47%` | `ViT-B/16` + `CBAMTokens` | 87.47% | 0.9577 | 0.88 |
| `CBAM 87.88%` | `ViT-B/16` + `CBAMTokens` | 87.88% | 0.9562 | 0.88 |
| `CBAM 88.22%` | `SkinViT224_CBAM` (`ViT-B/16` + `CBAMTokens`) | 88.18% | **0.9598** | 0.88 |
| `CBAM 88.48%` | `ViT-B/16` + `CBAMTokens` | 88.48% | 0.9592 | 0.89 |
| `CBAM 89.09%` | `ViT-B/16` + `CBAMTokens` | **89.09%** | 0.9579 | 0.89 |

### 3B. Split A1 (80/20: 2,637 Train / 660 Val)
| Folder | Architecture | Val Acc | Macro AUC | Weighted F1 |
| :--- | :--- | :---: | :---: | :---: |
| `resnet + CBAM 88.03%` | `ResNet50` + `CBAM` *(EMA: 74.09% / 0.8521)* | 88.03% | 0.9613 | 0.88 |
| `resnet + CBAM 89.85%` | `ResNet50` + `CBAM` (`layer3`/`layer4`) | 89.85% | 0.9699 | 0.90 |
| `resnet + CBAM 90.76%` | `ResNet50` + `CBAM` | **90.76%** | 0.9691 | 0.91 |
| `vit 88.94%` | `vit_base_patch4_224` (with fallback) | 88.94% | 0.9675 | 0.89 |
| `Swin  90.45%` | `swin_base_patch4_window7_224` | 90.45% | 0.9735 | 0.90 |
| `skin vit 90.76%` | `SkinViT224` (`vit_base_patch16_224`) | 90.76% | 0.9699 | 0.91 |
| `Swin + AMP 91.36%` | `swin_base_patch4_window7_224` + AMP + FocalLoss | 91.36% | 0.9757 | 0.91 |
| `Derma vit 91.97%` | `DermaViT224` (`vit_base_patch16_224`) | **91.97%** | **0.9781** | 0.92 |

---

## 4. Protocol A1 — Vision Transformer Progression (`VIT/`, 2,637 Train / 660 Val)

### 4A. Standard Binary Dataset (`d.zip`)
| Folder | Notebook | Model & Key Configuration | Val Acc | Macro AUC |
| :--- | :--- | :--- | :---: | :---: |
| `vit-87.42%` | `vit_enh.ipynb` | `vit_base_patch16_224`, BS=32, 8+20 ep, layer decay | 87.42% | 0.9461 |
| `vit-87.88%` | `vit.ipynb` | `mobilenet_v3_large` (saved `final_vit_pytorch.pt`) | 87.88% | 0.9542 |
| `vit-88.3%` | `vit (1).ipynb` | `vit_base_patch16_224` + `Adapter`, AMP | 88.03% | 0.9570 |
| `vit-89.09%` | `vit_enh.ipynb` | `vit_base_patch8_224`, BS=16, 8+18 ep | 89.09% | 0.9720 |
| `vit-89.39%` | `vit.ipynb` | `vit_base_patch16_224` + `Adapter`, Phase 2 continued | 89.39% | 0.9680 |
| `vit-89.55%` | `vit__8.ipynb` | `vit_base_patch8_224`, BS=32, 8+18 ep | 89.55% | 0.9687 |
| `vit-90.15%` | `vit.ipynb` | `vit_base_patch16_224`, BS=32, 8+18 ep | 90.15% | 0.9708 |
| `vit-90.30%` | `vit.ipynb` | `vit_base_patch16_224`, 2-phase (`2e-4 -> 1e-5`) | 90.30% | 0.9719 |
| `vit-90.45%` | `vit_large.ipynb` | `vit_large_patch16_224`, `OneCycleLR`, SWA, MixUp/CutMix | 90.45% | 0.9615 |
| `vit-90.61%` | `vit_enh.ipynb` | `vit_base_patch16_224`, BS=8, 8+18 ep | 90.61% | **0.9781** |
| `vit-90.91%` | `vit.ipynb` | `vit_base_patch16_224`, BS=4, 8+18 ep | 90.91% | 0.9749 |
| `vit-91.21%` | `vit.ipynb` | `vit_base_patch16_224`, `OneCycleLR`, MixUp, LS=0.1 | 91.21% | 0.9742 |
| `vit-91.36%` | `vit_enh.ipynb` | ViT + `CosineAnnealingLR`, MixUp/CutMix, EMA | 91.36% | 0.9704 |
| `vit-91.52%` | `vit_enh.ipynb` | `vit_base_patch16_224`, BS=16, 8+18 ep | 91.52% | 0.9769 |
| `vit-91.52%-variant` | `vit__8.ipynb` | ViT + `FocalLoss`, `CosineAnnealingLR`, LLRD, EMA | 91.52% | 0.9716 |
| `vit-91.82%` | `vit_enh.ipynb` | ViT, BS=24, 8+24 ep, `OneCycleLR`/Cosine, SWA | 91.82% | 0.9759 |
| `vit-92.12%` | `vit.ipynb` | `vit_base_patch16_224`, BS=32, 8+18 ep | 92.12% | 0.9777 |
| `vit-92.58%` | `vit_enh.ipynb` | ViT, BS=24, 8+30 ep, `OneCycleLR`, SWA, MixUp/CutMix | **92.58%** | 0.9770 |

### 4B. Preprocessed / Edited Binary Dataset (`edited.zip`) & `vit-97.70%`
| Folder | Notebook | Dataset | Key Configuration | Val Acc | Macro AUC |
| :--- | :--- | :---: | :--- | :---: | :---: |
| `vit-94.70%` | `inception_enh.ipynb` | `edited.zip` | `vit_base_patch16_224`, BS=32, 11+21 ep | 94.70% | 0.9925 |
| `vit-95.45%` | `vit_enh.ipynb` | `edited.zip` | `vit_base_patch8_224`, BS=8, 11+21 ep | 95.45% | 0.9903 |
| `vit-95.76%` | `inception_enh.ipynb` | `edited.zip` | `vit_base_patch16_224`, BS=32, 8+18 ep | 95.76% | **0.9937** |
| `vit-96.06%` | `vit.ipynb` | `edited.zip` | `vit_base_patch16_224`, warmup+cosine, MixUp, LS=0.1 | 96.06% | 0.9924 |
| `vit-94.70%` | `vit_enh.ipynb` | `edited.zip` | ViT, BS=24, 8+30 ep, `OneCycleLR`, SWA, MixUp/CutMix | **96.21%** | 0.9932 |
| `vit-97.70%` | *(none; 4 PNG plots)* | *Unverified* | 26 epochs; confusion matrix `348 TP / 12 FP` benign, `297 TP / 3 FN` malignant (`645/660 = 97.73%`) | **97.70%** *(plot: 97.73%)* | 0.999 *(per-class ROC plot)* |

---

## 5. Protocol B — 14-Class Scaled Experiments (`37k dataset train models/`, `n.zip`, 29,322 Train / 7,334 Val)

All 6 experiments train `vit_base_patch16_224` (`IMG_SIZE=224`, `BATCH_SIZE=32`, `AdamW` with `BACKBONE_LR=1e-5`, `HEAD_LR=2e-4`, `CosineAnnealingLR`, `WeightedRandomSampler`):

| Folder | Notebook | Epochs | Best Val Acc | Macro AUC | Macro Avg (P / R / F1) | Weighted Avg (P / R / F1) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `89.86% 37k` | `skin_meta.ipynb` | 9 | 89.86% | 0.9906 | 0.90 / 0.91 / 0.91 | 0.90 / 0.90 / 0.90 |
| `90.56% 37k` | `vit_aug_algo.ipynb` | 11 | 90.56% | 0.9909 | 0.91 / 0.91 / 0.91 | 0.91 / 0.91 / 0.91 |
| `90.67% 37k` | `vit_algo.ipynb` | 12 | 90.67% | **0.9924** | 0.91 / 0.92 / 0.91 | 0.91 / 0.91 / 0.91 |
| `90.76% 37k` | `vit.ipynb` | 13 | 90.76% | 0.9915 | 0.91 / 0.91 / 0.91 | 0.91 / 0.91 / 0.91 |
| `91.04% 37k` | `meta_vit_fun.ipynb` | 15 | 91.04% | 0.9918 | 0.91 / 0.92 / 0.91 | 0.91 / 0.91 / 0.91 |
| `91.11% 37k` | `meta_vit.ipynb` | 14 | **91.11%** | 0.9915 | 0.92 / 0.92 / 0.92 | 0.91 / 0.91 / 0.91 |
