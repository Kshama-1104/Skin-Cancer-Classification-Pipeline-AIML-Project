# Reproducibility Guide & Experiment Reporting Template

This guide defines the complete experimental specification required to reproduce existing runs and standardize future research contributions.

---

## 1. Reproducibility Checklist (Baseline Verified Parameters)

| Factor | Binary Track (`d.zip` / `edited.zip`) | 14-Class ViT Track (`n.zip`) | Hybrid HPO (`Untitled0.ipynb`) |
| :--- | :--- | :--- | :--- |
| **Dataset Source & Availability** | External Google Drive (`d.zip` / `edited.zip`), 3,297 images | External Google Drive (`n.zip`), 36,656 images | External Google Drive (`n.zip`), 36,656 images |
| **Dataset Split** | `80/20` (`2,637` train / `660` val) or `70/30` (`2,307` / `990` in Token-CBAM) | `29,322` train / `7,334` val (~80/20) | `3,000`-image random search subset → `36,656` full eval |
| **Random Seed** | `SEED = 42` (or `SPLIT_SEED` in Token-CBAM runs) | `SEED = 42` | `SEED = 42` |
| **Preprocessing** | ImageNet mean/std `[0.485,0.456,0.406] / [0.229,0.224,0.225]` (PyTorch) or `[0,1]` rescale (Keras) | ImageNet mean/std normalization | CIELAB CLAHE + color jitter + blur + unsharp + noise |
| **Image Resolution** | `224×224` (`128×128` Custom CNN, `299×299` InceptionV3) | `224×224` | Native image resolution |
| **Model Architecture** | `DenseNet201`, `EfficientNetB0`, `InceptionV3`, `MobileNetV3Large`, `ResNet50/152`, `ViT`, `Swin` | `timm` `vit_base_patch16_224` + `Dropout(0.1)` head | N/A (image enhancement search) |
| **Pretrained Weights** | ImageNet-1K (`pretrained=True` / `weights='imagenet'`) | ImageNet-1K (`pretrained=True`) | N/A |
| **Optimizer** | `AdamW`, `Nadam`, `Adamax`, `RMSprop` (TF), or `SGD` | `AdamW` (differential LR groups) | `PSO -> GWO -> WOA -> GA -> HHO` |
| **Learning Rate** | Two-stage: Head `1e-4`–`2e-3`, Finetune `1e-5`–`1e-4` | `BACKBONE_LR = 1e-5`, `HEAD_LR = 2e-4` | Search hyperparams: `w=0.7, c1=c2=1.5, cr=0.75, mr=0.08` |
| **Scheduler** | `ReduceLROnPlateau`, `OneCycleLR`, or `CosineAnnealingLR` | `CosineAnnealingLR` (`T_max=EPOCHS`, `eta_min=1e-7`) | Linearly decreasing `a = 2*(1 - it/max_iter)` |
| **Batch Size** | `4`, `8`, `12`, `16`, `24`, or `32` (notebook-specific) | `32` | `POP_SIZE = 12`, `NUM_WORKERS = 6` |
| **Epochs** | Typically `8+18`, `8+24`, `8+30`, or `12+48` | `9`, `11`, `12`, `13`, `14`, or `15` | `MAX_ITER = 8` |
| **Loss Function** | Cross-Entropy, `LabelSmoothingCrossEntropy`, or `FocalLoss` | `CrossEntropyLoss` | Weighted relative gain (`0.45*Ent + 0.30*Cont + 0.25*Edge`) |
| **Augmentation** | `RandomResizedCrop`, flips, rotation, MixUp (`0.2–0.3`), CutMix (`1.0`) | `RandomResizedCrop(scale=(0.8, 1.0))` | Evaluated deterministically |
| **Checkpoint Selection** | Best validation accuracy or lowest validation loss | Best validation accuracy | Highest `fitness_full` among top-3 subset candidates |
| **Validation Metrics** | Val Acc, Precision, Recall, F1, Macro/Binary ROC-AUC | Val Acc, Classification Report, Macro AUC | `fitness_subset`, `fitness_full`, `SSIM`, `PSNR` |
| **Hardware / Runtime** | Google Colab GPU (CUDA) | Google Colab GPU (~1,000–1,097 s/epoch) | Google Colab CPU/Multiprocessing (~9.25 min apply) |
| **Software Dependencies** | PyTorch, `timm`, TF/Keras, scikit-learn, OpenCV | PyTorch, `timm`, scikit-learn, matplotlib, seaborn | OpenCV, `scikit-image`, Pillow, NumPy, tqdm |

---

## 2. Known Reproducibility Gaps

1. **External Data:** `d.zip`, `edited.zip`, and `n.zip` are not hosted in the repository (see [Dataset Manifest](../research/dataset-manifest.md)). Exact `edited.zip` generation steps are not documented inside `VIT/vit-94.70%`–`vit-96.06%`.
2. **Missing Peak-Run Notebook:** `VIT/vit-97.70%/` lacks a training `.ipynb` file (only 4 PNG plots were ever committed in `7494be6c`).
3. **No Held-Out Test Split in Historical Runs:** All `81` notebooks evaluate on `val` splits used for checkpoint selection (`17` TF notebooks also enabled augmentations in `val_gen`). Use `split_dataset.py --test-ratio 0.15` + [scripts/evaluate_checkpoint.py](../../scripts/evaluate_checkpoint.py) for new held-out test evaluations.

---

## 3. Experiment Reporting Template (For Future Contributions)

Copy this template into notebook Markdown Cell 0 or an experiment PR/commit summary:

```markdown
## Experiment Metadata
- **Experiment ID / Directory:**
- **Author & Date:**
- **Dataset & Version:** (e.g., ISIC-2019 / HAM10000 / custom archive + SHA/date)
- **Split Protocol:** (Train / Val / Test sample counts, patient-level stratification y/n, random seed)
- **Preprocessing & Enhancement:** (Resize, normalization, CLAHE/metaheuristic params if used)
- **Augmentation:** (Transforms, MixUp/CutMix probabilities)
- **Architecture & Pretrained Weights:** (Exact `timm` / `torchvision` / `keras` model ID)
- **Optimizer, LR & Scheduler:**
- **Loss Function & Class Balancing:**
- **Batch Size, Epochs & Precision:** (FP32 / AMP FP16)
- **Hardware & Runtime:** (GPU model, wall-clock time)

## Verified Results
- **Validation Accuracy / Macro F1 / Macro ROC-AUC:**
- **Held-Out Test Accuracy / Macro F1 / Macro ROC-AUC:** (if applicable)
- **Saved Artifacts:** (Notebook path, plots, checkpoint path or external link)
```
