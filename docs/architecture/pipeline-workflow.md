# Pipeline Workflow

This document traces the operational data flow from raw image directories to validation plots and local Flask inference.

---

## 1. Dataset Preparation & Enhancement Flow

```mermaid
flowchart LR
    Src["Source Class Folders<br/>(train/val or single root)"] --> Split["split_dataset.py<br/>(80/20 default, seed=42)"]
    Src --> Search["Untitled0.ipynb<br/>Subset Search (3,000 imgs)"]
    Search -->|"Top-3 Full Eval (36,656 imgs)"| Best["best_from_full.json<br/>(11 enhancement params)"]
    Best --> Apply["a2/vit_aug.ipynb<br/>Multiprocessing Enhancement"]
    Apply --> Preview["Cell 1 Quality Audit<br/>SSIM, PSNR, Entropy, Edge -> preview_metrics.csv"]
    Apply --> ZipOut["Enhanced Dataset Archive<br/>(skin_lesion_dataset_enhanced.zip)"]
```

- **Local Splitting:** [split_dataset.py](../../skin%20cancer%20metaheriquest/d1/split_dataset.py) reads `.png`, `.jpg`, `.jpeg` files per class directory, shuffles with `random.seed(42)`, and copies into `train/<class>` and `val/<class>`.
- **Batch Enhancement:** [vit_aug.ipynb](../../skin%20cancer%20metaheriquest/a2/vit_aug.ipynb) reads all 36,656 images from `/content/drive/MyDrive/n.zip`, applies the 6-stage deterministic transformation pipeline (LAB CLAHE blend, color jitter blend, Gaussian blur, unsharp masking, unsharp blend, additive Gaussian noise), and writes JPEG (`quality=95`) or PNG outputs while preserving folder hierarchy.

---

## 2. Training & Validation Loop Patterns

Two main training patterns appear across the notebooks:

### Pattern A: Two-Stage Transfer Learning (Binary `d.zip` / `edited.zip`)
1. **Stage 1 (Head Warmup, typically 8–12 epochs):** Freeze pretrained backbone parameters; train only the newly initialized classification head (and `Adapter` or `CBAMTokens` layers where present) with higher learning rate (`1e-4` to `1e-3`).
2. **Stage 2 (Fine-Tuning, typically 18–48 epochs):** Unfreeze full backbone or trailing layers/blocks; train with reduced LR (`1e-5` to `1e-4`), optionally using layer-wise LR decay, `MixUp` (`alpha=0.2`–`0.3`), `CutMix` (`alpha=1.0`), `LabelSmoothing` (`0.05`–`0.1`), `FocalLoss`, `OneCycleLR` / `CosineAnnealingLR` / `ReduceLROnPlateau`, and `EMA` or `SWA`.
3. **Checkpoint & Eval:** Reload best validation checkpoint and compute final validation accuracy, `classification_report`, confusion matrix heatmap, and ROC curves.

### Pattern B: Single-Phase Differential LR (14-Class `n.zip`)
1. **Model:** `timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=14)` with `Dropout(0.1)` head wrapper.
2. **Class Balancing:** `WeightedRandomSampler` computed from per-class inverse frequencies across the 29,322 training images.
3. **Differential Optimizer:** `AdamW` with `BACKBONE_LR = 1e-5` and `HEAD_LR = 2e-4`, scheduled via `CosineAnnealingLR` (`T_max = EPOCHS`, `eta_min = 1e-7`).
4. **Overfit Guard:** Tracks `train_acc - val_acc` gap with `EARLYSTOP_PATIENCE = 3` after `MIN_EPOCHS_BEFORE_STOP = 5`.

---

## 3. Inference & Export Workflow

```mermaid
flowchart LR
    CKPT["PyTorch state_dict (.pt)"] -->|"--preset or build_model()"| EX["export_to_torchscript.py<br/>torch.jit.trace(model, dummy)"]
    EX --> TS["model_scripted.pt"]
    TS -->|"MODEL_PATH=model_scripted.pt"| SRV["server.py (Flask, port 8000)<br/>PIL Resize(224) + ImageNet Norm"]
    CKPT -->|"timm vit_base_patch16_224"| VAR["d1/d2/d5/df app.py<br/>(Flask, port 5000/5001)"]
    IMG["User Image Upload<br/>(multipart or base64 JSON)"] --> SRV & VAR
    SRV & VAR --> JSON["JSON Response<br/>predicted_index / class / confidence / risk"]
```
