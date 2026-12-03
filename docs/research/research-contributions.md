# Research Contributions

This document separates standard algorithms from the academic literature from the genuine engineering, integration, and empirical contributions implemented in this repository.

---

## Literature Algorithms Used (Not Claimed as Inventions)

- **Backbones:** ResNet (`ResNet50`, `ResNet152`), DenseNet (`DenseNet201`), EfficientNet (`EfficientNetB0`), Inception (`InceptionV3`), MobileNet (`MobileNetV3Large`), Vision Transformer (`ViT-Base`, `ViT-Large`), Swin Transformer (`swin_base_patch4_window7_224`).
- **Attention & Losses:** Convolutional Block Attention Module (CBAM — Woo et al., arXiv:1807.06521), Focal Loss, Label Smoothing Cross-Entropy, MixUp, CutMix, Stochastic Weight Averaging (SWA), Sharpness-Aware Minimization (SAM).
- **Image Enhancement & Metaheuristics:** CIELAB CLAHE, Gaussian Blur, Unsharp Masking, Particle Swarm Optimization (PSO), Grey Wolf Optimizer (GWO), Whale Optimization Algorithm (WOA), Genetic Algorithm (GA), Harris Hawks Optimization (HHO).

---

## Genuine Project Contributions Verified in Codebase

1. **Sequential Five-Operator Hybrid Enhancement Search (`PSO -> GWO -> WOA -> GA -> HHO`):**
   - Formulated an 11-parameter dermatological image enhancement search space combining LAB-space CLAHE (`clahe_prob`, `clahe_clip`, `clahe_tile`), color jitter (`brightness`, `contrast`, `saturation`, `hue`), Gaussian blur, unsharp masking, and controlled noise.
   - Designed a two-stage subset-search (`3,000` images) and full-corpus (`36,656` images) verification workflow optimizing a weighted no-reference quality objective (Shannon entropy `0.45`, grayscale contrast std `0.30`, Sobel edge magnitude `0.25`) in [Untitled0.ipynb](../../skin%20cancer%20metaheriquest/Untitled0.ipynb) and applying it offline in [vit_aug.ipynb](../../skin%20cancer%20metaheriquest/a2/vit_aug.ipynb).

2. **Token-Adapted CBAM Integration for Vision Transformers (`CBAMTokens`):**
   - Adapted convolutional 2D CBAM into `ChannelAttentionToken` (MLP channel gating) and `SpatialAttentionToken` (`Conv1d` across token sequences) inside `ViTWithTokenCBAM` (`CBAM and other/CBAM 87.47%`–`89.09%`), alongside empirical comparisons against 2D `ResNet50 + CBAM` variants (`88.03%`–`90.76%`).

3. **Multi-Regime CNN & Optimizer Benchmarking:**
   - Conducted systematic comparative experiments across baseline CNNs, two-stage fine-tuning, early stopping, and a 20-configuration optimizer matrix (`Adamax`, `AdamW`, `Nadam`, `SGD`) on identical `80/20` binary splits (`660` validation images).

4. **Progressive Vision Transformer Regularization & Scaling:**
   - Evaluated patch granularity (`patch8` vs. `patch16`), residual bottleneck `Adapter` tuning, `OneCycleLR` vs. `CosineAnnealingLR` + warmup, `SWA`/`EMA`, and enhanced datasets (`edited.zip` raising validation accuracy from `92.58%` on `d.zip` to `96.21%` on `edited.zip`, and `97.70%` / `97.73%` in plot-only `vit-97.70%`).
   - Scaled differential-LR `ViT-B/16` with `WeightedRandomSampler` to the imbalanced 14-class, `36,656`-image dataset (`91.11%` validation accuracy, `0.9915` Macro AUC).

5. **Local Inference Tooling:**
   - Built `export_to_torchscript.py` and multiple Flask inference interfaces (`server.py`, `d1/`, `d2/`, `d5/`, `df/`) to demonstrate local binary skin-lesion prediction.
