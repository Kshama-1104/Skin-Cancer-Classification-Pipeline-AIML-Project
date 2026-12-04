# Research Methodology

The experimental program investigates automated skin lesion classification across five structured tracks designed to isolate the effects of transfer learning, optimizer choice, attention gating, transformer tokenization, regularization, and image enhancement.

---

## Experimental Tracks

1. **Track 1 — CNN Baselines, Fine-Tuning & Early Stopping (TF/Keras):**
   - Evaluates standard convolutional backbones (`Custom CNN`, `DenseNet201`, `EfficientNetB0`, `InceptionV3`, `MobileNetV3Large`, `ResNet152`) on the binary 3,297-image dataset (`80/20` split).
   - Compares frozen-prefix training against two-stage fine-tuning (`Phase 1` head warmup + `Phase 2` backbone unfreezing with `MixUp` and `AdamW`) and `EarlyStopping` patience regularization.
2. **Track 2 — Multi-Optimizer Matrix (20 Configurations, TF/Keras):**
   - Tests five architectures (`Custom CNN`, `DenseNet201`, `EfficientNetB0`, `InceptionV3`, `MobileNetV3Large`) across four optimizers (`Adamax`, `AdamW`, `Nadam`, `SGD` with Nesterov momentum) to measure convergence sensitivity.
3. **Track 3 — Attention Mechanisms & Hierarchical Transformers (PyTorch):**
   - Evaluates channel + spatial attention (`CBAM` on `ResNet50` under `80/20` split; token-adapted `CBAMTokens` on `ViT-B/16` under `70/30` split), alongside `swin_base_patch4_window7_224` (with/without AMP + `FocalLoss`) and `DermaViT224`/`SkinViT224` configurations.
4. **Track 4 — Progressive Vision Transformer Optimization (PyTorch):**
   - Systematically explores patch size (`16×16` vs. `8×8`), model capacity (`ViT-Base` vs. `ViT-Large`), bottleneck `Adapter` layers, learning rate schedules (`ReduceLROnPlateau`, `OneCycleLR`, `CosineAnnealingLR` + linear warmup), regularization (`MixUp`, `CutMix`, `LabelSmoothingCrossEntropy`, `FocalLoss`, `Dropout`), weight averaging (`EMA`, `SWA`), `WeightedRandomSampler`, and enhanced dataset inputs (`edited.zip`).
5. **Track 5 — Scaled 14-Class ViT & Metaheuristic Enhancement (PyTorch + OpenCV):**
   - Optimizes 11 image enhancement parameters via sequential `PSO -> GWO -> WOA -> GA -> HHO` over a no-reference quality objective, and trains `vit_base_patch16_224` on the 36,656-image, 14-class corpus using differential learning rates (`BACKBONE_LR = 1e-5`, `HEAD_LR = 2e-4`), `CosineAnnealingLR`, and `WeightedRandomSampler`.

---

## Evaluation Protocol & Reporting Discipline

- **Validation-Split Evaluation:** Every executed historical notebook evaluates its final or best-checkpoint model on the `val` split (`660` or `990` samples for binary; `7,334` samples for 14-class), and `17` TF/Keras notebooks applied stochastic augmentations inside `val_gen`. **No separate held-out test set** exists in the historical notebooks.
- **Independent Held-Out Test Protocol (Added):** For new experiments, generate an isolated 3-way split via [split_dataset.py](../../skin%20cancer%20metaheriquest/d1/split_dataset.py) (`--train-ratio 0.70 --val-ratio 0.15 --test-ratio 0.15 --seed 42`) and evaluate frozen models with zero test-time augmentations via [scripts/evaluate_checkpoint.py](../../scripts/evaluate_checkpoint.py).
- **Release Readiness Effect:** Because checkpoint selection and historical metric reporting share the same validation split, historical accuracies must strictly be labeled **validation benchmarks**, never test accuracy.
- **Metrics Collected:** Validation accuracy (`accuracy_score`), per-class precision/recall/F1 (`classification_report`), confusion matrices, Binary ROC-AUC (TF/Keras fine-tuning notebooks) or Macro One-vs-Rest ROC-AUC (`roc_auc_score` in PyTorch notebooks).
- **Non-Mixing Rule:** Results from `80/20` (`660` val) vs. `70/30` (`990` val) splits, `d.zip` vs. `edited.zip` inputs, and binary (`2`-class) vs. `n.zip` (`14`-class) tasks are reported in separate tables and never combined into a single aggregate score.
