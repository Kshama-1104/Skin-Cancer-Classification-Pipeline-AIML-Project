# Changelog

All notable repository-level changes will be documented in this file.

## [Unreleased] — Phase 1: Repository Audit & Documentation Reconstruction

### Added
- [CONTRIBUTING.md](CONTRIBUTING.md) with repository-aligned contribution guidelines.
- [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) (Contributor Covenant v2.1).
- [SECURITY.md](SECURITY.md) covering checkpoint deserialization, Flask debug mode warnings, and private vulnerability reporting.
- [CHANGELOG.md](CHANGELOG.md) to track repository updates.
- [.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md) and YAML issue forms ([bug_report.yml](.github/ISSUE_TEMPLATE/bug_report.yml), [feature_request.yml](.github/ISSUE_TEMPLATE/feature_request.yml)).

### Changed
- Reconstructed [README.md](README.md) from a complete audit of all 78 notebooks, Python scripts, JSON artifacts, and checkpoints:
  - Corrected dataset class taxonomy for the 36,656-image 14-class corpus (`AK`, `BCC`, `BKL`, `Chickenpox`, `Cowpox`, `DF`, `HFMD`, `Healthy`, `MEL`, `Measles`, `Monkeypox`, `NV`, `SCC`, `VASL`).
  - Corrected architecture and optimizer benchmark tables (`Custom CNN`, `DenseNet201`, `EfficientNetB0`, `InceptionV3`, `MobileNetV3Large`, `ResNet152`, `ResNet50+CBAM`, `ViT+CBAMTokens`, `Swin+AMP`, and `ViT` iterations).
  - Documented verified Macro/Binary ROC-AUC values and clearly labeled all notebook metrics as validation split evaluations.
  - Documented the hybrid `PSO -> GWO -> WOA -> GA -> HHO` image enhancement HPO pipeline and no-reference quality fitness function.
  - Documented verified research publication details (Springer LNEE Vol. 1654), under-review manuscript status, and patent application status notice.
  - Fixed CLI usage instructions for `split_dataset.py`, `export_to_torchscript.py`, and `server.py`, and noted missing `LICENSE` file and missing `.ipynb` source for `VIT/vit-97.70%/`.

## [Baseline History] — Research & Deployment Milestones (from Git History)
- **Dataset & Metaheuristic HPO:** Implemented stratified splitting (`split_dataset.py`) and hybrid `PSO+GWO+WOA+GA+HHO` enhancement search (`skin cancer metaheriquest/`).
- **CNN & Optimizer Benchmarks:** Completed baseline, fine-tuning, early-stopping, and 20-configuration optimizer experiments (`6 models normal training/`, `5 model with finetune/`, `5 model with finetune early stopage/`, `5 models with 4 optimizers/`).
- **Attention & Transformer Experiments:** Implemented `ResNet50+CBAM`, `ViT+CBAMTokens`, `Swin+AMP`, `ViT` progression (`VIT/`), and 14-class `ViT` runs (`37k dataset train models/`).
- **Inference & Web UI Prototypes:** Added CLI prediction utilities (`skin cancer checker/`), TorchScript converter (`export_to_torchscript.py`), and Flask web apps (`skin cancer deploy web page/`).
