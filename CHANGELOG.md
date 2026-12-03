# Changelog

All notable repository-level changes are documented in this file.

## [Unreleased] — Open-Source Engineering, Modular Docs & CI Upgrade

### Added
- Created structured `docs/` documentation hub ([docs/README.md](docs/README.md)):
  - Architecture: [system-architecture.md](docs/architecture/system-architecture.md), [pipeline-workflow.md](docs/architecture/pipeline-workflow.md), [model-architectures.md](docs/architecture/model-architectures.md), [hybrid-optimization.md](docs/architecture/hybrid-optimization.md).
  - Research: [research-methodology.md](docs/research/research-methodology.md), [dataset-protocols.md](docs/research/dataset-protocols.md), [experimental-results.md](docs/research/experimental-results.md), [research-contributions.md](docs/research/research-contributions.md), [publications.md](docs/research/publications.md), [patent-application.md](docs/research/patent-application.md).
  - Guides: [installation.md](docs/guides/installation.md), [dataset-setup.md](docs/guides/dataset-setup.md), [training.md](docs/guides/training.md), [evaluation.md](docs/guides/evaluation.md), [inference.md](docs/guides/inference.md), [reproducibility.md](docs/guides/reproducibility.md).
  - Development: [project-structure.md](docs/development/project-structure.md), [coding-standards.md](docs/development/coding-standards.md), [testing.md](docs/development/testing.md), [troubleshooting.md](docs/development/troubleshooting.md).
- Added [scripts/validate_repo.py](scripts/validate_repo.py) and [.github/workflows/ci.yml](.github/workflows/ci.yml) for lightweight Python syntax, YAML, Mermaid, and Markdown link validation.
- Added [.github/ISSUE_TEMPLATE/experiment_proposal.yml](.github/ISSUE_TEMPLATE/experiment_proposal.yml), [.github/ISSUE_TEMPLATE/reproducibility_issue.yml](.github/ISSUE_TEMPLATE/reproducibility_issue.yml), and [.github/ISSUE_TEMPLATE/config.yml](.github/ISSUE_TEMPLATE/config.yml).

### Changed
- Rebuilt [README.md](README.md) with centered project identity, verified repository badges, concise summaries linking into `docs/`, and genuine `VIT/vit-97.70%/` confusion-matrix/ROC verification plots.
- Upgraded [CONTRIBUTING.md](CONTRIBUTING.md) with language policy, research-integrity rules, notebook/checkpoint standards, direct-to-`main` maintainer workflow, and 4 contributor templates.
- Upgraded [SECURITY.md](SECURITY.md) with detailed `torch.load`, Flask `debug=True`/`0.0.0.0`, upload-size/path-handling, external weight fetching, and clinical disclaimer guidance.
- Expanded [.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md) with research rationale, protocol changes, evidence, and security sections.

## [2026-12-03] — Initial Audit & Documentation Reconstruction (`0471d6f`)
- Completed full audit of all 78 experiment files, Python scripts, JSON/ZIP artifacts, and checkpoints; reconstructed `README.md` and added initial `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `CHANGELOG.md`, and `.github/` templates.

## [Baseline History] — Research & Deployment Milestones (from Git History)
- **Dataset & Metaheuristic HPO:** Stratified splitting (`split_dataset.py`) and hybrid `PSO+GWO+WOA+GA+HHO` enhancement search (`skin cancer metaheriquest/`).
- **CNN & Optimizer Benchmarks:** Baseline, fine-tuning, early-stopping, and 20-configuration optimizer matrix runs.
- **Attention & Transformer Experiments:** `ResNet50+CBAM`, `ViT+CBAMTokens`, `Swin+AMP`, `VIT/` progression, and 14-class `ViT` runs (`37k dataset train models/`).
- **Inference & Web UI Prototypes:** CLI prediction scripts (`skin cancer checker/`), TorchScript converter, and Flask web apps (`skin cancer deploy web page/`).
