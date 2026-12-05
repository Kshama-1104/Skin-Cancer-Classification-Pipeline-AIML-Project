# Documentation Hub

Welcome to the documentation for **Skin Cancer Classification Pipeline**. This directory organizes system architecture, research protocols, experimental benchmarks, reproduction guides, and developer workflows into focused reference documents.

---

## Navigation by Role

### For Researchers & Reviewers
- [Research Methodology](research/research-methodology.md) — Controlled experimental design across 5 training tracks
- [Research Contributions](research/research-contributions.md) — Literature baselines vs. verified project contributions
- [Dataset Protocols](research/dataset-protocols.md) — Binary (`3,297`) and 14-class (`36,656`) splits, labels, and class distributions
- [Dataset Manifest](research/dataset-manifest.md) — Availability, provenance, checksums, and external dataset workflow
- [Experimental Results](research/experimental-results.md) — Complete validated results across all 78 experiment files
- [Publications](research/publications.md) — Published Springer LNEE book chapter & under-review manuscript
- [Patent Application](research/patent-application.md) — Patent application scope and status notice

### For ML Engineers & Practitioners
- [System Architecture](architecture/system-architecture.md) — End-to-end architecture and component boundaries
- [Pipeline Workflow](architecture/pipeline-workflow.md) — Data splitting, enhancement, training, evaluation, and export flows
- [Model Architectures](architecture/model-architectures.md) — CNNs, ResNet+CBAM, ViT+CBAMTokens, Swin, and ViT variants
- [Hybrid Optimization](architecture/hybrid-optimization.md) — Sequential `PSO -> GWO -> WOA -> GA -> HHO` image enhancement HPO
- [Installation Guide](guides/installation.md) — Environment setup for notebooks and local inference
- [Dataset Setup](guides/dataset-setup.md) — Directory structure, `split_dataset.py`, and Colab archive configuration
- [Training Guide](guides/training.md) — Running each experimental track
- [Evaluation Guide](guides/evaluation.md) — Interpreting metrics, ROC curves, confusion matrices, and preview CSVs
- [Inference Guide](guides/inference.md) — TorchScript export, Flask REST servers, and CLI predictors
- [Platform API Guide](guides/platform-api.md) — FastAPI `/api/v1` SaaS & Research API, API keys, Docker Compose & OpenAPI
- [Reproducibility Guide](guides/reproducibility.md) — Complete reproduction specification & experiment reporting template

### For Contributors & Maintainers
- [Project Structure](development/project-structure.md) — Directory-by-directory inventory of the repository
- [Coding Standards](development/coding-standards.md) — Python style, notebook hygiene, and direct-to-`main` commit rules
- [Testing & Validation](development/testing.md) — Lightweight syntax, link, YAML, and CI checks
- [Releases & Versioning](development/releases.md) — Semantic Versioning policy, roadmap, and release readiness
- [Troubleshooting](development/troubleshooting.md) — Known issues (`.keras` / TF 2.10, `state_dict` loading, CLI flags)
- [Contributing Guidelines](../CONTRIBUTING.md) | [Security Policy](../SECURITY.md) | [Code of Conduct](../CODE_OF_CONDUCT.md)
