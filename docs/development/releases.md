# Release Strategy, Development Timeline & Governance

This document defines Semantic Versioning rules, the chronological project development timeline (preserved via historical Git milestone tags), official GitHub Releases starting at `v1.0.0`, and asset verification policies for **Skin Cancer Classification Pipeline**.

> **Current Release Status:** **`v1.0.0 — Initial Research Release`** is published as the first official stable GitHub Release (`2026-12-04`, commit `f14e1b56faa67d239a5ffc6d1bebf498030bab8d`): [`releases/tag/v1.0.0`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/releases/tag/v1.0.0). Earlier research phases (`2025-10-03` – `2026-02-25`) are preserved in Git history via **annotated historical milestone tags (`milestone/*`)** rather than retroactive `v0.x` GitHub Releases.

---

## 1. Historical Git Milestone Tags vs. Official GitHub Releases

This repository cleanly separates **historical research checkpoints** from **published software releases**:

- **Historical Git Milestone Tags (`milestone/*`):** Annotated Git tags pointing directly to verified original commits from **October 2025 through February 2026**. They communicate the genuine chronological evolution of the project in Git history without backdating release timestamps, inverting release feeds above `v1.0.0`, failing `v*` SemVer CI checks on pre-validator commits, or presenting pre-hardening/unlicensed prototypes as stable releases. **No separate GitHub Releases are published for `milestone/*` tags.**
- **Official GitHub Releases (`v1.0.0` onward):** Published releases starting at `v1.0.0` (`2026-12-04`), packaged with Apache-2.0 licensing (`LICENSE` + `NOTICE`), repository validation checks, security-hardened inference scripts, downloadable TorchScript artifacts (`scripted_mobilenet_v3.pt`), and SHA-256 checksums.

---

## 2. Chronological Project Development Timeline

All commit hashes, author timestamps, and artifact summaries below are verified directly from Git commit history (`9c217017` through `f14e1b56`).

| Milestone / Release | Git Tag | Target Commit SHA (Full) | Original Commit Date | Work Actually Introduced | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Workspace Initialization** *(untagged foundation)* | — | [`9c217017540197bb75ea3d178f49570a43359733`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/commit/9c217017540197bb75ea3d178f49570a43359733) | `2025-10-03` (`9c217017`–`ffa67384` to `2025-10-10`) | Initial `.gitignore`, `used dataset/.gitkeep`, architecture SVGs (`assets/`), and initial interactive 2-way `split_dataset.py`. | Git History |
| **Hybrid Metaheuristic HPO** | [`milestone/2025-11-04-metaheuristic-hpo`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/tree/milestone/2025-11-04-metaheuristic-hpo) | [`dd67be13242922168e6b33a87c0f3dcc5cf300af`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/commit/dd67be13242922168e6b33a87c0f3dcc5cf300af) | `2025-11-04 16:30:00 +0530` | Sequential `PSO -> GWO -> WOA -> GA -> HHO` 11-parameter image enhancement search (`Untitled0.ipynb`), HPO archives (`hpo_best_image_enhancement.json`), convergence notebooks (`a1/`), and batch augmentation (`a2/vit_aug.ipynb`). | Historical Git Tag |
| **CNN Baselines & 20-Config Optimizer Matrix** | [`milestone/2025-12-20-cnn-benchmarking`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/tree/milestone/2025-12-20-cnn-benchmarking) | [`a7e0e827d438b9f9cba7d1e60aa2c5ea85aec838`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/commit/a7e0e827d438b9f9cba7d1e60aa2c5ea85aec838) | `2025-12-20 15:10:00 +0530` | `25` commits spanning `6` baseline TF/Keras CNNs, fine-tuning (`MixUp`/`AdamW`), EarlyStopping, `20` `(architecture × optimizer)` runs, and exported `best_mobilenetv3large_model.keras` (`21.1 MB`). | Historical Git Tag |
| **CBAM Attention, ResNet-CBAM & Swin Transformer** | [`milestone/2026-01-04-attention-swin`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/tree/milestone/2026-01-04-attention-swin) | [`0d701f31df380476c3fc54344458efd540d0685f`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/commit/0d701f31df380476c3fc54344458efd540d0685f) | `2026-01-04 16:30:00 +0530` | Spatial/channel attention (`ViT-B/16 + CBAMTokens`, `ResNet50 + CBAM`), `Swin Transformer + AMP + FocalLoss` (`82f6169b`), and `DermaViT224` across `13` runs in `CBAM and other/`. | Historical Git Tag |
| **14-Class 37k Multi-Class Scaling (`Meta-ViT`)** | [`milestone/2026-01-15-multiclass-37k`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/tree/milestone/2026-01-15-multiclass-37k) | [`6b95b446a3524e8a10341fb2d71557d16ef99d35`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/commit/6b95b446a3524e8a10341fb2d71557d16ef99d35) | `2026-01-15 16:30:00 +0530` | `6` differential-LR `vit_base_patch16_224` notebooks & metric archives in `37k dataset train models/` across `14` skin/viral classes (`36,656` external images). | Historical Git Tag |
| **Progressive Binary Vision Transformer Track** | [`milestone/2026-02-10-vit-progression`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/tree/milestone/2026-02-10-vit-progression) | [`7494be6c30009e6de8290d3a837f894e5501e980`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/commit/7494be6c30009e6de8290d3a837f894e5501e980) | `2026-02-10 17:15:00 +0530` | `22` iterative folders under `VIT/` (`d.zip` & `edited.zip`), `final_vit_pytorch.pt` (`c1582499`, verified `mobilenet_v3_large`), and plot-only `vit-97.70%/`. | Historical Git Tag |
| **CLI & Flask Inference Prototypes + Initial README** | [`milestone/2026-02-25-inference-prototype`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/tree/milestone/2026-02-25-inference-prototype) | [`7bb9c2d96a1a72b0d73008cc744e85524a693184`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/commit/7bb9c2d96a1a72b0d73008cc744e85524a693184) | `2026-02-25 16:00:00 +0530` | Legacy Keras CLI checkers (`skin cancer checker/`), TorchScript converter, Flask `server.py`, `static/index.html`, `d1`/`d2`/`d5`/`df` prototypes, and initial `README.md` (pre-hardening/pre-license). | Historical Git Tag |
| **`v1.0.0 — Initial Research Release`** | [`v1.0.0`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/releases/tag/v1.0.0) | [`f14e1b56faa67d239a5ffc6d1bebf498030bab8d`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/commit/f14e1b56faa67d239a5ffc6d1bebf498030bab8d) | `2026-12-03`–`2026-12-04` (Published `2026-12-04`) | Apache-2.0 `LICENSE` & `NOTICE`, modular `docs/`, strict `weights_only=True` & SHA-256 checks, `resize_crop` parity, CLI dataset splitter & held-out evaluator, CI, and verified `scripted_mobilenet_v3.pt` asset. | **Official GitHub Release (Latest)** |

> Full forensic audit details and commit-by-commit evidence live in [HISTORICAL_RELEASE_ROADMAP.md](../../HISTORICAL_RELEASE_ROADMAP.md).

---

## 3. Semantic Versioning Strategy

Official published releases follow [Semantic Versioning 2.0.0](https://semver.org/) formatted as `vMAJOR.MINOR.PATCH`:

| Format | Trigger Criteria in This Repository |
| :--- | :--- |
| **`v1.0.0`** | First official public research release (`2026-12-04`): Apache-2.0 licensing, dependency consistency, checkpoint provenance clarity, inference security hardening, and CI validation. |
| **`v1.X.0` (`MINOR`)** | New research capabilities, verified model/attention tracks, dataset protocols, or non-breaking inference tooling improvements. |
| **`v1.X.Y` (`PATCH`)** | Bug fixes in preprocessing/export/inference scripts, reproducibility errata, dependency patches, or documentation corrections without changing model APIs or reported baselines. |
| **`v2.0.0` (`MAJOR`)** | Breaking changes to training/inference pipelines, incompatible checkpoint/label schemas, CLI interface rewrites, or multi-class deployment restructuring. |
| **`vX.Y.Z-alpha.N` / `beta.N` / `rc.N`** | Pre-release tags for early reproducibility audits or release candidates prior to locking a final release tag. |

**Discipline Rule:** Documentation rewrites alone do **not** justify bumping or publishing a stable research release tag without completing functional, licensing, and reproducibility prerequisites.

---

## 4. Published & Planned Release Roadmap

### Published Release: [`v1.0.0 — Initial Research Release`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/releases/tag/v1.0.0) (`2026-12-04`)
- **Target Commit:** `f14e1b56faa67d239a5ffc6d1bebf498030bab8d`
- **Shipped Assets:** `scripted_mobilenet_v3.pt` (`13,435,293` B, `mobilenet_v3_large_256`, SHA-256 `0b3587b54eba1e30be58ae0b3c2f8b37fb31bdca7c3163305c42fbc405bb9371`) and `checksums-v1.0.0.txt` (`91` B, SHA-256 `3b70a89b3091daa6fcbd7db5ed3abe42ae3bbf2d3e7740870d38e7ca918c0f3f`).
- **Scope & Documented Caveats:** Consolidates all historical experiment tracks (`78` files) alongside root **Apache-2.0 [LICENSE](../../LICENSE)** & **[NOTICE](../../NOTICE)** (`Copyright 2026 Kshama Mishra`), modular [docs/](../README.md), configurable 3-way [split_dataset.py](../../skin%20cancer%20metaheriquest/d1/split_dataset.py), deterministic [evaluate_checkpoint.py](../../scripts/evaluate_checkpoint.py), hardened Flask inference servers, and race-free release CI. External Colab archives (`d.zip`, `edited.zip`, `n.zip`) remain private; historical notebook accuracies are non-reproduced validation-split metrics; `VIT/vit-87.88%/final_vit_pytorch.pt` is `mobilenet_v3_large` (not ViT); `VIT/vit-97.70%/` is plot-only; and live `server.py` checks are plumbing smoke tests rather than clinical accuracy benchmarks.

### Planned Future Releases (`v1.1.0` – `v2.0.0`)

> The milestones below describe **future planned formal releases** building beyond `v1.0.0`.

- **`v1.1.0` — Attention and Vision Transformer Standardization:** Factor experimental CBAM/Swin/ViT notebooks into deterministic PyTorch training scripts, clarify/isolate `VIT/vit-97.70%/`, and publish clean benchmark scripts/weights.
- **`v1.2.0` — Hybrid Metaheuristic Image Enhancement CLI:** Refactor Colab `/content/drive` paths into configurable CLI enhancement scripts paired with SSIM/PSNR/entropy quality metrics and controlled raw-vs-enhanced ablations.
- **`v1.3.0` — Extended Reproducibility & Evaluation Suite:** Add end-to-end automated unit/integration test suites for preprocessing, TensorFlow `.keras` runtime verification, and public dataset evaluation examples.
- **`v2.0.0` — Major Research Pipeline Update:** Reserved for breaking architectural/API overhauls (unified modular training package, 14-class production inference API + `labels.json` schema updates, or multi-cohort clinical validation).

---

## 5. Release Assets Governance

GitHub automatically generates `Source code (zip)` and `Source code (tar.gz)` for every release—do not upload duplicate source archives.

| Asset Candidate | Appropriateness | Mandatory Verification Before Attaching |
| :--- | :--- | :--- |
| **Research Documentation PDF** | Appropriate (subject to publisher copyright) | Verify copyright permissions (do not upload paywalled Springer LNEE PDFs unless open-access/author-manuscript rules allow). |
| **Model Architecture Diagrams** | Appropriate | Export clean SVG/PNG visuals accurate to verified numbers (`assets/banner.svg`). |
| **Experiment Result Summaries** | Appropriate | Include CSV/JSON/Markdown summaries distinguishing validation vs. test splits and citing exact notebook paths. |
| **Trained Model Checkpoints** | Conditionally Appropriate | Verify file loads cleanly under documented framework versions, includes architecture + preprocessing + label mapping, complies with license, and publish `SHA-256` checksum. |
| **Inference-Ready TorchScript Model** | Appropriate (once verified) | Export cleanly via `export_to_torchscript.py`, run `/predict` smoke test via `server.py`, document resolution/normalization, and publish `SHA-256` checksum. |
| **Configuration Examples** | Appropriate | Include sanitized `.json` / `.yaml` / `.env.example` files with zero credentials or local paths. |
| **Raw Datasets (`d.zip`, `n.zip`, `edited.zip`)** | **Not Appropriate** | **Never** upload raw medical image datasets due to size, licensing/redistribution constraints, and privacy governance. |

### Checksums of Repository Source Checkpoints

| File | Size | Observed SHA-256 | Current Release Suitability |
| :--- | :---: | :--- | :--- |
| `5 models with 4 optimizers/MobileNetV3Large-SGD/best_mobilenetv3large_model.keras` | 21.1 MB | `57D9CB3218838E9C18A64B17F89D025D664FF1B48AD06D105452CADB1EFD4240` | Valid Keras 3 `.keras` ZIP (`config.json` Functional); requires TensorFlow 2.16+ / Keras 3 |
| `VIT/vit-87.88%/final_vit_pytorch.pt` | 12.5 MB | `5768D0CC2816A752DB522CBAE0216F22B48907F0C521004EFC3C274A023B0589` | Loads via `torch.load(..., weights_only=True)` (`312`-key `mobilenet_v3_large` `OrderedDict`); exported to `scripted_mobilenet_v3.pt` in `v1.0.0` |

---

## 6. Release Workflow & Automation

- **Release Configuration:** [.github/release.yml](../../.github/release.yml) categorizes automatically generated GitHub release notes into research, feature, dataset, optimization, bug-fix, documentation, and security groups while excluding maintenance noise.
- **Release Note Template:** [.github/RELEASE_TEMPLATE.md](../../.github/RELEASE_TEMPLATE.md) defines the standardized structure for every published release (omitting empty sections).
- **Lightweight Release CI:** [.github/workflows/release.yml](../../.github/workflows/release.yml) triggers on `v*` SemVer tags and published releases (never on `milestone/*` historical tags) with per-tag concurrency (`cancel-in-progress: false`) and read-only `contents: read` permissions, enforcing SemVer format and running `python scripts/validate_repo.py` without racing manual `gh release create` or overwriting custom notes.
