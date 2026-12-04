# Release Strategy, Chronological Timeline & Governance

This document defines Semantic Versioning rules, the chronological release history (`v0.2.0` through `v1.0.0`), retrospective publication disclosures, and asset verification policies for **Skin Cancer Classification Pipeline**.

> **Latest Published Release:** **[`v1.0.0 — Initial Research Release`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/releases/tag/v1.0.0)** (`2026-12-04`, commit `f14e1b56faa67d239a5ffc6d1bebf498030bab8d`). Historical research milestones (`v0.2.0`–`v0.7.0`, spanning original commits from `2025-11-04` to `2026-02-25`) were published retrospectively on `2026-12-04` with `make_latest=false` so `v1.0.0` remains the latest stable release.

---

## 1. Original Commit Dates vs. Retrospective Release Publication

- Historical releases `v0.2.0` through `v0.7.0` point directly to their verified historical commits in Git history without modifying original commit timestamps.
- Because GitHub Releases displays the timestamp on which a release entry is created (`2026-12-04`), each historical release explicitly states both its **original Git commit date** and its **retrospective GitHub Release publication date (`2026-12-04`)**, and preserves `v1.0.0` as the latest stable release (`make_latest=false`).
- Only `v1.0.0` includes Apache-2.0 `LICENSE` (`NOTICE`), security-hardened inference tooling, and verified downloadable binary release assets (`scripted_mobilenet_v3.pt` + SHA-256 manifest).

---

## 2. Chronological Release History (`v0.2.0` – `v1.0.0`)

All commit hashes, original commit timestamps, and scope descriptions below are verified directly from Git commit history (`9c217017` through `f14e1b56`).

| Version | GitHub Release | Target Commit SHA (Full) | Original Commit Date | Retrospective GitHub Release Date | Key Work Introduced | Designation |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`v0.2.0`** | [`v0.2.0 — Hybrid Metaheuristic Optimization`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/releases/tag/v0.2.0) | [`dd67be13242922168e6b33a87c0f3dcc5cf300af`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/commit/dd67be13242922168e6b33a87c0f3dcc5cf300af) | `2025-11-04 16:30:00 +0530` | `2026-12-04` | Initial workspace setup (`9c217017`), SVG diagrams, `split_dataset.py`, sequential `PSO -> GWO -> WOA -> GA -> HHO` enhancement HPO, saved JSON/ZIP archives, and `a2/vit_aug.ipynb`. | Historical Milestone (`make_latest=false`) |
| **`v0.3.0`** | [`v0.3.0 — CNN Architectures and Benchmarking`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/releases/tag/v0.3.0) | [`a7e0e827d438b9f9cba7d1e60aa2c5ea85aec838`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/commit/a7e0e827d438b9f9cba7d1e60aa2c5ea85aec838) | `2025-12-20 15:10:00 +0530` | `2026-12-04` | `6` baseline TF/Keras CNNs, two-stage fine-tuning (`MixUp`/`AdamW`), EarlyStopping, `20`-config `(architecture × optimizer)` benchmark matrix, and `best_mobilenetv3large_model.keras` (`21.1 MB`). | Historical Milestone (`make_latest=false`) |
| **`v0.4.0`** | [`v0.4.0 — Attention Mechanisms and Swin Transformer`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/releases/tag/v0.4.0) | [`0d701f31df380476c3fc54344458efd540d0685f`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/commit/0d701f31df380476c3fc54344458efd540d0685f) | `2026-01-04 16:30:00 +0530` | `2026-12-04` | `ViT-B/16 + CBAMTokens`, `ResNet50 + CBAM`, `swin_base_patch4_window7_224` + AMP + `FocalLoss` (`82f6169b`), `SkinViT224`, and `DermaViT224` in `CBAM and other/`. | Historical Milestone (`make_latest=false`) |
| **`v0.5.0`** | [`v0.5.0 — Multi-Class Dermatological Classification`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/releases/tag/v0.5.0) | [`6b95b446a3524e8a10341fb2d71557d16ef99d35`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/commit/6b95b446a3524e8a10341fb2d71557d16ef99d35) | `2026-01-15 16:30:00 +0530` | `2026-12-04` | `6` differential-LR `vit_base_patch16_224` notebooks & metric archives in `37k dataset train models/` scaling across `14` skin/viral lesion classes (`36,656` external images). | Historical Milestone (`make_latest=false`) |
| **`v0.6.0`** | [`v0.6.0 — Vision Transformer Experiments`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/releases/tag/v0.6.0) | [`7494be6c30009e6de8290d3a837f894e5501e980`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/commit/7494be6c30009e6de8290d3a837f894e5501e980) | `2026-02-10 17:15:00 +0530` | `2026-12-04` | `22` iterative directories under `VIT/` (`d.zip` & `edited.zip`), `final_vit_pytorch.pt` (`c1582499`, verified `mobilenet_v3_large`), and plot-only `vit-97.70%/`. | Historical Milestone (`make_latest=false`) |
| **`v0.7.0`** | [`v0.7.0 — Initial Inference Prototype`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/releases/tag/v0.7.0) | [`7bb9c2d96a1a72b0d73008cc744e85524a693184`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/commit/7bb9c2d96a1a72b0d73008cc744e85524a693184) | `2026-02-25 16:00:00 +0530` | `2026-12-04` | Legacy Keras CLI checkers (`skin cancer checker/`), TorchScript converter, Flask `server.py`, `static/index.html`, `d1`/`d2`/`d5`/`df` prototypes, and initial `README.md` (pre-hardening). | Historical Milestone (`make_latest=false`) |
| **`v1.0.0`** | [`v1.0.0 — Initial Research Release`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/releases/tag/v1.0.0) | [`f14e1b56faa67d239a5ffc6d1bebf498030bab8d`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/commit/f14e1b56faa67d239a5ffc6d1bebf498030bab8d) | `2026-12-04 11:34:39 +0530` | `2026-12-04` | Apache-2.0 `LICENSE` & `NOTICE`, modular `docs/`, strict `weights_only=True` & SHA-256 checks, `resize_crop` parity, CLI dataset splitter & evaluator, CI, and verified `scripted_mobilenet_v3.pt` asset. | **Latest Stable Release** |

> Full forensic audit details and commit-by-commit evidence live in [HISTORICAL_RELEASE_ROADMAP.md](../../HISTORICAL_RELEASE_ROADMAP.md).

---

## 3. Semantic Versioning Strategy

Releases follow [Semantic Versioning 2.0.0](https://semver.org/) formatted as `vMAJOR.MINOR.PATCH`:

| Format | Trigger Criteria in This Repository |
| :--- | :--- |
| **`v0.X.0`** | Retrospective historical research milestones (`v0.2.0`–`v0.7.0`) capturing pre-release October 2025 – February 2026 development phases. |
| **`v1.0.0`** | First official stable public research release (`2026-12-04`): Apache-2.0 licensing, dependency consistency, checkpoint provenance clarity, inference security hardening, and CI validation. |
| **`v1.X.0` (`MINOR`)** | New research capabilities, verified model/attention tracks, dataset protocols, or non-breaking inference tooling improvements. |
| **`v1.X.Y` (`PATCH`)** | Bug fixes in preprocessing/export/inference scripts, reproducibility errata, dependency patches, or documentation corrections without changing model APIs or reported baselines. |
| **`v2.0.0` (`MAJOR`)** | Breaking changes to training/inference pipelines, incompatible checkpoint/label schemas, CLI interface rewrites, or multi-class deployment restructuring. |
| **`vX.Y.Z-alpha.N` / `beta.N` / `rc.N`** | Pre-release tags for early reproducibility audits or release candidates prior to locking a final release tag. |

**Discipline Rule:** Documentation rewrites alone do **not** justify bumping or publishing a stable research release tag without completing functional, licensing, and reproducibility prerequisites.

---

## 4. Published & Planned Release Roadmap

### Published Releases (`v0.2.0` – `v1.0.0`)
- **`v0.2.0` – `v0.7.0`:** Retrospective historical snapshots preserving original research progression from hybrid HPO (`2025-11-04`) through CNN benchmarking (`2025-12-20`), attention/Swin (`2026-01-04`), multi-class 37k scaling (`2026-01-15`), binary ViT iterations (`2026-02-10`), and initial inference prototypes (`2026-02-25`).
- **[`v1.0.0 — Initial Research Release`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/releases/tag/v1.0.0) (`2026-12-04`, Latest):** Consolidates all historical tracks alongside root **Apache-2.0 [LICENSE](../../LICENSE)** & **[NOTICE](../../NOTICE)** (`Copyright 2026 Kshama Mishra`), modular [docs/](../README.md), configurable 3-way [split_dataset.py](../../skin%20cancer%20metaheriquest/d1/split_dataset.py), deterministic [evaluate_checkpoint.py](../../scripts/evaluate_checkpoint.py), hardened Flask inference servers, race-free release CI, and verified release assets (`scripted_mobilenet_v3.pt` `13,435,293` B + `checksums-v1.0.0.txt` `91` B).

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
- **Lightweight Release CI:** [.github/workflows/release.yml](../../.github/workflows/release.yml) triggers on `v*` SemVer tags and published releases (excluding non-SemVer tag patterns) with per-tag concurrency (`cancel-in-progress: false`) and read-only `contents: read` permissions. It enforces SemVer tag format, runs `python scripts/validate_repo.py` mandatorily on modern releases where `scripts/validate_repo.py` exists, and emits an explicit notice with `python -m compileall -q .` fallback syntax checks on historical pre-validator tags (`v0.2.0`–`v0.7.0`).
