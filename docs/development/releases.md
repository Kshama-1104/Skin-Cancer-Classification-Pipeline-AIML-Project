# Release Strategy, Roadmap & Readiness Governance

This document defines semantic versioning, proposed research release milestones, asset verification policies, and readiness gates for **Skin Cancer Classification Pipeline**.

> **Current Release Status:** **No formal release has been published yet** (`git tag -l` is empty and GitHub Releases has `0` entries). Historical commits prior to `v1.0.0` are development history on `main`, not retroactively tagged releases.

---

## 1. Semantic Versioning Strategy

Releases use [Semantic Versioning 2.0.0](https://semver.org/) formatted as `vMAJOR.MINOR.PATCH`:

| Format | Trigger Criteria in This Repository |
| :--- | :--- |
| **`v1.0.0`** | First stable public research release once repository licensing, dependency consistency, baseline checkpoint compatibility, and reproducibility checks pass the readiness gate. |
| **`v1.X.0` (`MINOR`)** | New research capabilities, verified model/attention tracks, dataset protocols, or non-breaking inference tooling improvements. |
| **`v1.X.Y` (`PATCH`)** | Bug fixes in preprocessing/export/inference scripts, reproducibility errata, dependency patches, or documentation corrections without changing model APIs or reported baselines. |
| **`v2.0.0` (`MAJOR`)** | Breaking changes to training/inference pipelines, incompatible checkpoint/label schemas, CLI interface rewrites, or multi-class deployment restructuring. |
| **`vX.Y.Z-alpha.N` / `beta.N` / `rc.N`** | Pre-release tags for early reproducibility audits or release candidates prior to locking a final release tag. |

**Discipline Rule:** Documentation rewrites alone do **not** justify bumping or publishing a stable research release tag without completing functional, licensing, and reproducibility prerequisites.

---

## 2. Proposed Release Roadmap (Future Milestones)

> The milestones below describe **planned formal releases**, not already-published versions. Features already developed as experimental notebooks or prototypes on `main` are explicitly distinguished from remaining release-hardening work.

### `v1.0.0` — Initial Research Release
- **Implemented on `main`:** Core classification experimental notebooks across [6 models normal training/](../../6%20models%20normal%20training), [5 model with finetune/](../../5%20model%20with%20finetune), [5 model with finetune early stopage/](../../5%20model%20with%20finetune%20early%20stopage), and [5 models with 4 optimizers/](../../5%20models%20with%204%20optimizers); initial ViT runs (`VIT/`); root **Apache-2.0 [LICENSE](../../LICENSE)** & **[NOTICE](../../NOTICE)** (`Copyright 2026 Kshama Mishra`); unified [requirements.txt](../../requirements.txt) & deployment lockfiles; configurable CLI [split_dataset.py](../../skin%20cancer%20metaheriquest/d1/split_dataset.py); `--preset mobilenet_v3_large_256` in [export_to_torchscript.py](../../skin%20cancer%20deploy%20web%20page/export_to_torchscript.py) for `final_vit_pytorch.pt`; security-hardened Flask apps (`127.0.0.1`, `debug=False`, `MAX_CONTENT_LENGTH`, `weights_only=True` fallback); modular documentation under [docs/](../README.md); validation checks ([scripts/validate_repo.py](../../scripts/validate_repo.py)).
- **Documented Release Caveats (Not Eliminated in `v1.0.0`):** External Colab dataset archives (`d.zip`, `edited.zip`, `n.zip`) are private and require users to supply their own class-structured datasets; historical notebook metrics are validation-split only (`17` TF/Keras notebooks also applied stochastic `val_gen` augmentations); `VIT/vit-87.88%/final_vit_pytorch.pt` is confirmed to be a misfiled `mobilenet_v3_large` (`960->256->2`) checkpoint; and `VIT/vit-97.70%/` remains a plot-only artifact without a training notebook.
- **Publishing Prerequisite:** Create the annotated `v1.0.0` tag and publish the GitHub Release directly from `Kshama-1104`'s authenticated GitHub account / CLI (GitHub MCP tools are scoped to commits/branches/issues/PRs and do not expose release/tag creation endpoints).

### `v1.1.0` — Attention and Vision Transformer Improvements
- **Implemented experimentally on `main`:** 2D `ResNet50 + CBAM` (`90.76%` val), token-adapted `CBAMTokens` on `ViT-B/16` (`89.09%` val on 70/30), `swin_base_patch4_window7_224` (`90.45%` / `91.36%` AMP + FocalLoss), and progressive ViT runs (`92.58%` on `d.zip`, `96.21%` on `edited.zip`).
- **Scope for release promotion:** Standardize runnable PyTorch scripts or clean notebooks for top CBAM/Swin/ViT configurations, verify whether the plot-only `VIT/vit-97.70%/` training notebook can be recovered or clearly isolate it as an unverified plot artifact, and publish benchmark comparison summaries.

### `v1.2.0` — Hybrid Metaheuristic Image Enhancement
- **Implemented experimentally on `main`:** Sequential `PSO -> GWO -> WOA -> GA -> HHO` 11-parameter search ([Untitled0.ipynb](../../skin%20cancer%20metaheriquest/Untitled0.ipynb)), verified result archive (`Enhancement_HPO_sample_then_full-20251028T033052Z-1-001.zip`), batch application (`a2/vit_aug.ipynb`), and mathematical documentation ([hybrid-optimization.md](../architecture/hybrid-optimization.md)).
- **Scope for release promotion:** Factor out hardcoded Colab `/content/drive` paths into configurable CLI scripts and pair SSIM/PSNR/entropy quality metrics with downstream controlled ablation runs (raw vs. enhanced on identical split & seed).

### `v1.3.0` — Reproducibility, Evaluation & Inference Hardening
- **Implemented partially on `main`:** Reproducibility spec & template ([reproducibility.md](../guides/reproducibility.md)), `split_dataset.py`, `export_to_torchscript.py`, `server.py`, and `d1/d2/d5/df` Flask prototypes.
- **Scope for release promotion:** Add CLI arguments (`argparse`) to `split_dataset.py`; support true 3-way `train / val / test` splits; add unified standalone evaluation script; remediate Flask `debug=True`/`0.0.0.0`, `MAX_CONTENT_LENGTH`, and `torch.load` (`weights_only=True` / TorchScript) security warnings.

### `v2.0.0` — Major Research Pipeline Update
- Reserved exclusively for genuine architectural/compatibility overhauls (for example, unified modular training package replacing Colab-only notebooks, 14-class production inference API + `labels.json` schema change, or clinically benchmarked multi-cohort validation).

---

## 3. Release Assets Governance

GitHub automatically generates `Source code (zip)` and `Source code (tar.gz)` for every release—do not upload duplicate source archives.

| Asset Candidate | Appropriateness | Mandatory Verification Before Attaching |
| :--- | :--- | :--- |
| **Research Documentation PDF** | Appropriate (if generated from `docs/` or preprint, subject to publisher copyright) | Verify copyright permissions (do not upload paywalled Springer LNEE PDFs unless open-access/author-manuscript rules allow). |
| **Model Architecture Diagrams** | Appropriate | Export clean SVG/PNG visuals accurate to verified numbers (`assets/banner.svg`; exclude outdated SVGs with wrong image counts). |
| **Experiment Result Summaries** | Appropriate | Include CSV/JSON/Markdown summaries distinguishing validation vs. test splits and citing exact notebook paths. |
| **Trained Model Checkpoints** | Conditionally Appropriate (Apache-2.0 code/weights; third-party data caveats) | Verify exact file exists, loads cleanly under documented framework versions, includes architecture + preprocessing + label mapping (`labels.json`), license permits redistribution, and publish `SHA-256` checksum. Attach only after running end-to-end load + export + `/predict` verification in a full `.venv`. |
| **Inference-Ready TorchScript Model** | Appropriate (once verified) | Export cleanly via `export_to_torchscript.py`, run `/predict` smoke test via `server.py`, document resolution/normalization, and publish `SHA-256` checksum. |
| **Configuration Examples** | Appropriate | Include sanitized `.json` / `.yaml` / `.env.example` files with zero credentials or local machine paths (`C:\Users\...`). |
| **Raw Datasets (`d.zip`, `n.zip`, `edited.zip`)** | **Not Appropriate** | **Never** upload raw medical image datasets due to size, licensing/redistribution constraints, and privacy governance. |

### Checksums of Existing Repository Checkpoints (Audit Baseline)

| File | Size | Observed SHA-256 | Current Release Suitability |
| :--- | :---: | :--- | :--- |
| `5 models with 4 optimizers/MobileNetV3Large-SGD/best_mobilenetv3large_model.keras` | 21.1 MB | `57D9CB3218838E9C18A64B17F89D025D664FF1B48AD06D105452CADB1EFD4240` | Valid Keras 3 `.keras` ZIP (`config.json` Functional); requires TensorFlow 2.16+ / Keras 3 |
| `VIT/vit-87.88%/final_vit_pytorch.pt` | 12.5 MB | `5768D0CC2816A752DB522CBAE0216F22B48907F0C521004EFC3C274A023B0589` | Loads via `torch.load(..., weights_only=True)` (`312`-key `mobilenet_v3_large` `OrderedDict`); export via `export_to_torchscript.py --preset mobilenet_v3_large_256` |

---

## 4. Release Workflow & Automation

- **Release Configuration:** [.github/release.yml](../../.github/release.yml) categorizes automatically generated GitHub release notes into research, feature, dataset, optimization, bug-fix, documentation, and security groups while excluding maintenance noise.
- **Release Note Template:** [.github/RELEASE_TEMPLATE.md](../../.github/RELEASE_TEMPLATE.md) defines the standardized structure for every published release (omitting empty sections).
- **Lightweight Release CI:** [.github/workflows/release.yml](../../.github/workflows/release.yml) runs with per-tag concurrency (`cancel-in-progress: false`) and read-only `contents: read` permissions on `push: tags: ["v*"]` and `release: [published]`, enforcing SemVer tag format and running `python scripts/validate_repo.py` without racing manual `gh release create` or overwriting custom notes. An opt-in `workflow_dispatch` job (`create_release: true`, `contents: write`) reuses any existing release for the tag without overwriting custom notes or assets and creates a release only when missing.
