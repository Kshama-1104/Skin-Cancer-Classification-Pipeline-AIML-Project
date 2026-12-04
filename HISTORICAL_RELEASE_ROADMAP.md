# Historical Release Roadmap & Git Chronology Audit

**Repository:** [`Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project)  
**Published Latest Release:** [`v1.0.0 — Initial Research Release`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/releases/tag/v1.0.0) (`f14e1b56faa67d239a5ffc6d1bebf498030bab8d`, published `2026-12-04T06:25:50Z`)  
**Audit Date:** `2026-12-04`  
**Audit Scope:** Full Git history on `main` (`88` commits) and remote branch `origin/phase-1/repository-audit-and-readme` (`1` superseded commit, `89` total commits across `--all`).

> **Implementation Status (`2026-12-04`):** **Option A Approved & Implemented** — The six verified historical milestone tags (`milestone/2025-11-04-metaheuristic-hpo`, `milestone/2025-12-20-cnn-benchmarking`, `milestone/2026-01-04-attention-swin`, `milestone/2026-01-15-multiclass-37k`, `milestone/2026-02-10-vit-progression`, and `milestone/2026-02-25-inference-prototype`) are created as annotated Git tags only (no retroactive `v0.x` GitHub Releases), preserving `v1.0.0` untouched as the first published stable release.

> **Scope & Integrity Notice:** No commit timestamps or Git history were modified, and `v1.0.0` remains untouched as the Latest stable release.

---

## 1. Executive Summary & Commit Chronology Overview

Inspection of the complete Git commit log (`git log --reverse --date=iso --name-status`) establishes that this repository was **not** created in a single December 2026 commit. Its `88` commits on `main` span **two distinct chronological periods** (with identical author and committer timestamps across sampled early and recent commits):

1. **Research & Prototype Development Phase (`2025-10-03` to `2026-02-25`) — `76` commits (`9c217017` through `7bb9c2d9`, author `Kshama Mishra`):**
   - Workspace scaffolding, visual SVG assets (`4db37a94`), and initial stratified dataset splitter (`ffa67384`)
   - Hybrid metaheuristic image enhancement HPO (`feeed526`–`dd67be13`)
   - 36+ TF/Keras CNN baseline, two-stage fine-tuning, EarlyStopping, and 4-optimizer benchmarks (`8e0787fa`–`a7e0e827`)
   - Attention (`CBAM`, `ResNet50+CBAM`), `Swin Transformer`, and domain ViT experiments (`8cf52a06`–`0d701f31`)
   - 14-class, 36,656-image `Meta-ViT` scaling experiments (`70ea3b57`–`6b95b446`)
   - Progressive binary `VIT/` iterations (`83192d17`–`7494be6c`)
   - CLI checkers, Flask inference prototypes, deployment variants (`d1`/`d2`/`d5`/`df`), and initial `README.md` (`c98a1be0`–`7bb9c2d9`)
2. **Open-Source Hardening, Licensing, Reproducibility & Release Engineering Phase (`2026-12-03` to `2026-12-04`) — `12` commits (`0471d6f2` through `f14e1b56`, author `Kshama`):**
   - Modular `docs/` architecture & research documentation, repository integrity CI (`scripts/validate_repo.py`), root Apache-2.0 `LICENSE` and `NOTICE`, inference security & preprocessing parity fixes, external dataset manifest, held-out `test/` evaluator CLI, and race-free SemVer release CI leading to `v1.0.0`.

- **Earliest Verified Commit (`main`):** `9c217017540197bb75ea3d178f49570a43359733` — `2025-10-03 10:15:00 +0530` (`chore: initialize project workspace and configure gitignore rules`, `2` files).
- **Latest Verified Commit (`main` / `v1.0.0`):** `f14e1b56faa67d239a5ffc6d1bebf498030bab8d` — `2026-12-04 11:34:39 +0530` (`ci: make release workflow race-free and idempotent across triggers`, `437` files).
- **Branches Observed:** `main` (active HEAD, `88` commits), `remotes/origin/phase-1/repository-audit-and-readme` at `fef09031d622fcaf4b7b4560908f8fee88a49eeb` (`1` unmerged Phase-1 draft commit superseded on `main` by `0471d6f2`).
- **Existing Tags:** `v1.0.0` (annotated tag pointing to `f14e1b56faa67d239a5ffc6d1bebf498030bab8d`).

---

## 2. Repository Development Timeline (All `88` `main` Commits)

| Phase / Track | Commit Range (`First -> Last`) | Count | Verified Commit Date Span | Total Files at End Commit | Primary Directories Introduced |
| :--- | :--- | :---: | :--- | :---: | :--- |
| **1. Workspace & Data Splitter** | `9c217017` -> `ffa67384` | `3` | `2025-10-03` to `2025-10-10` | `9` | `.gitignore`, `used dataset/.gitkeep`, `assets/*.svg`, `skin cancer metaheriquest/d1/split_dataset.py` |
| **2. Hybrid Metaheuristic HPO** | `feeed526` -> `dd67be13` | `4` | `2025-10-20` to `2025-11-04` | `16` | `skin cancer metaheriquest/{Untitled0.ipynb, hpo_best_image_enhancement.json, *.zip, a1/, a2/}` |
| **3A. CNN Baselines (6 Models)** | `8e0787fa` -> `90233823` | `6` | `2025-11-06` to `2025-11-17` | `41` | `6 models normal training/` |
| **3B. CNN Two-Stage Fine-Tuning** | `59f6bd37` -> `c30bc7cf` | `5` | `2025-11-19` to `2025-11-26` | `61` | `5 model with finetune/` |
| **3C. Fine-Tuning + EarlyStopping** | `12823ae9` -> `94f17fe9` | `5` | `2025-11-28` to `2025-12-05` | `71` | `5 model with finetune early stopage/` |
| **3D. 20-Config Optimizer Matrix + `.keras`** | `2b59bbca` -> `a7e0e827` | `9` | `2025-12-07` to `2025-12-20` | `163` | `5 models with 4 optimizers/` (incl. `best_mobilenetv3large_model.keras`) |
| **4A. CBAM & ResNet-CBAM Attention** | `8cf52a06` -> `debbfcbae` | `5` | `2025-12-23` to `2025-12-31` | `206` | `CBAM and other/CBAM 87.47%`–`89.09%`, `resnet + CBAM 88.03%`–`90.76%` |
| **4B. Swin + AMP & Derma ViT** | `82f6169b` -> `0d701f31` | `3` | `2026-01-02` to `2026-01-04` | `236` | `CBAM and other/{Swin *, skin vit *, vit *, Derma vit 91.97%}` |
| **5. 14-Class 37k Corpus (`Meta-ViT`)** | `70ea3b57` -> `6b95b446` | `6` | `2026-01-05` to `2026-01-15` | `248` | `37k dataset train models/` |
| **6. Progressive Binary ViT Track** | `83192d17` -> `7494be6c` | `17` | `2026-01-17` to `2026-02-10` | `360` | `VIT/vit-87.42%` through `VIT/vit-97.70%` (incl. `vit-87.88%/final_vit_pytorch.pt`) |
| **7. Inference Prototypes & Initial README** | `c98a1be0` -> `7bb9c2d9` | `12` | `2026-02-11` to `2026-02-25` | `395` | `skin cancer checker/`, `skin cancer deploy web page/`, initial `README.md` |
| **8. Governance, Apache-2.0, Security & CI** | `0471d6f2` -> `f14e1b56` | `12` | `2026-12-03` to `2026-12-04` | `437` | `LICENSE`, `NOTICE`, `docs/`, `scripts/`, `.github/`, hardened inference code (**published `v1.0.0`**) |

> **Historical Verification Caveat on Early `assets/` Commit (`4db37a94`):** Visual SVGs in `assets/` (`banner.svg`, `pipeline.svg`, `model-comparison.svg`, etc.) were committed on `2025-10-06`, prior to the model experiment commits, and later updated on `2026-12-04` (`aa1c91e1`, `d46b0198`) to align labels and counts with verified notebook outputs.

---

## 3. Critical Historical Release Integrity & CI Compatibility Findings

Before choosing *how* (or whether) to expose historical milestones on GitHub's Releases page, four hard technical constraints must be understood:

### 3.1 GitHub Release Publication Dates vs. Historical Commit Dates
- GitHub Releases **always display the actual wall-clock UTC date on which the release was published** (e.g., December 2026), regardless of whether the Git tag points to a commit from October 2025 or January 2026. GitHub provides **no API or UI mechanism to backdate `published_at`**.
- GitHub's `/releases` page also orders entries primarily by **`published_at` descending**. Publishing retroactive `v0.x.0` releases *after* `v1.0.0` causes those `v0.x.0` entries to appear **above** `v1.0.0` in the public Releases feed and display a December 2026 publication timestamp unless carefully labeled inside the release title/body.

### 3.2 Existing CI Failure Hazard on Historical `v*` Tags (`.github/workflows/release.yml`)
- `.github/workflows/release.yml` triggers on `push: tags: ["v*"]` and executes `python scripts/validate_repo.py` against the checked-out tagged tree.
- `scripts/validate_repo.py` was not introduced until commit `36e0f738` (`2026-12-03 12:15:45 +0530`).
- **Impact:** Any `v0.x.0` SemVer tag pushed against historical commits (`2025-10-03` to `2026-02-25`) will cause the `Release Validation & Idempotent Automation` workflow to fail red with `can't open file 'scripts/validate_repo.py': [Errno 2] No such file or directory` unless `.github/workflows/release.yml` is explicitly guarded or non-`v*` milestone tags are used.

### 3.3 Missing Licenses, Private Datasets & Pre-Audit Inference Caveats in Historical Commits
- Root `LICENSE` (`Apache-2.0`) and `NOTICE` did not exist in the repository until `2026-12-03` / `2026-12-04` (`e828ffe8`, `ca849ef7`).
- Raw datasets referenced by historical notebooks (`/content/drive/MyDrive/d.zip`, `edited.zip`, `n.zip`) were never committed to Git.
- Prototype deployment code prior to `aa1c91e1` / `d46b0198` (`2026-12-04`) lacked strict `weights_only=True` deserialization guards, `127.0.0.1` loopback binding, upload caps, and `resize_crop` preprocessing parity. Therefore, pre-`v1.0.0` snapshots must **never** be marketed as production-ready releases or marked as `Latest`.

### 3.4 Provenance Corrections Observed in Historical Commits
- Commit `c1582499` (`2026-01-19`, *"export pre-trained PyTorch ViT weights checkpoint (12.5 MB, 87.88%)"*) committed `VIT/vit-87.88%/final_vit_pytorch.pt` (`blob 8d5c74a526efe245ebc5b38e27973fd5e4466b21` — byte-identical to HEAD). That checkpoint is a `torchvision.models.mobilenet_v3_large` `state_dict` (`312` keys), **not** ViT.
- Commit `57ed1274` (`2025-12-12`) mentions `"90.0%"` in its message, whereas notebook outputs in `5 models with 4 optimizers/DenseNet201-Nadam/DenseNet201-Nadam.ipynb` record `89.85%` validation accuracy (`val_gen` augmented).
- Commit `7494be6c` (`2026-02-10`, *"achieve benchmark peak 97.70% ViT classification accuracy"*) committed `VIT/vit-96.06%/` (`vit.ipynb` + plots) alongside **plot-only PNGs** in `VIT/vit-97.70%/` (`645/660 = 97.73%` in confusion matrix); no training notebook or weights file exists in Git history for `vit-97.70%`.
- Commit `617207ab` (`2026-02-01`) included `VIT/vit-91.36%/import matplotlib.py` (hardcoded static bar chart script), which was later removed in `b92f33b2` (`2026-12-04`).

---

## 4. Assessment of Topic Candidates & Verified Historical Milestones

Below is an evidence audit of all 9 investigation topics requested in Phase 2, keeping only milestones cleanly anchored in verified commits without inflating release count:

| Investigation Topic | Git Evidence Verdict | Recommended Representation |
| :--- | :--- | :--- |
| **Initial project structure & setup** | Minimal (`9` files by `ffa67384`: `.gitignore`, SVGs, interactive `split_dataset.py`). No trainable model code yet. | **Too small for a standalone GitHub Release.** Document in timeline / fold into Milestone 1 or use a lightweight `v0.1.0` milestone tag only if strict granular tagging is chosen. |
| **Hybrid metaheuristic image enhancement** | Strong standalone commit group (`feeed526`–`dd67be13`, `2025-10-20`–`2025-11-04`): 11-param HPO notebook, fitness JSON/ZIPs, `a1/`, `a2/vit_aug.ipynb`. | **Qualifies (`M1` / `v0.2.0`):** Genuine optimization phase preceding model benchmarking. |
| **CNN architectures & benchmarking** | Very strong 25-commit track (`8e0787fa`–`a7e0e827`, `2025-11-06`–`2025-12-20`) culminating in 20-config optimizer matrix + exported `.keras` checkpoint (`21.1 MB`). | **Qualifies (`M2` / `v0.3.0`):** Consolidate normal training, fine-tuning, early stopping, and 4-optimizer matrix into **one** benchmark release instead of 4 separate micro-releases. |
| **Attention mechanisms & CBAM experiments** | Committed `2025-12-23`–`2025-12-31` (`8cf52a06`–`debbfcbae`): `CBAM 87.47%`–`89.09%` (`CBAMTokens` on ViT-B/16) and `ResNet50+CBAM` (`88.03%`–`90.76%`). | **Qualifies (`M3` / `v0.4.0`)** — can stand with Swin/DermaViT (`0d701f31`) or split cleanly at `debbfcbae` (CBAM) and `0d701f31` (Swin/DermaViT). Consolidating `8cf52a06`–`0d701f31` under **Attention & Hierarchical Transformers (`0d701f31`)** avoids fragmenting a 12-day sprint. |
| **Swin Transformer experiments** | Single commit `82f6169b` (`2026-01-02`) adding `Swin 90.45%` and `Swin + AMP 91.36%` alongside CBAM & DermaViT in `CBAM and other/`. | **Merge with `M3` (`0d701f31`):** 1 commit (`10` files) does not warrant its own separate SemVer minor release; highlight prominently inside the Attention & Swin milestone. |
| **Multi-class dermatological classification** | Distinct 6-commit track (`70ea3b57`–`6b95b446`, `2026-01-05`–`2026-01-15`) scaling `vit_base_patch16_224` across 14 classes (`36,656` external images, `n.zip`). | **Qualifies (`M4` / `v0.5.0`):** Distinct clinical taxonomy (14 classes vs. binary `d.zip`). |
| **Vision Transformer experiments (`VIT/`)** | Major 17-commit track (`83192d17`–`7494be6c`, `2026-01-17`–`2026-02-10`): progressive binary ViT notebooks, `vit-87.88%/final_vit_pytorch.pt` (`mobilenet_v3_large`), `edited.zip` progression. | **Qualifies (`M5` / `v0.6.0`):** Require explicit disclosure of `mobilenet_v3_large` checkpoint identity and plot-only `vit-97.70%/`. |
| **Integrated research & inference pipeline** | 12-commit engineering sprint (`c98a1be0`–`7bb9c2d9`, `2026-02-11`–`2026-02-25`): CLI checkers, TorchScript exporter, Flask `server.py` + web UI + `d1/d2/d5/df`, initial `README.md`. | **Qualifies (`M6` / `v0.7.0`):** Archive/prototype milestone only (explicitly pre-hardening, pre-Apache-2.0 `LICENSE`). |
| **Documentation, reproducibility & security** | 12-commit audit sprint (`0471d6f2`–`f14e1b56`, `2026-12-03`–`2026-12-04`) culminating in `v1.0.0`. | **Already published as `v1.0.0` (`f14e1b56`).** Keep intact. |

---

## 5. Detailed Historical Milestone Specifications & Draft Release Notes

> Every candidate below references an exact verified commit SHA and its original Git commit timestamp. If any candidate is published via GitHub Releases, GitHub will show the **actual publication date**, so each draft embeds both dates explicitly and **must be published with `--prerelease` (`--latest=false`)**.

---

### Milestone Candidate 0 (Optional Light Tag Only — Not Recommended as Standalone GitHub Release)

- **Proposed Milestone Tag:** `milestone/2025-10-10-workspace-setup` *(or `v0.1.0` only if enumerating every phase)*
- **Release Title:** `v0.1.0 — Project Initialization, Architecture Visuals & Dataset Splitter (Historical Archive)`
- **Original Commit SHA:** `ffa67384a3241cab88cbb8685e03af4113be085c`
- **Original Commit Date:** `2025-10-10 11:45:00 +0530` (preceded by `9c217017` on `2025-10-03` and `4db37a94` on `2025-10-06`)
- **Features Actually Introduced:** `.gitignore`, `used dataset/.gitkeep`, initial SVG architecture/pipeline diagrams (`assets/*.svg`), and the initial interactive 2-way stratified dataset splitting script (`skin cancer metaheriquest/d1/split_dataset.py` using `random.seed(42)`).
- **Relevant Files & Directories:** `.gitignore`, `used dataset/.gitkeep`, `assets/`, `skin cancer metaheriquest/d1/split_dataset.py` (`9` files total at `ffa67384`).
- **Evidence:** `git ls-tree -r ffa67384` shows `9` tracked files and zero training notebooks or models.
- **Standalone Qualification:** **No (merge into `M1` or keep as Git-only tag).**

---

### Milestone Candidate 1 (`M1`): Hybrid Metaheuristic Image Enhancement HPO

- **Proposed Historical Tag:** `milestone/2025-11-04-metaheuristic-hpo` *(SemVer alternative if CI-guarded: `v0.2.0` pre-release)*
- **Release Title:** `v0.2.0 — Hybrid Metaheuristic Image Enhancement HPO (Historical Milestone — Oct–Nov 2025)`
- **Original Commit SHA:** `dd67be13242922168e6b33a87c0f3dcc5cf300af`
- **Original Commit Date:** `2025-11-04 16:30:00 +0530` (spanning `feeed526` on `2025-10-20` through `dd67be13` on `2025-11-04`)
- **Features Actually Introduced:** Sequential 5-stage metaheuristic hyperparameter optimization (`PSO -> GWO -> WOA -> GA -> HHO`) across 11 image enhancement parameters (`Untitled0.ipynb`), serialized HPO parameter output (`hpo_best_image_enhancement.json`), two result archives (`Enhancement_HPO_sample_then_full-*.zip`), convergence validation notebooks (`a1/Untitled0 (1).ipynb`, `(2).ipynb`), and batch image augmentation integration (`a2/vit_aug.ipynb`).
- **Relevant Files & Directories:** `skin cancer metaheriquest/Untitled0.ipynb`, `hpo_best_image_enhancement.json`, `Enhancement_HPO_sample_then_full-20251028T033052Z-1-001.zip`, `a1/`, `a2/vit_aug.ipynb` (`16` tracked files total at `dd67be13`).
- **Evidence:** Commits `feeed526`, `da79fd4b`, `44545518`, and `dd67be13`; `hpo_best_image_enhancement.json` (`fitness_full = 2.13293759` recorded in `Untitled0.ipynb` over external `n.zip`).
- **Standalone Qualification:** **Yes** (as a historical research milestone / pre-release). Note: Colab dataset `n.zip` is external and not in Git.

<details>
<summary>Draft Release Notes for M1 (dd67be13)</summary>

```markdown
# v0.2.0 — Hybrid Metaheuristic Image Enhancement HPO (Historical Milestone)

> **Historical Commit Date:** `2025-11-04 16:30:00 +0530` (work from `2025-10-03` to `2025-11-04`)  
> **Target Commit:** `dd67be13242922168e6b33a87c0f3dcc5cf300af`  
> **Notice:** Retroactive historical snapshot published alongside [`v1.0.0`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/releases/tag/v1.0.0). For current licensed, security-hardened tooling, use `v1.0.0`.

## Summary

Captures the project setup, initial stratified splitter (`split_dataset.py`), and completion of the sequential hybrid metaheuristic image-enhancement optimization pipeline (`PSO -> GWO -> WOA -> GA -> HHO`) in `skin cancer metaheriquest/`.

## Included in This Historical Commit

- Workspace configuration (`.gitignore`, `assets/*.svg`) and interactive stratified 2-way splitter (`skin cancer metaheriquest/d1/split_dataset.py`, `ffa67384`).
- 11-parameter enhancement optimization search (`skin cancer metaheriquest/Untitled0.ipynb`, `feeed526`).
- Saved optimal enhancement parameters and fitness logs (`hpo_best_image_enhancement.json`, `Enhancement_HPO_sample_then_full-20251028T033052Z-1-001.zip`, `da79fd4b`).
- Holdout convergence checks (`a1/`) and batch augmentation pipeline (`a2/vit_aug.ipynb`, `dd67be13`).

## Historical Limitations

- Notebooks target external Google Colab Drive archives (`/content/drive/MyDrive/n.zip`) excluded from Git.
- Pre-dates repository `LICENSE` (`Apache-2.0`) and `v1.0.0` reproducibility documentation.
```

</details>

---

### Milestone Candidate 2 (`M2`): CNN Baselines, Fine-Tuning & 20-Config Optimizer Benchmark

- **Proposed Historical Tag:** `milestone/2025-12-20-cnn-benchmarking` *(SemVer alternative: `v0.3.0` pre-release)*
- **Release Title:** `v0.3.0 — TensorFlow/Keras CNN Baselines, Fine-Tuning & 4-Optimizer Matrix (Historical Milestone — Nov–Dec 2025)`
- **Original Commit SHA:** `a7e0e827d438b9f9cba7d1e60aa2c5ea85aec838`
- **Original Commit Date:** `2025-12-20 15:10:00 +0530` (spanning `25` commits from `8e0787fa` on `2025-11-06` through `a7e0e827` on `2025-12-20`)
- **Features Actually Introduced:**
  - `6` baseline TF/Keras architectures (`Custom CNN`, `DenseNet201`, `EfficientNetB0`, `InceptionV3`, `MobileNetV3Large`, `ResNet152`) trained on binary `d.zip` (`8e0787fa`–`90233823`).
  - `5` two-stage fine-tuning notebooks using `MixUp` + `AdamW` (`59f6bd37`–`c30bc7cf`).
  - `5` EarlyStopping fine-tuning runs (`12823ae9`–`94f17fe9`).
  - `20`-configuration `(5 models × 4 optimizers)` benchmark matrix across `Adamax`, `AdamW`, `Nadam`, and `SGD` (`2b59bbca`–`a7e0e827`), reaching `89.85%` validation accuracy (`DenseNet201 + Nadam`) and saving `best_mobilenetv3large_model.keras` (`21.1 MB`, blob `16c99966022fcfb2751725f0aa76292d56d9f2a9`, `88.48%` val acc).
- **Relevant Files & Directories:** `6 models normal training/`, `5 model with finetune/`, `5 model with finetune early stopage/`, `5 models with 4 optimizers/` (`163` tracked files total at `a7e0e827`).
- **Evidence:** `git log` commits `8e0787fa`–`a7e0e827`; training plots, classification reports, and saved `.keras` artifact verified identical to HEAD blob.
- **Standalone Qualification:** **Yes** — strongest CNN research & checkpoint milestone of 2025. Discloses: `val_gen` augmentation in `17` notebooks, `CNN-SGD` JSON/plot-only folder (`3953330e`), and `89.85%` (vs. `57ed1274` message saying `"90.0%"`).

<details>
<summary>Draft Release Notes for M2 (a7e0e827)</summary>

```markdown
# v0.3.0 — CNN Baselines, Fine-Tuning & 20-Config Optimizer Matrix (Historical Milestone)

> **Historical Commit Date:** `2025-12-20 15:10:00 +0530` (`25` commits from `2025-11-06` to `2025-12-20`)  
> **Target Commit:** `a7e0e827d438b9f9cba7d1e60aa2c5ea85aec838`  
> **Notice:** Retroactive historical research snapshot. Use [`v1.0.0`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/releases/tag/v1.0.0) for current Apache-2.0 documentation and inference tooling.

## Summary

Completes systematic TensorFlow/Keras CNN experimentation across 6 backbones, 2 fine-tuning regimes (`MixUp`/`AdamW` and `EarlyStopping`), and a 20-configuration `(backbone × optimizer)` matrix on binary lesion data (`d.zip`: `2,637` train / `660` val).

## Included Experiments & Artifacts

- **Baseline CNNs (`6 models normal training/`, `2025-11-06`–`2025-11-17`):** Up to `89.39%` validation accuracy (`DenseNet201`).
- **Two-Stage Fine-Tuning (`5 model with finetune/`, `2025-11-19`–`2025-11-26`):** Up to `86.52%` val acc / `0.9444` Binary AUC (`MobileNetV3Large`).
- **EarlyStopping Regularization (`5 model with finetune early stopage/`, `2025-11-28`–`2025-12-05`):** Up to `86.97%` val acc (`MobileNetV3Large + Nadam`).
- **4-Optimizer Benchmark (`5 models with 4 optimizers/`, `2025-12-07`–`2025-12-20`):** Up to `89.85%` val acc (`DenseNet201 + Nadam`); includes `MobileNetV3Large-SGD/best_mobilenetv3large_model.keras` (`21.1 MB`, `88.48%` val acc).

## Historical Caveats

- Metrics are validation-split numbers on external `d.zip`; `17` TF/Keras notebooks enabled stochastic augmentations on `val_gen`.
- `CNN-SGD` contains `CNN-SGD.json` and plots without an `.ipynb` notebook (`3953330e`).
```

</details>

---

### Milestone Candidate 3 (`M3`): Attention Mechanisms (`CBAM`, `ResNet-CBAM`), `Swin Transformer` & `DermaViT`

- **Proposed Historical Tag:** `milestone/2026-01-04-attention-swin` *(SemVer alternative: `v0.4.0` pre-release)*
- **Release Title:** `v0.4.0 — CBAM Attention, ResNet-CBAM & Swin Transformer Exploration (Historical Milestone — Dec 2025–Jan 2026)`
- **Original Commit SHA:** `0d701f31df380476c3fc54344458efd540d0685f`
- **Original Commit Date:** `2026-01-04 16:30:00 +0530` (spanning `8` commits from `8cf52a06` on `2025-12-23` through `0d701f31` on `2026-01-04`; key Swin commit `82f6169b` on `2026-01-02`)
- **Features Actually Introduced:**
  - `CBAMTokens` hybrid ViT-B/16 experiments (`CBAM 87.47%`–`89.09%` on 70/30 split, commits `8cf52a06`–`3480d8a9`).
  - `ResNet50 + CBAM` spatial/channel attention (`resnet + CBAM 88.03%`, `89.85%`, `90.76%` val acc on 80/20 split, commits `85c7b7a2`, `debbfcbae`).
  - `Swin Transformer` (`swin_base_patch4_window7_224`) + Automatic Mixed Precision (`AMP`) + `FocalLoss` reaching `90.45%` and `91.36%` val acc (commit `82f6169b`, `2026-01-02`).
  - `SkinViT224` (`90.76%`) and `DermaViT224` (`91.97%` val acc, `0.9781` Macro AUC, commits `09a1467b`, `0d701f31`).
- **Relevant Files & Directories:** All 13 experiment folders inside `CBAM and other/` (`236` tracked files total at `0d701f31`).
- **Evidence:** `git log` commits `8cf52a06`–`0d701f31` with notebooks and accuracy/loss/ROC/confusion-matrix PNGs.
- **Standalone Qualification:** **Yes** — unifies CBAM attention, Swin Transformer, and initial ViT attention architectures from `CBAM and other/` cleanly without inflating single-commit Swin experiments into a tiny separate release.

<details>
<summary>Draft Release Notes for M3 (0d701f31)</summary>

```markdown
# v0.4.0 — CBAM Attention, ResNet-CBAM & Swin Transformer Exploration (Historical Milestone)

> **Historical Commit Date:** `2026-01-04 16:30:00 +0530` (`8` commits from `2025-12-23` to `2026-01-04`)  
> **Target Commit:** `0d701f31df380476c3fc54344458efd540d0685f` (includes Swin Transformer commit `82f6169b` on `2026-01-02`)  
> **Notice:** Retroactive historical research snapshot. Refer to [`v1.0.0`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/releases/tag/v1.0.0) for current documentation and tooling.

## Summary

Marks the transition from TF/Keras CNN benchmarks to PyTorch spatial/channel attention (`CBAM`), residual-attention backbones (`ResNet50 + CBAM`), hierarchical `Swin Transformer` (`AMP + FocalLoss`), and `DermaViT224` in `CBAM and other/`.

## Included Experiments (Validation Splits on External `d.zip`)

- **`ViT-B/16 + CBAMTokens` (70/30 split, `2,307 / 990`):** Reached `89.09%` validation accuracy (`CBAM 89.09%`).
- **`ResNet50 + CBAM` (80/20 split, `2,637 / 660`):** Improved from `88.03%` to `90.76%` val accuracy (`debbfcbae`, `2025-12-31`).
- **`Swin Transformer + AMP + FocalLoss` (`82f6169b`, `2026-01-02`):** Reached `90.45%` and `91.36%` (`0.9757` Macro AUC).
- **`SkinViT224` & `DermaViT224` (`09a1467b`, `0d701f31`):** Reached `90.76%` and `91.97%` val accuracy (`0.9781` Macro AUC).
```

</details>

---

### Milestone Candidate 4 (`M4`): 14-Class (37k Corpus) Scaling (`Meta-ViT`)

- **Proposed Historical Tag:** `milestone/2026-01-15-multiclass-37k` *(SemVer alternative: `v0.5.0` pre-release)*
- **Release Title:** `v0.5.0 — 14-Class 37k Multi-Class Scaling & Meta-ViT (Historical Milestone — Jan 2026)`
- **Original Commit SHA:** `6b95b446a3524e8a10341fb2d71557d16ef99d35`
- **Original Commit Date:** `2026-01-15 16:30:00 +0530` (spanning `6` commits from `70ea3b57` on `2026-01-05` through `6b95b446` on `2026-01-15`)
- **Features Actually Introduced:** Six multi-class `vit_base_patch16_224` notebooks (`skin_meta.ipynb`, `vit_aug_algo.ipynb`, `vit_algo.ipynb`, `vit.ipynb`, `meta_vit_fun.ipynb`, `meta_vit.ipynb`) + compressed evaluation result archives scaling across `14` lesion and viral classes (`36,656` total external images in `n.zip`, `29,322` train / `7,334` val), progressing from `89.86%` to `91.11%` val accuracy (`0.9915` Macro AUC) using differential learning rates and `WeightedRandomSampler`.
- **Relevant Files & Directories:** `37k dataset train models/{89.86%, 90.56%, 90.67%, 90.76%, 91.04%, 91.11%} 37k/` (`248` tracked files total at `6b95b446`).
- **Evidence:** `git log` commits `70ea3b57`–`6b95b446`; executed notebooks and packaged metric/confusion archives in `37k dataset train models/`.
- **Standalone Qualification:** **Yes** — distinct 14-class (`AK`, `BCC`, `BKL`, `Chickenpox`, `Cowpox`, `DF`, `HFMD`, `Healthy`, `MEL`, `Measles`, `Monkeypox`, `NV`, `SCC`, `VASL`) problem scale.

<details>
<summary>Draft Release Notes for M4 (6b95b446)</summary>

```markdown
# v0.5.0 — 14-Class 37k Multi-Class Scaling & Meta-ViT (Historical Milestone)

> **Historical Commit Date:** `2026-01-15 16:30:00 +0530` (`6` commits from `2026-01-05` to `2026-01-15`)  
> **Target Commit:** `6b95b446a3524e8a10341fb2d71557d16ef99d35`  
> **Notice:** Retroactive historical research snapshot. Refer to [`v1.0.0`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/releases/tag/v1.0.0) for current documentation.

## Summary

Scales dermatological classification from binary lesions to a 14-class, 36,656-image external corpus (`n.zip`: `29,322` train / `7,334` val) using `vit_base_patch16_224` with `WeightedRandomSampler` and differential learning rates.

## Progression Under `37k dataset train models/`

- `89.86% 37k/skin_meta.ipynb` -> `90.56% 37k/vit_aug_algo.ipynb` -> `90.67% 37k/vit_algo.ipynb` -> `90.76% 37k/vit.ipynb` -> `91.04% 37k/meta_vit_fun.ipynb` -> `91.11% 37k/meta_vit.ipynb` (`0.9915` Macro AUC).

## Historical Caveats

- External `n.zip` archive is not in Git; historical result ZIP filenames retain `diabetic_eye_results-*` Colab export prefixes.
```

</details>

---

### Milestone Candidate 5 (`M5`): Progressive Binary Vision Transformer Track (`VIT/`)

- **Proposed Historical Tag:** `milestone/2026-02-10-vit-progression` *(SemVer alternative: `v0.6.0` pre-release)*
- **Release Title:** `v0.6.0 — Progressive Binary ViT Experiments & PyTorch Checkpoint (Historical Milestone — Jan–Feb 2026)`
- **Original Commit SHA:** `7494be6c30009e6de8290d3a837f894e5501e980`
- **Original Commit Date:** `2026-02-10 17:15:00 +0530` (spanning `17` commits from `83192d17` on `2026-01-17` through `7494be6c` on `2026-02-10`)
- **Features Actually Introduced:**
  - `22` iterative folders under `VIT/` exploring `vit_base_patch16_224`, `vit_base_patch8_224`, `vit_large_patch16_224`, adapter modules, `OneCycleLR`/`CosineAnnealingLR`, SWA/EMA, MixUp/CutMix, and `FocalLoss`.
  - Validation accuracy progression from `87.42%` to `92.58%` on raw `d.zip`, and `94.70%` to `96.21%` (`96.06%` in `vit-96.06%`) on preprocessed `edited.zip`.
  - Saved PyTorch weights `VIT/vit-87.88%/final_vit_pytorch.pt` (`12.5 MB`, committed `c1582499` on `2026-01-19`) and `vit-97.70%` plot PNGs (`7494be6c` on `2026-02-10`).
- **Relevant Files & Directories:** `VIT/` (`22` subdirectories, `360` tracked files total at `7494be6c`).
- **Evidence:** `git log` commits `83192d17`–`7494be6c`; blob `8d5c74a5...` verified at `c1582499`.
- **Standalone Qualification:** **Yes** — with mandatory integrity notes: `final_vit_pytorch.pt` is `mobilenet_v3_large` (not ViT), `VIT/vit-97.70%/` has plot PNGs only (no notebook/weights), `edited.zip` preprocessing script is absent, and `617207ab` contained `import matplotlib.py` later removed on `2026-12-04`.

<details>
<summary>Draft Release Notes for M5 (7494be6c)</summary>

```markdown
# v0.6.0 — Progressive Binary ViT Experiments (Historical Milestone)

> **Historical Commit Date:** `2026-02-10 17:15:00 +0530` (`17` commits from `2026-01-17` to `2026-02-10`)  
> **Target Commit:** `7494be6c30009e6de8290d3a837f894e5501e980`  
> **Notice:** Retroactive historical research snapshot. For the verified TorchScript export of `final_vit_pytorch.pt` (`mobilenet_v3_large`), see [`v1.0.0`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/releases/tag/v1.0.0).

## Summary

Completes the 22-directory progressive Vision Transformer optimization series under `VIT/` across `d.zip` and `edited.zip`.

## Key Additions & Provenance Disclosures

- **Raw Binary Dataset (`d.zip`, `2,637 / 660`):** Iterative tuning (`vit-87.42%` through `vit-92.58%`).
- **PyTorch Checkpoint (`c1582499`, `2026-01-19`):** `VIT/vit-87.88%/final_vit_pytorch.pt` (`12.5 MB`, `87.88%` val acc) — verified to be a **`mobilenet_v3_large` `state_dict`** (`312` keys), not ViT.
- **Edited Binary Dataset (`edited.zip`, `2,637 / 660`):** `vit-94.70%` (`94.70%` / `96.21%`), `vit-95.45%`, `vit-95.76%`, and `vit-96.06%`.
- **Plot-Only Directory (`vit-97.70%`, `7494be6c`):** Contains 4 PNG plots (`645/660 = 97.73%` in confusion matrix); no training notebook or checkpoint was ever committed.
- `VIT/vit-91.36%/import matplotlib.py` (`617207ab`) was removed in `v1.0.0` (`b92f33b2`) as an ungrounded static plotting script.
```

</details>

---

### Milestone Candidate 6 (`M6`): Inference Prototypes, Web UI & Initial Technical README

- **Proposed Historical Tag:** `milestone/2026-02-25-inference-prototype` *(SemVer alternative: `v0.7.0` pre-release)*
- **Release Title:** `v0.7.0 — CLI & Flask Inference Prototypes and Initial README (Historical Milestone — Feb 2026)`
- **Original Commit SHA:** `7bb9c2d96a1a72b0d73008cc744e85524a693184`
- **Original Commit Date:** `2026-02-25 16:00:00 +0530` (spanning `12` commits from `c98a1be0` on `2026-02-11` through `7bb9c2d9` on `2026-02-25`)
- **Features Actually Introduced:**
  - TensorFlow/Keras CLI scripts (`skin cancer checker/*.py`, `output.txt`, `result.txt`, sample images `1.png`, `2.png`).
  - TorchScript serialization converter (`export_to_torchscript.py`), `labels.json` (`["benign", "malignant"]`), `requirements.txt`, `server.py`, `static/index.html`, deployment variants `d1/`, `d2/`, `d5/`, `df/`.
  - Initial `README.md` (`7bb9c2d9`, first documentation of the full project tree).
- **Relevant Files & Directories:** `skin cancer checker/`, `skin cancer deploy web page/`, `README.md` (`395` tracked files total at `7bb9c2d9`).
- **Evidence:** `git log` commits `c98a1be0`–`7bb9c2d9`.
- **Standalone Qualification:** **Yes (strictly as historical pre-release/prototype only).** **Do NOT recommend running this snapshot in production:** it lacks Apache-2.0 `LICENSE`, uses insecure `weights_only=False` fallbacks / `0.0.0.0` / `debug=True`, includes hardcoded Google Drive ID / random fallback predictions, and had preprocessing misalignment fixed later in `v1.0.0` (`aa1c91e1`, `d46b0198`).

<details>
<summary>Draft Release Notes for M6 (7bb9c2d9)</summary>

```markdown
# v0.7.0 — CLI & Flask Inference Prototypes (Historical Pre-Hardening Milestone)

> **Historical Commit Date:** `2026-02-25 16:00:00 +0530` (`12` commits from `2026-02-11` to `2026-02-25`)  
> **Target Commit:** `7bb9c2d96a1a72b0d73008cc744e85524a693184`  
> **Security Warning:** This commit pre-dates the security, licensing, and preprocessing parity fixes shipped in [`v1.0.0`](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/releases/tag/v1.0.0). Always use `v1.0.0` for local inference.

## Summary

Adds the first CLI prediction tools (`skin cancer checker/`), local PyTorch/Flask web inference prototypes (`skin cancer deploy web page/` including `d1`/`d2`/`d5`/`df` variants), and the initial project `README.md`.

## Included Components

- Keras CLI predictors and diagnostic logs (`skin cancer checker/`).
- TorchScript export script (`export_to_torchscript.py`), Flask server (`server.py`), web UI (`static/index.html`), binary `labels.json`, and 4 `timm` variants (`d1/`, `d2/`, `d5/`, `df/`).
- Initial project `README.md` (`7bb9c2d9`).
```

</details>

---

### Existing Published Release (Baseline — Must Remain Untouched)

- **Tag:** `v1.0.0` (annotated, `latest`)
- **Title:** `v1.0.0 — Initial Research Release`
- **Commit SHA:** `f14e1b56faa67d239a5ffc6d1bebf498030bab8d`
- **Commit Date Span Covered Since `7bb9c2d9`:** `2026-12-03 11:48:21 +0530` to `2026-12-04 11:34:39 +0530` (`12` commits: `0471d6f2`–`f14e1b56`)
- **Published Date on GitHub:** `2026-12-04T06:25:50Z`
- **Assets:** `scripted_mobilenet_v3.pt` (`13,435,293` B) + `checksums-v1.0.0.txt` (`91` B)
- **Status:** **Locked & untouched** (`https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/releases/tag/v1.0.0`).

---

## 6. Recommended Release History Strategy & Publication Order

Because `v1.0.0` is already published and `.github/workflows/release.yml` runs `python scripts/validate_repo.py` on every `v*` tag push, there are **two valid strategies**. Pick one explicitly before creating any tags:

### Option A — Recommended: Annotated Non-`v*` Milestone Tags + Release Timeline Table (Zero CI Breakage, Clean SemVer)

Create annotated milestone tags (e.g., `milestone/2025-11-04-metaheuristic-hpo` .. `milestone/2026-02-25-inference-prototype`) pointing to the verified historical commits above, and document the full chronology in `README.md` / `CHANGELOG.md` / `docs/development/releases.md`:

- **Why this is cleaner than retroactive `v0.x` GitHub Releases:**
  1. **Zero misleading dates on `/releases`:** GitHub Releases will not list `v0.x.0` items stamped *"December 2026"* *above* `v1.0.0`.
  2. **Zero GitHub Actions failures:** Tags matching `milestone/*` do **not** match `tags: ["v*"]` in `.github/workflows/release.yml`, so `validate-release` will not fail on missing `scripts/validate_repo.py`.
  3. **Clean forward SemVer sequence:** GitHub Releases remains strictly `v1.0.0` (Latest) -> future `v1.1.0`, `v1.2.0`, etc., matching mature open-source SemVer discipline.

### Option B — If Retroactive `v0.x.0` GitHub Releases Are Desired on `/releases`

If you specifically want clickable `v0.2.0`–`v0.7.0` entries visible on the GitHub Releases page (e.g., as pre-release historical checkpoints leading up to `v1.0.0`):

1. **Pre-requisite CI Guard (Mandatory First Step on `main`):** Update `.github/workflows/release.yml` on `main` so historical tags lacking `scripts/validate_repo.py` do not fail red (note: workflow files run from the checked-out historical tag on `push: tags`, OR trigger via `workflow_dispatch` on `main` — actually, GitHub Actions reads `.github/workflows/release.yml` **from the pushed tag ref itself** on `push: tags`! Since commits `9c217017`..`7bb9c2d9` have **no `.github/workflows/release.yml` file at all**, pushing a `v0.x.0` tag to an older commit will **NOT** run `release.yml` on `push: tags`, **HOWEVER** `release: types: [published]` reads `release.yml` from `default_branch` (`main`) when `target_commitish` isn't checked out OR checks out `refs/tags/v0.x.0` where `scripts/validate_repo.py` is absent!).
   - Therefore, in `.github/workflows/release.yml` on `main`, guard `python scripts/validate_repo.py` with `if [ -f scripts/validate_repo.py ]; then python scripts/validate_repo.py; else echo "Historical pre-validator tag; skipping."; fi`.
2. **Strict Publication Order & Flags:**
   Publish chronologically from oldest to newest (`v0.2.0` -> `v0.3.0` -> `v0.4.0` -> `v0.5.0` -> `v0.6.0` -> `v0.7.0`), **always passing `--prerelease` and `--latest=false`**, and never touching `v1.0.0`:
   1. `v0.2.0` -> `dd67be13242922168e6b33a87c0f3dcc5cf300af` (`2025-11-04`)
   2. `v0.3.0` -> `a7e0e827d438b9f9cba7d1e60aa2c5ea85aec838` (`2025-12-20`)
   3. `v0.4.0` -> `0d701f31df380476c3fc54344458efd540d0685f` (`2026-01-04`)
   4. `v0.5.0` -> `6b95b446a3524e8a10341fb2d71557d16ef99d35` (`2026-01-15`)
   5. `v0.6.0` -> `7494be6c30009e6de8290d3a837f894e5501e980` (`2026-02-10`)
   6. `v0.7.0` -> `7bb9c2d96a1a72b0d73008cc744e85524a693184` (`2026-02-25`)
3. **Accept Tradeoff:** GitHub Releases will still render their publication date as the 2026 date when you create them, and list them chronologically above `v1.0.0` (while `v1.0.0` keeps the `Latest` badge as long as `--latest=false` and `--prerelease` are used on every `v0.x.0`).

---

## 7. Next Steps (Awaiting Approval)

1. Review the verified milestone table above and confirm whether you prefer **Option A** (annotated `milestone/*` tags + release timeline docs, keeping GitHub Releases clean with `v1.0.0` first) or **Option B** (retroactive `--prerelease` `v0.2.0`–`v0.7.0` GitHub Releases with explicit historical date notices and CI guard).
2. Confirm whether `HISTORICAL_RELEASE_ROADMAP.md` should remain untracked locally, be committed to `main` (for instance under `docs/development/`), or be folded into `CHANGELOG.md` and `docs/development/releases.md` ahead of a future `v1.1.0` update.
