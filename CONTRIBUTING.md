# Contributing to Skin Cancer Classification Pipeline

Thank you for contributing to this research repository! Whether you are fixing an inference bug, auditing reproducibility, improving documentation, or proposing a new dermatological imaging experiment, these guidelines help keep the codebase trustworthy, maintainable, and scientifically rigorous.

---

## Table of Contents

- [1. Welcome & Contribution Scope](#1-welcome--contribution-scope)
- [2. Language Policy](#2-language-policy)
- [3. Research-Integrity Principles](#3-research-integrity-principles)
- [4. Prerequisites & Environment Setup](#4-prerequisites--environment-setup)
- [5. Repository Architecture](#5-repository-architecture)
- [6. Coding Conventions](#6-coding-conventions)
- [7. Notebook Contribution Standards](#7-notebook-contribution-standards)
- [8. Dataset & Experiment Reporting Rules](#8-dataset--experiment-reporting-rules)
- [9. Model Checkpoint Requirements](#9-model-checkpoint-requirements)
- [10. Testing & Validation](#10-testing--validation)
- [11. Documentation Requirements](#11-documentation-requirements)
- [12. Security Expectations](#12-security-expectations)
- [13. Contribution Workflow](#13-contribution-workflow)
- [14. Pull Request Checklist](#14-pull-request-checklist)
- [15. Contribution Templates](#15-contribution-templates)

---

## 1. Welcome & Contribution Scope

Contributions are welcome across four main areas:
- **Reproducibility & Auditing:** Verifying notebook hyperparameters, dataset splits, and evaluation outputs.
- **Inference & Tooling:** Hardening [export_to_torchscript.py](skin%20cancer%20deploy%20web%20page/export_to_torchscript.py), [server.py](skin%20cancer%20deploy%20web%20page/server.py), and validation scripts in [scripts/](scripts/validate_repo.py).
- **Documentation:** Keeping [README.md](README.md) and [docs/](docs/README.md) accurate and synchronized with code.
- **Research Extensions:** Controlled ablations, explainability (Grad-CAM / Attention Rollout), or new experiments following the reporting standards below.

Please follow our [Code of Conduct](CODE_OF_CONDUCT.md) in all interactions.

---

## 2. Language Policy

**English is the primary language** for all issues, pull requests, commit messages, code comments, notebooks, and documentation so collaborators globally can search and review work consistently.

---

## 3. Research-Integrity Principles

1. **Preserve Existing Experimental Artifacts:** Do **not** delete, overwrite, or rewrite historical notebooks, executed outputs, evaluation PNGs, or saved checkpoints in `37k dataset train models/`, `5 model with finetune/`, `5 model with finetune early stopage/`, `5 models with 4 optimizers/`, `6 models normal training/`, `CBAM and other/`, `VIT/`, or `skin cancer metaheriquest/` unless fixing an explicitly verified bug.
2. **Never Fabricate or Alter Results:** Do not extrapolate unprinted metrics, round selectively, or combine results from incompatible splits (`80/20` vs. `70/30`), dataset variants (`d.zip` vs. `edited.zip`), or tasks (`2`-class vs. `14`-class).
3. **Separate Validation from Test Metrics:** Never present validation accuracy as held-out test accuracy.
4. **Distinguish Literature from Contribution:** Credit existing algorithms (ResNet, ViT, Swin, CBAM, CLAHE, PSO, GWO, WOA, GA, HHO) accurately without claiming them as inventions.

---

## 4. Prerequisites & Environment Setup

- **Python:** `3.10+`
- **Git:** Standard CLI
- **Virtual Environment & Dependencies:** Follow [docs/guides/installation.md](docs/guides/installation.md) (`pip install -r "skin cancer deploy web page/requirements.txt"` for inference, or the full PyTorch/TensorFlow/OpenCV stack for notebooks).

---

## 5. Repository Architecture

Review [docs/development/project-structure.md](docs/development/project-structure.md) and [docs/architecture/system-architecture.md](docs/architecture/system-architecture.md) before modifying files. Keep historical experiment directories intact and place new shared Python utilities in `scripts/` or dedicated modules.

---

## 6. Coding Conventions

- Follow [docs/development/coding-standards.md](docs/development/coding-standards.md).
- Avoid hardcoded local machine paths (`C:\Users\...`, `/content/drive/...`) in standalone `.py` scripts; use `argparse` or environment variables.
- Keep functions focused, typed, and documented with concise docstrings.

---

## 7. Notebook Contribution Standards

- Include a top Markdown header cell using the [Experiment Reporting Template](docs/guides/reproducibility.md#3-experiment-reporting-template-for-future-contributions).
- Group configurable parameters (`SEED`, `TRAIN_DIR`, `VAL_DIR`, `MODEL_NAME`, `EPOCHS`, `BATCH_SIZE`, `LR`) at the top of the first code cell.
- Retain cell outputs (`accuracy_score`, `classification_report`, confusion matrix, ROC-AUC) when submitting an executed experiment so claims are auditable.
- Strip `.ipynb_checkpoints/` and never commit Google Drive credentials or API tokens.

---

## 8. Dataset & Experiment Reporting Rules

Every new experiment or benchmark update **must** explicitly document:
1. **Dataset & Split:** Source archive/version, class list, exact train/val/test counts, and seed.
2. **Architecture:** Exact `timm`, `torchvision`, or `tf.keras.applications` identifier and any custom layers.
3. **Preprocessing & Augmentation:** Input size, normalization, CLAHE/metaheuristic parameters, MixUp/CutMix settings.
4. **Hyperparameters:** Batch size, epochs, learning rates, scheduler, weight decay, dropout.
5. **Optimizer & Loss:** Exact optimizer class and loss function (e.g., Cross-Entropy, Label Smoothing, Focal Loss).
6. **Evaluation Metrics:** Split type (Train / Val / Test), accuracy, macro/weighted precision, recall, F1, and ROC-AUC.
7. **Supporting Evidence:** Executed notebook logs, saved PNG plots, or classification report outputs.

---

## 9. Model Checkpoint Requirements

- Avoid committing large binary weights (>50 MB) directly to Git without prior maintainer approval.
- Whenever referencing an external checkpoint, record the exact model class, input resolution, `num_classes`, class label order (`labels.json`), and whether the file is a `state_dict` or TorchScript archive.

---

## 10. Testing & Validation

Before committing or opening a PR, run the lightweight validation suite locally:

```bash
python scripts/validate_repo.py
```

This checks Markdown links/anchors, Mermaid blocks, YAML templates/workflows, and Python syntax compilation (`py_compile`). See [docs/development/testing.md](docs/development/testing.md).

---

## 11. Documentation Requirements

- Update [README.md](README.md) and the relevant document under [docs/](docs/README.md) whenever adding features, CLI flags, datasets, or experimental results.
- Percent-encode spaces (`%20`), `%` (`%25`), and parentheses (`%28`/`%29`) in relative Markdown links.

---

## 12. Security Expectations

- Never commit `.env` files, API tokens, passwords, or private patient data.
- Validate uploaded image formats and paths in Flask handlers, avoid enabling `debug=True` in production configs, and read [SECURITY.md](SECURITY.md) before touching inference code.

---

## 13. Contribution Workflow

- **Repository Maintainer (`Kshama-1104`):** Works directly on `main` using conventional commits (`docs:`, `feat:`, `fix:`, `test:`, `refactor:`, `security:`, `perf:`) without force-pushing or rewriting published history.
- **External Contributors:** Fork the repository, commit changes on your fork, validate with `python scripts/validate_repo.py`, and open a Pull Request targeting `main` using [.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md).

---

## 14. Pull Request Checklist

- [ ] Changes are scoped, documented, and preserve existing research artifacts.
- [ ] `python scripts/validate_repo.py` passes with zero errors.
- [ ] All experiment metrics distinguish Validation vs. Held-Out Test splits and cite executed evidence.
- [ ] No secrets, raw datasets, or `.ipynb_checkpoints` are staged.

---

## 15. Contribution Templates

### New Experiment Summary Template
```markdown
- **Experiment Path:** `<folder>/<notebook>.ipynb`
- **Dataset & Split:** `<name>`, `<train>/<val>/<test>`, `SEED=<n>`
- **Architecture & Pretrained Weights:** `<model_id>`
- **Preprocessing & Augmentation:** `<size, norm, CLAHE/augmentations>`
- **Optimizer, Scheduler & Loss:** `<optimizer, lr, scheduler, loss>`
- **Validation Metrics:** Accuracy `<x%>`, Macro F1 `<x>`, Macro AUC `<x>`
- **Evidence:** Executed cell output + saved plots in `<folder>/`
```

### Bug Fix Summary Template
```markdown
- **Affected File(s):** `<path>`
- **Root Cause:** `<concise explanation>`
- **Fix Applied:** `<what changed>`
- **Verification:** `<exact command run and observed output>`
```

### Documentation Contribution Template
```markdown
- **Updated Docs:** `<README.md / docs/...>`
- **Source Verified Against:** `<code/notebook/plot path>`
- **Link & Anchor Check:** `python scripts/validate_repo.py` passed
```

### Model or Architecture Contribution Template
```markdown
- **Architecture Name & Base:** `<new module + base backbone>`
- **Modified Layers / Attention:** `<layer placement & parameter delta>`
- **Baseline Comparison (Same Split & Seed):** Baseline `<x%>` vs. Proposed `<y%>`
- **Inference Compatibility:** Tested with `export_to_torchscript.py` / `server.py` (y/n)
```
