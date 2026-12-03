<!--
Reusable GitHub Release Note Template for Skin-Cancer-Classification-Pipeline-AIML-Project.
Instructions before publishing:
1. Replace [Version] and Release Title with the exact SemVer tag (e.g., [v1.0.0] — Initial Research Release).
2. Remove ALL empty sections or placeholder comments prior to publishing. Never ship blank sections.
3. Explicitly specify dataset, split counts, validation vs. test status, and metric definitions for every reported number.
4. Only list validation commands that were actually executed and observed passing.
5. Attach and checksum (SHA-256) only verified, redistributable assets. Do not upload raw datasets or duplicate GitHub's auto-generated source ZIP/TAR archives.
-->

# [Version] — Release Title

<!-- One-to-two sentence concise summary of the research milestone or software update. -->

## Highlights

- <!-- Key milestone, verified capability, or primary benchmark improvement. -->

## What's New

- <!-- New scripts, CLI options, deployment features, or tooling additions. -->

## Research Updates

- <!-- New or refined model architectures, attention modules, optimization strategies, or experimental protocols. -->

## Performance and Evaluation

| Protocol & Dataset | Configuration | Split (Train / Val / Test) | Accuracy | Macro F1 | ROC-AUC | Evidence |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| <!-- e.g., Protocol A1 (d.zip) --> | <!-- Backbone + key settings --> | <!-- 2,637 / 660 / None --> | <!-- XX.XX% (Val) --> | <!-- 0.XX --> | <!-- 0.XXXX --> | <!-- Notebook / plot link --> |

## Improvements

- <!-- Code quality, reproducibility, documentation, CI validation, or runtime improvements. -->

## Bug Fixes

- <!-- Resolved bugs with affected paths and root-cause fixes. -->

## Breaking Changes

<!-- Include ONLY if checkpoint formats, CLI flags, API endpoints, dependencies, or directory paths changed incompatibly. Omit this entire section otherwise. -->

- <!-- Describe breaking change and migration steps. -->

## Validation

```bash
python scripts/validate_repo.py
```

- <!-- Exact commands executed and observed results (e.g., Markdown link/anchor count, YAML count, Python syntax check count, inference smoke test). -->

## Installation and Usage

```bash
git clone --branch [Version] --depth 1 https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project.git
cd Skin-Cancer-Classification-Pipeline-AIML-Project
python -m venv .venv
# Activate .venv, then install dependencies:
pip install -r "skin cancer deploy web page/requirements.txt"
```

- See [docs/guides/installation.md](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/blob/[Version]/docs/guides/installation.md) and [docs/guides/inference.md](https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project/blob/[Version]/docs/guides/inference.md) for environment setup and usage details.

## Limitations

- **Academic Research Only:** This release is intended strictly for research and educational use and is **not** certified for clinical diagnosis or patient care.
- <!-- Specific release limitations (e.g., validation-split metrics only without isolated test set, external dataset prerequisites). -->

## Assets

<!-- List ONLY verified uploaded release artifacts with architecture, preprocessing requirements, and SHA-256 checksums. GitHub automatically provides Source code (zip) and Source code (tar.gz). -->

| Artifact | Purpose & Model Architecture | Preprocessing / Format | SHA-256 Checksum |
| :--- | :--- | :--- | :--- |
| <!-- e.g., model_scripted.pt --> | <!-- Backbone, num_classes, label order --> | <!-- 224x224 RGB ImageNet norm, TorchScript --> | `<!-- sha256 -->` |
