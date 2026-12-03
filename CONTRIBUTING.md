# Contributing to Skin Cancer Classification Pipeline

Thank you for your interest in contributing to this research repository. Please follow these guidelines to help preserve experimental integrity and documentation accuracy.

## Contribution Principles

1. **Preserve Research Artifacts:** Do not delete, overwrite, or alter existing experimental notebooks, plots, outputs, or saved checkpoints unless explicitly fixing a verified bug in an agreed refactoring PR.
2. **Evidence-Based Claims:** Any reported metric must match executed notebook outputs or script logs, clearly distinguishing validation metrics from held-out test metrics.
3. **Clinical Safety:** Never present models or inference interfaces as clinical diagnostic tools.

## How to Contribute

1. **Fork & Branch:** Fork the repository and create a descriptive branch from `main` (e.g., `docs/improve-vit-notes`, `fix/torchscript-export`, `feat/gradcam-visualization`).
2. **Environment Setup:** Set up a Python virtual environment as described in [README.md](README.md#installation-and-environment-setup).
3. **Scope Your Changes:**
   - Keep pull requests focused on a single concern (documentation, bug fix, preprocessing, evaluation, or deployment).
   - If adding a new experiment notebook, document the dataset split, backbone, optimizer, hyperparameters, and validation metrics cleanly.
   - Avoid committing large dataset archives, raw images, or temporary `.ipynb_checkpoints` directories.
4. **Verify Before Opening a PR:**
   - Check that all relative links in Markdown files resolve to valid repository paths.
   - Verify Python scripts parse and pass basic syntax/import checks (`python -m py_compile <file>`).
   - Ensure no API keys, credentials, or personal paths/secrets are committed.
5. **Open a Pull Request:** Fill out the [Pull Request Template](.github/PULL_REQUEST_TEMPLATE.md) targeting `main`.

## Reporting Bugs or Suggesting Features

- Use the **Bug Report** issue template for broken scripts, dependency mismatches, or documentation errors.
- Use the **Feature Request** issue template for new preprocessing filters, XAI visualizations, or deployment improvements.
