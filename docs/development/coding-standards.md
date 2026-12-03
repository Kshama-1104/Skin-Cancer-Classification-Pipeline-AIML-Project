# Coding & Documentation Standards

## 1. Python Standards
- Target **Python 3.10+** compatibility across all CLI and inference scripts.
- Use clear type annotations and docstrings on public functions (`server.py`, `export_to_torchscript.py`, `scripts/validate_repo.py`).
- Avoid hardcoding machine-specific absolute paths (`C:\Users\...`, `/content/drive/...`) inside reusable Python modules; accept CLI arguments or environment variables with sensible relative defaults.
- Ensure every `.py` file passes `python -m py_compile` cleanly.

## 2. Jupyter Notebook Hygiene
- Preserve existing executed notebook outputs in archived experiment directories so reported metrics remain verifiable.
- For **new** notebooks:
  - Include a top Markdown cell using the [Experiment Reporting Template](../guides/reproducibility.md#3-experiment-reporting-template-for-future-contributions).
  - Keep configuration constants (`SEED`, `TRAIN_DIR`, `VAL_DIR`, `MODEL_NAME`, `EPOCHS`, `BATCH_SIZE`, `LR`) grouped at the top of Cell 0.
  - Never commit `.ipynb_checkpoints/` or embedded credentials/Google Drive tokens.

## 3. Markdown & Link Standards
- Percent-encode spaces (`%20`), `%` (`%25`), and parentheses (`%28`, `%29`) in relative Markdown file links so GitHub renders all links reliably.
- Label all reported accuracies explicitly as **Training**, **Validation**, or **Held-Out Test** metrics.
- Validate all Markdown links and heading anchors with `python scripts/validate_repo.py` before committing.

## 4. Git Commit Conventions (Direct-to-`main` Workflow)
- Repository maintainers work directly on `main` without creating feature branches or force-pushing.
- External contributors should fork and submit a Pull Request targeting `main`.
- Use conventional commit prefixes describing actual engineering or documentation changes:
  - `docs:` — documentation, guides, README, or template updates
  - `feat:` — new utilities, architectures, or experiment pipelines
  - `fix:` — bug fixes in inference, preprocessing, or training code
  - `test:` — validation scripts, unit tests, or CI checks
  - `refactor:` — structural improvements without changing experimental behavior
  - `security:` — security hardening or vulnerability fixes
  - `perf:` — runtime or memory optimizations
