# Testing & Validation

Because model training notebooks depend on external datasets (`d.zip`, `edited.zip`, `n.zip`) and multi-hour GPU runs, automated validation focuses on **fast, deterministic structural and syntax checks** locally and in GitHub Actions CI.

---

## 1. Automated Validation Script (`scripts/validate_repo.py`)

Run the repository validator locally before committing:

```bash
python scripts/validate_repo.py
```

This script verifies:
1. **Markdown Link & Anchor Integrity:** Checks every relative link and `#heading-anchor` across `README.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `CHANGELOG.md`, `.github/PULL_REQUEST_TEMPLATE.md`, and all files under `docs/`.
2. **Mermaid Code Blocks:** Verifies Mermaid fenced blocks in `README.md` and `docs/` have balanced quotes and non-empty diagram headers.
3. **YAML Syntax:** Validates `.github/ISSUE_TEMPLATE/*.yml` and `.github/workflows/*.yml` (when `PyYAML` is installed).
4. **Python Syntax Compilation:** Runs `py_compile.compile(..., doraise=True)` on every `.py` file across the repository.

---

## 2. GitHub Actions CI (`.github/workflows/ci.yml` & `release.yml`)

- **`ci.yml`** triggers on pushes and pull requests to `main`, installing `PyYAML` and running `python scripts/validate_repo.py`.
- **`release.yml`** runs with per-tag `concurrency` (`cancel-in-progress: false`) and read-only `contents: read` permissions on `push: tags: ["v*"]` and `release: [published]`, verifies SemVer tag format (`vMAJOR.MINOR.PATCH` or `-alpha.N`/`-beta.N`/`-rc.N`), and runs `python scripts/validate_repo.py` without auto-creating competing releases on tag pushes; an opt-in `workflow_dispatch` job can create a missing release idempotently without overwriting existing custom notes or assets.
- **Not run in CI:** GPU notebook execution, dataset downloading, model checkpoint uploading, and live Flask model inference (no GPU runners or external dataset secrets are configured in CI).

---

## 3. Manual Smoke Checks (When Modifying Inference Code)

When editing [export_to_torchscript.py](../../skin%20cancer%20deploy%20web%20page/export_to_torchscript.py) or [server.py](../../skin%20cancer%20deploy%20web%20page/server.py), install [skin cancer deploy web page/requirements.txt](../../skin%20cancer%20deploy%20web%20page/requirements.txt) in a virtual environment and verify:
```bash
python "skin cancer deploy web page/export_to_torchscript.py" --help
```
