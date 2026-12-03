## Summary

<!-- Concise description of what this PR changes and why. -->

## Type of Change

- [ ] Documentation update (`README.md`, `docs/`, guides, templates)
- [ ] Bug fix (inference, preprocessing, or training script)
- [ ] New research experiment or ablation
- [ ] Model or architecture contribution
- [ ] Security or CI/validation improvement
- [ ] Refactoring (no functional change to existing outputs)

## Files Affected

<!-- List key files/directories created or modified. -->

## Research or Implementation Rationale

<!-- Explain the engineering or scientific motivation for this change. -->

## Dataset and Experiment Protocol Changes

- **Protocol Affected:** [ ] Protocol A1 (Binary 2,637/660) | [ ] Protocol A2 (Binary 2,307/990) | [ ] Protocol B (14-class 29,322/7,334) | [ ] N/A
- **Split / Preprocessing / Hyperparameter Changes:** <!-- Specify any changes or write "None". -->

## Validation Performed

- [ ] `python scripts/validate_repo.py` passed locally
- [ ] `python -m py_compile` passed on modified Python files
- [ ] Inference / CLI smoke check run (if applicable): <!-- paste command & outcome -->

## Evidence and Outputs

<!-- For experiment PRs: attach exact validation/test metrics, notebook paths, and plot locations. -->

## Documentation Updates

- [ ] Updated `README.md` / `docs/` where behavior, results, or structure changed
- [ ] Updated `CHANGELOG.md` (if notable user-facing change)

## Research-Integrity Checklist

- [ ] Existing experimental notebooks, outputs, plots, and checkpoints were not accidentally deleted or altered
- [ ] All reported metrics explicitly state Training vs. Validation vs. Held-Out Test split
- [ ] No metrics, sample counts, publication statuses, or patent claims were extrapolated or fabricated

## Security Implications

- [ ] No secrets, API keys, credentials, or raw patient data are included
- [ ] Checked checkpoint loading (`torch.load`), Flask `debug` flags, and file upload handling (if applicable)
