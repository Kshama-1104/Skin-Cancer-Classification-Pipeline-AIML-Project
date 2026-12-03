# Security Policy

## Scope

This repository contains research notebooks, pretrained model weights, CLI utilities, and local Flask inference prototypes (`skin cancer deploy web page/`). None of the included web servers are hardened for direct public internet exposure without additional authentication, rate limiting, and TLS termination.

## Reporting a Vulnerability

If you discover a security vulnerability (for example, unsafe model deserialization via `torch.load`, arbitrary file upload handling, path traversal, or dependency vulnerabilities):

1. **Do not** disclose the vulnerability in a public GitHub issue.
2. Report it privately using GitHub's **Private Vulnerability Reporting** ("Security" tab -> "Report a vulnerability") on this repository, if enabled, or contact the repository owner (`@Kshama-1104`) directly via GitHub.
3. Include a clear description of the affected file(s), reproduction steps, potential impact, and any suggested remediation.

## Security Considerations for Users

- **Checkpoint Loading:** PyTorch `torch.load(...)` without `weights_only=True` uses `pickle` under the hood; only load `.pt` checkpoints from trusted sources. Prefer TorchScript exports (`torch.jit.load`) for inference.
- **Flask Development Mode:** Several deployment variant scripts (`d1/app.py`, `d2/app.py`, `df/app.py`) default to `debug=True` for local testing. Always disable Flask debug mode before deploying in any shared or networked environment.
- **Medical Disclaimer:** This codebase is strictly for academic research and is not certified for clinical or diagnostic use.
