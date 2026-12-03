# Security Policy

## Scope & Research Disclaimer

This repository contains academic research notebooks, pretrained model checkpoints, CLI prediction utilities, and local Flask inference prototypes ([skin cancer deploy web page/](skin%20cancer%20deploy%20web%20page)).

> **Medical & Clinical Disclaimer:** This software is strictly **academic research software** and is **not** a certified medical device. It must **not** be used for clinical diagnosis, medical screening, treatment decisions, or patient care.

None of the Flask servers in this repository are hardened for direct public internet deployment without adding authentication, TLS termination, rate limiting, and reverse-proxy isolation.

---

## Reporting a Vulnerability

If you discover a security issue in any script, dependency specification, or web interface:

1. **Do not** disclose the vulnerability in a public GitHub issue or pull request.
2. Report it privately via GitHub **Private Vulnerability Reporting** (**Security** tab → **Advisories** → **Report a vulnerability**) on this repository when enabled.
3. Provide the affected file path(s), reproduction steps, potential impact, and suggested remediation if known.

---

## Project-Specific Security Considerations

### 1. Unsafe PyTorch Deserialization (`torch.load`)
- Several scripts (`server.py`, `export_to_torchscript.py`, `d1/app.py`, `d2/app.py`, `d5/app.py`, `df/app.py`) call `torch.load(...)` without `weights_only=True`.
- Standard `torch.load` uses Python `pickle`, which can execute arbitrary code when loading untrusted `.pt` files.
- **Guidance:** Only load `.pt` checkpoints you trained or explicitly trust; prefer TorchScript archives (`torch.jit.load`) for inference in `server.py`.

### 2. Flask Debug Mode & Network Binding
- Variants `d1/app.py`, `d2/app.py`, `d2/app1.py`, `d5/app.py`, and `df/app.py` start Flask with `debug=True` and `host='0.0.0.0'`.
- Exposing Werkzeug's interactive debugger on `0.0.0.0` allows arbitrary code execution from the network if reachable.
- **Guidance:** Bind to `127.0.0.1` for local use and always set `debug=False` (as in `server.py`) outside isolated local testing.

### 3. Upload Handling & Path Risks
- Flask `/predict` endpoints process uploaded image bytes in memory via `PIL.Image.open(io.BytesIO(...))` and validate extensions (`png`, `jpg`, `jpeg`) in `d1`, `d2`, and `df`.
- **Guidance:** Enforce Flask `MAX_CONTENT_LENGTH` before production/shared use to mitigate oversized image / decompression-bomb memory exhaustion (`Image.MAX_IMAGE_PIXELS`). Never construct filesystem paths from user-supplied `image_file.filename`.

### 4. External Weight Fetching & Dependencies
- `skin cancer deploy web page/df/app.py` can download `model.pt` from a hardcoded Google Drive `DRIVE_FILE_ID` via `gdown` or from `HF_HUB_REPO` via `huggingface_hub`. Verify model provenance and checksums before loading external weights.
- Deployment variant lockfiles (`d1/`–`df/requirements.txt`) pin older versions (e.g., `Flask==3.0.0`, `torch==2.1.0`, `Pillow==10.1.0`); audit and upgrade dependencies when deploying in networked environments.
