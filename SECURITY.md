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

### 1. PyTorch Deserialization (`torch.load`)
- `inference_utils.py`, `server.py`, `export_to_torchscript.py`, `d1/app.py`, `d2/app.py`, `d2/app1.py`, `d5/app.py`, and `df/app.py` enforce `torch.load(..., weights_only=True)` and reject arbitrary non-mapping `nn.Module` pickle checkpoints without falling back to unrestricted pickle deserialization (`weights_only=False`).
- **Guidance:** Prefer TorchScript archives (`torch.jit.load`) in `server.py`, require `torch>=2.1.0`, and set `MODEL_SHA256` whenever loading external checkpoints.

### 2. Flask Debug Mode & Network Binding
- All Flask inference servers (`server.py`, `d1/app.py`, `d2/app.py`, `d2/app1.py`, `d5/app.py`, `df/app.py`) default to `host="127.0.0.1"` and `debug=False` (configurable via `HOST`, `PORT`, and `FLASK_DEBUG=true`).
- **Guidance:** Never enable `FLASK_DEBUG=true` on a `0.0.0.0`-bound interface reachable over untrusted networks.

### 3. Upload Handling & Path Risks
- Flask servers configure `MAX_CONTENT_LENGTH = 16 MB` and `Image.MAX_IMAGE_PIXELS = 25_000_000`, validate uploaded extensions (`png`, `jpg`, `jpeg`, plus `webp` in `server.py` and `d5/app.py`), decode images in memory (`io.BytesIO`), and never write user filenames to disk.
- **Guidance:** Place servers behind a reverse proxy with TLS and rate limiting before shared network exposure.

### 4. External Weight Fetching & Dependencies
- `skin cancer deploy web page/df/app.py` removes hardcoded Google Drive IDs: remote download via `DRIVE_FILE_ID` (`gdown`) or `HF_HUB_REPO` (`huggingface_hub`) is opt-in only and **requires `MODEL_SHA256` verification**, discarding any unverified or mismatched download before model loading.
- Deployment variant lockfiles (`d1/`–`df/requirements.txt`) pin older versions (e.g., `Flask==3.0.0`, `torch==2.1.0`, `Pillow==10.1.0`); audit and upgrade dependencies when deploying in networked environments.
