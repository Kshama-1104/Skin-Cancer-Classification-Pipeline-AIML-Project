# Inference Guide

The repository provides a TorchScript exporter, a core TorchScript Flask server, four `timm`-based Flask deployment variants, and legacy Keras CLI utilities.

---

## 1. Exporting a PyTorch Checkpoint to TorchScript

Use [export_to_torchscript.py](../../skin%20cancer%20deploy%20web%20page/export_to_torchscript.py) to convert a PyTorch `state_dict` `.pt` file into a self-contained TorchScript module:

```bash
cd "skin cancer deploy web page"
python export_to_torchscript.py --checkpoint model.pt --out model_scripted.pt --image-size 224 --num-classes 2 --preset vit_b_16
```

**Supported `--preset` values:** `resnet18`, `resnet34`, `resnet50`, `mobilenet_v3_small`, `mobilenet_v3_large`, `mobilenet_v3_large_256`, `efficientnet_b0`, `efficientnet_b1`, `vit_b_16`, `vit_b_32`, `vit_l_16`, `vit_l_32`.

> **Exporting Committed Weight `VIT/vit-87.88%/final_vit_pytorch.pt`:**  
> Despite its filename, `final_vit_pytorch.pt` is a `state_dict` for `torchvision.models.mobilenet_v3_large` with a customized 2-layer head (`Linear(960, 256) -> Hardswish -> Dropout(0.2) -> Linear(256, 2)`), matching [VIT/vit-87.88%/vit.ipynb](../../VIT/vit-87.88%25/vit.ipynb). Use `--preset mobilenet_v3_large_256` to export it cleanly:
> ```bash
> cd "skin cancer deploy web page"
> python export_to_torchscript.py --checkpoint ../VIT/vit-87.88%/final_vit_pytorch.pt --out model_scripted.pt --image-size 224 --num-classes 2 --preset mobilenet_v3_large_256
> ```

---

## 2. Running the Core Flask Inference Server (`server.py`)

[server.py](../../skin%20cancer%20deploy%20web%20page/server.py) serves [static/index.html](../../skin%20cancer%20deploy%20web%20page/static/index.html) on port `8000` (configurable via `PORT`), reads class labels from [labels.json](../../skin%20cancer%20deploy%20web%20page/labels.json) (`["benign", "malignant"]`), and accepts `POST /predict` with multipart form field `image`.

```powershell
cd "skin cancer deploy web page"
$env:MODEL_PATH = "model_scripted.pt"
$env:IMAGE_SIZE = "224"
$env:MEAN = "0.485,0.456,0.406"
$env:STD = "0.229,0.224,0.225"
python server.py
```

Then open `http://localhost:8000` in a browser.

---

## 3. `timm` ViT Deployment Variants (`d1/`, `d2/`, `d5/`, `df/`)

All four variants instantiate `timm.create_model('vit_base_patch16_224', pretrained=False, num_classes=2)` and load a `model.pt` `state_dict`:

| Variant | Port | Endpoints | Extra Capabilities |
| :--- | :---: | :--- | :--- |
| [d1/app.py](../../skin%20cancer%20deploy%20web%20page/d1/app.py) | `5000` | `/`, `/predict`, `/health`, `/stats` | Risk tiering (`get_risk_level`), clinical disclaimers, parameter count stats |
| [d2/app.py](../../skin%20cancer%20deploy%20web%20page/d2/app.py) & `app1.py` | `5000` / `5001` | `/`, `/predict`, `/health` | Basic image validity filter (`is_valid_skin_image`: min size 50×50, ≥6 unique colors) & 0.55 confidence threshold |
| [d5/app.py](../../skin%20cancer%20deploy%20web%20page/d5/app.py) | `5000` | `/`, `/predict`, `/health` | Minimal `vit_base_patch16_224` binary classifier |
| [df/app.py](../../skin%20cancer%20deploy%20web%20page/df/app.py) | `5000` | `/`, `/predict`, `/health` | Multipart + `image_base64` JSON support; optional `gdown` Google Drive or `huggingface_hub` download |

---

## 4. Legacy Keras CLI Checkers (`skin cancer checker/`)

Scripts in `skin cancer checker/` expect local `.keras` files (`11.keras`, `cnn.keras`, `mobilenet.keras`, `efficientnet.keras`, `inception.keras`, `desnet.keras`) that are **not** included in the repository. Note that `advanced_predictor.py`, `simple_predictor.py`, and `ultimate_predictor.py` implement heuristic/simulated fallbacks built when TF 2.10 failed to load Keras 3 `.keras` files; use `working_real_predictor.py` or the PyTorch Flask suite for genuine model inference.
