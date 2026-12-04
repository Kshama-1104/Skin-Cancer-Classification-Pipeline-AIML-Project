# Inference Guide

The repository provides shared safe-loading & preprocessing utilities ([inference_utils.py](../../skin%20cancer%20deploy%20web%20page/inference_utils.py)), a TorchScript exporter, a core TorchScript Flask server, four `timm`-based Flask deployment variants, and legacy Keras CLI utilities.

---

## 1. Exporting a PyTorch Checkpoint to TorchScript

Use [export_to_torchscript.py](../../skin%20cancer%20deploy%20web%20page/export_to_torchscript.py) to convert a PyTorch `state_dict` `.pt` file into a self-contained TorchScript module:

```bash
cd "skin cancer deploy web page"
python export_to_torchscript.py --checkpoint model.pt --out model_scripted.pt --image-size 224 --num-classes 2 --preset vit_b_16
```

**Supported `--preset` values:** `resnet18`, `resnet34`, `resnet50`, `mobilenet_v3_small`, `mobilenet_v3_large`, `mobilenet_v3_large_256`, `efficientnet_b0`, `efficientnet_b1`, `vit_b_16`, `vit_b_32`, `vit_l_16`, `vit_l_32`.

> **Committed Weight `VIT/vit-87.88%/final_vit_pytorch.pt` Provenance:**  
> Despite its filename (`final_vit_pytorch.pt`) and directory location (`VIT/vit-87.88%/`), [VIT/vit-87.88%/vit.ipynb](../../VIT/vit-87.88%25/vit.ipynb) is a **`MobileNetV3Large` PyTorch pipeline** (`torchvision.models.mobilenet_v3_large` with custom head `Linear(960, 256) -> Hardswish -> Dropout(0.2) -> Linear(256, 2)`, trained on `d.zip` at `IMG_SIZE=224` using `Resize(256) + CenterCrop(224)` and ImageNet normalization, reaching `87.88%` val acc). It is **not** compatible with `vit_base_patch16_224`. Use `--preset mobilenet_v3_large_256` to export it:
> ```bash
> cd "skin cancer deploy web page"
> python export_to_torchscript.py --checkpoint ../VIT/vit-87.88%/final_vit_pytorch.pt --out model_scripted.pt --image-size 224 --num-classes 2 --preset mobilenet_v3_large_256 --sha256 5768d0cc2816a752db522cbae0216f22b48907f0c521004efc3c274a023b0589
> ```

---

## 2. Running the Core Flask Inference Server (`server.py`) & Preprocessing Config

[server.py](../../skin%20cancer%20deploy%20web%20page/server.py) serves [static/index.html](../../skin%20cancer%20deploy%20web%20page/static/index.html) on port `8000` (configurable via `PORT`), reads class labels from [labels.json](../../skin%20cancer%20deploy%20web%20page/labels.json) (`["benign", "malignant"]`), and exposes `GET /health` and `POST /predict`.

All PyTorch Flask apps (`server.py` and `d1`–`df/app.py`) default to **`PREPROCESS_MODE=resize_crop`** (`RESIZE_SIZE=256` shorter-edge bilinear resize followed by `CenterCrop(224)` and ImageNet `MEAN/STD` normalization), matching `36+` PyTorch validation pipelines (override `RESIZE_SIZE=251` for `int(224 * 1.12)` ViT runs, or `PREPROCESS_MODE=direct_resize` for direct square resizing):

```powershell
cd "skin cancer deploy web page"
$env:MODEL_PATH = "model_scripted.pt"
$env:PREPROCESS_MODE = "resize_crop"
$env:RESIZE_SIZE = "256"
$env:IMAGE_SIZE = "224"
$env:MEAN = "0.485,0.456,0.406"
$env:STD = "0.229,0.224,0.225"
python server.py
```

Open `http://127.0.0.1:8000` in a browser.

---

## 3. `timm` Deployment Variants (`d1/`, `d2/`, `d5/`, `df/`)

All four variants instantiate `timm.create_model(MODEL_NAME, pretrained=False, num_classes=2)` (default `MODEL_NAME=vit_base_patch16_224`) and enforce `torch.load(..., weights_only=True)` `state_dict` weights (no unsafe pickle fallback):

| Variant | Port | Endpoints | Extra Capabilities |
| :--- | :---: | :--- | :--- |
| [d1/app.py](../../skin%20cancer%20deploy%20web%20page/d1/app.py) | `5000` | `/`, `/predict`, `/health`, `/stats` | Risk tiering (`get_risk_level`), research disclaimers, parameter count stats |
| [d2/app.py](../../skin%20cancer%20deploy%20web%20page/d2/app.py) & `app1.py` | `5000` / `5001` | `/`, `/predict`, `/health` | Basic image validity filter (`is_valid_skin_image`: min size 50×50, ≥10 unique pixels) & 0.55 confidence threshold |
| [d5/app.py](../../skin%20cancer%20deploy%20web%20page/d5/app.py) | `5000` | `/`, `/predict`, `/health` | Minimal binary classifier (`vit_base_patch16_224`) |
| [df/app.py](../../skin%20cancer%20deploy%20web%20page/df/app.py) | `5000` | `/`, `/predict`, `/health` | Multipart + `image_base64` JSON; env-configured `DRIVE_FILE_ID` or `HF_HUB_REPO` requiring matching `MODEL_SHA256` before loading |

---

## 4. Legacy Keras CLI Checkers (`skin cancer checker/`)

Scripts in `skin cancer checker/` expect local `.keras` files (`11.keras`, `cnn.keras`, `mobilenet.keras`, `efficientnet.keras`, `inception.keras`, `desnet.keras`) that are **not** included in the repository. Simulated/random fallback scoring (`np.random.normal` and synthetic dictionaries) in `advanced_predictor.py`, `simple_predictor.py`, and `ultimate_predictor.py` has been removed so synthetic values are never returned as model predictions; use `working_real_predictor.py` (with TF 2.16+) or `server.py` for genuine inference.
