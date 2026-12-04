# Installation & Environment Setup

This repository supports two primary environments:
1. **Local Inference & TorchScript Export** (`skin cancer deploy web page/`)
2. **Research Notebook Execution** (Google Colab GPU or local Jupyter with PyTorch / TensorFlow)

---

## 1. Clone the Repository

```bash
git clone https://github.com/Kshama-1104/Skin-Cancer-Classification-Pipeline-AIML-Project.git
cd Skin-Cancer-Classification-Pipeline-AIML-Project
```

---

## 2. Create a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
python -m venv .venv
source .venv/bin/activate
```

*Verified Python versions in repository logs/environment: Python 3.10+ (Windows TF logs show Python 3.10; repo validation runs on Python 3.11.9).*

---

## 3. Install Dependencies

### Option A: Local TorchScript Inference Server (`server.py` & `export_to_torchscript.py`)
Uses [skin cancer deploy web page/requirements.txt](../../skin%20cancer%20deploy%20web%20page/requirements.txt):
```bash
pip install -r "skin cancer deploy web page/requirements.txt"
```
Version bounds: `Flask>=3.0.0`, `Pillow>=10.1.0`, `numpy>=1.24.0,<2.0`, `torch>=2.1.0`, `torchvision>=0.16.0`.

### Option B: `timm`-based Deployment Variants (`d1/`, `d2/`, `d5/`, `df/`)
Variants `d1`, `d2`, `d5`, and `df` share identical core pins: `Flask==3.0.0`, `flask-cors==4.0.0`, `numpy>=1.24.0,<1.28.0`, `torch==2.1.0`, `torchvision==0.16.0`, `timm==0.9.12`, `Pillow==10.1.0`. Variant `df` additionally includes `gdown==4.7.1` and `huggingface-hub==0.18.1`:
```bash
pip install -r "skin cancer deploy web page/df/requirements.txt"
```

### Option C: Full Research, Validation & Inference Environment
Uses the unified root [requirements.txt](../../requirements.txt) covering PyTorch/`timm`, TensorFlow/Keras, OpenCV/`scikit-image`, `pandas`, `jupyter`, Flask, and `PyYAML`:
```bash
pip install -r requirements.txt
```

> **TensorFlow Compatibility Note:** Committed `.keras` checkpoints (such as [best_mobilenetv3large_model.keras](../../5%20models%20with%204%20optimizers/MobileNetV3Large-SGD/best_mobilenetv3large_model.keras)) were saved in Colab using modern Keras 3 (`tf.keras`) serialization (`keras.src.models.functional`). Loading them in older TensorFlow 2.10 environments will fail (see [Troubleshooting](../development/troubleshooting.md)).
