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
Pinned minimum versions: `flask>=3.0.0`, `pillow>=10.0.0`, `torch>=2.1.0`, `numpy>=1.26.0`, `torchvision>=0.16.0`.

### Option B: `timm`-based Deployment Variants (`d1/`, `d2/`, `d5/`, `df/`)
Variants `d1`, `d2`, and `d5` pin `Flask==3.0.0`, `flask-cors==4.0.0`, `torch==2.1.0`, `torchvision==0.16.0`, `timm==0.9.12`, `Pillow==10.1.0`. Variant `df` additionally includes `gdown==4.7.1` and `huggingface-hub==0.18.1`:
```bash
pip install -r "skin cancer deploy web page/df/requirements.txt"
```

### Option C: Full Research Notebook Environment
Required across PyTorch/timm, TF/Keras, and OpenCV/skimage notebooks:
```bash
pip install torch torchvision timm tensorflow opencv-python-headless scikit-image scikit-learn matplotlib seaborn pillow tqdm jupyter
```

> **TensorFlow Compatibility Note:** Committed `.keras` checkpoints (such as [best_mobilenetv3large_model.keras](../../5%20models%20with%204%20optimizers/MobileNetV3Large-SGD/best_mobilenetv3large_model.keras)) were saved in Colab using modern Keras 3 (`tf.keras`) serialization (`keras.src.models.functional`). Loading them in older TensorFlow 2.10 environments will fail (see [Troubleshooting](../development/troubleshooting.md)).
