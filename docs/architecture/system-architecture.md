# System Architecture

This repository implements a multi-track experimental research system alongside lightweight local inference prototypes. Training pipelines run primarily as self-contained Jupyter notebooks (designed for Google Colab GPU execution), while dataset splitting, TorchScript export, and REST inference run as standalone Python scripts.

---

## High-Level Architecture

```mermaid
flowchart TD
    subgraph Data["1. Data & Enhancement Layer"]
        RAW["External Dataset Archives<br/>(d.zip: 3,297 | edited.zip: 3,297 | n.zip: 36,656)"]
        SPLIT["Dataset Splitter<br/>skin cancer metaheriquest/d1/split_dataset.py"]
        HPO["Hybrid Metaheuristic HPO<br/>(PSO -> GWO -> WOA -> GA -> HHO)<br/>skin cancer metaheriquest/Untitled0.ipynb"]
        ENH["Batch Image Enhancement<br/>(LAB CLAHE + Color Jitter + Blur/Unsharp + Noise)<br/>skin cancer metaheriquest/a2/vit_aug.ipynb"]
        RAW --> SPLIT
        RAW --> HPO
        HPO -->|"11 optimal params JSON"| ENH
    end

    subgraph Training["2. Experimental Training Tracks (Notebooks)"]
        T1["Track 1: TF/Keras CNNs<br/>6 normal / 5 fine-tune / 5 early-stop"]
        T2["Track 2: Optimizer Matrix<br/>20 runs (5 CNNs x 4 optimizers)"]
        T3["Track 3: Attention & Swin<br/>ResNet50+CBAM, ViT+CBAMTokens, Swin+AMP"]
        T4["Track 4: Progressive ViT<br/>21 notebooks + plot-only 97.70%"]
        T5["Track 5: 14-Class Scaled ViT<br/>6 runs on 36,656 images (n.zip)"]
    end

    RAW --> T1 & T2 & T3 & T4 & T5
    ENH --> T4 & T5

    subgraph Eval["3. Validation & Artifacts"]
        METRICS["Validation Evaluation<br/>Accuracy, Precision/Recall/F1, Confusion Matrix, Macro/Binary AUC"]
        WEIGHTS["Saved Checkpoints<br/>best_mobilenetv3large_model.keras (21.1 MB)<br/>final_vit_pytorch.pt (12.5 MB state_dict)"]
        T1 & T2 & T3 & T4 & T5 --> METRICS
        T2 & T4 --> WEIGHTS
    end

    subgraph Inference["4. Local Inference & Deployment Prototypes"]
        EXP["TorchScript Exporter<br/>export_to_torchscript.py"]
        FLASK["Flask Web Servers<br/>server.py (port 8000) & d1/d2/d5/df (port 5000/5001)"]
        CLI["Legacy Keras CLI Checkers<br/>skin cancer checker/*.py"]
        WEIGHTS --> EXP --> FLASK
        WEIGHTS -.->|"local .keras models"| CLI
    end
```

---

## Component Boundaries

1. **Offline Research vs. Runtime Inference:**
   - All training, HPO, and validation reporting are contained inside Jupyter notebooks (`37k dataset train models/`, `5 model with finetune/`, `5 model with finetune early stopage/`, `5 models with 4 optimizers/`, `6 models normal training/`, `CBAM and other/`, `VIT/`, `skin cancer metaheriquest/`).
   - Runtime inference utilities live in [skin cancer deploy web page/](../../skin%20cancer%20deploy%20web%20page) (PyTorch/TorchScript + Flask) and [skin cancer checker/](../../skin%20cancer%20checker) (TensorFlow/Keras CLI scripts).
2. **External Storage Boundaries:**
   - Large dataset archives (`d.zip`, `edited.zip`, `n.zip`) and most Colab checkpoints (`/content/drive/MyDrive/*.pt`, `*.keras`) are **not** stored in Git.
   - Only two model checkpoints are committed in the repository:
     - [best_mobilenetv3large_model.keras](../../5%20models%20with%204%20optimizers/MobileNetV3Large-SGD/best_mobilenetv3large_model.keras)
     - [final_vit_pytorch.pt](../../VIT/vit-87.88%25/final_vit_pytorch.pt) (`torchvision.models.mobilenet_v3_large` `state_dict` with custom 256-unit classifier head)
3. **Deployment Variant Separation:**
   - [server.py](../../skin%20cancer%20deploy%20web%20page/server.py) loads a TorchScript `.pt` (or full `nn.Module`) model and serves [static/index.html](../../skin%20cancer%20deploy%20web%20page/static/index.html).
   - `d1/`, `d2/`, `d5/`, and `df/` instantiate `timm.create_model('vit_base_patch16_224', pretrained=False, num_classes=2)` and load a `state_dict` (`model.pt`). `df/app.py` additionally supports fetching `model.pt` via `gdown` or `huggingface_hub`.
