# Model Architectures

This document catalogs every neural network architecture implemented and executed in the repository, including exact framework, backbone identifiers, custom layers, and notable folder-vs-code naming discrepancies discovered during audit.

---

## 1. TensorFlow / Keras CNN Architectures

| Architecture | Input Size | Backbone Source | Classifier Head | Directories |
| :--- | :---: | :--- | :--- | :--- |
| **Custom Sequential CNN** | `128×128×3` | Custom (`Conv2D(32) -> Conv2D(64) -> Conv2D(128)` + `BatchNorm` + `MaxPool` + `Dropout`) | `Flatten -> Dense -> Dropout -> Softmax(2)` | `6 models normal training/cnn/`, `5 models with 4 optimizers/CNN-*/` |
| **DenseNet201** | `224×224×3` | `tf.keras.applications.DenseNet201` (ImageNet) | `GlobalAveragePooling2D` + `Dense(256, relu)` + `Softmax(2)` | `6 models normal training/desnet/`, `5 model with finetune/densnet-ft/`, `5 model with finetune early stopage/densenet-ft-e/`, `5 models with 4 optimizers/DenseNet201-*/` |
| **EfficientNetB0** | `224×224×3` | `tf.keras.applications.EfficientNetB0` (ImageNet) | `GlobalAveragePooling2D` / `pooling='avg'` + `Dense` + `Softmax(2)` | `6 models normal training/efficientnet/`, `5 model with finetune/efficient-ft/` & **`cnn-ft/`**, `5 model with finetune early stopage/effficient-ft-e/` & **`CNN-ft-e/`**, `5 models with 4 optimizers/EfficientNetB0-*/` |
| **InceptionV3** | `299×299×3` *(224 in some FT)* | `tf.keras.applications.InceptionV3` (ImageNet) | `GlobalAveragePooling2D` + `Dense` + `Softmax(2)` | `6 models normal training/inception/`, `5 model with finetune/inception-ft/`, `5 model with finetune early stopage/inception-ft-e/`, `5 models with 4 optimizers/InceptionV3-*/` |
| **MobileNetV3Large** | `224×224×3` | `tf.keras.applications.MobileNetV3Large` (ImageNet) | `GlobalAveragePooling2D` / `pooling='avg'` + `Dense` + `Softmax(2)` | `6 models normal training/mobilenet/`, `5 model with finetune/mobilenet-ft/`, `5 model with finetune early stopage/Mobilenet-ft-e/`, `5 models with 4 optimizers/MobileNetV3Large-*/` |
| **ResNet152** | `224×224×3` | `tf.keras.applications.ResNet152` (ImageNet) | `GlobalAveragePooling2D` + `Dense` + `Softmax(2)` | `6 models normal training/resnet/` |

> **Audit Clarification (`cnn-ft` & `CNN-ft-e`):** Although named `cnn-ft/` and `CNN-ft-e/`, both notebooks import and instantiate `tensorflow.keras.applications.EfficientNetB0`, not the custom 3-layer Sequential CNN.

---

## 2. PyTorch Attention Hybrid Architectures (`CBAM and other/`)

### ResNet50 + 2D CBAM
- **Implementations:** [resnet + CBAM 88.03%](../../CBAM%20and%20other/resnet%20+%20CBAM%2088.03%25/vit_enh.ipynb), [resnet + CBAM 89.85%](../../CBAM%20and%20other/resnet%20+%20CBAM%2089.85%25/resnet%20+%20CBAM.ipynb), [resnet + CBAM 90.76%](../../CBAM%20and%20other/resnet%20+%20CBAM%2090.76%25/resnet%20+%20CBAM.ipynb).
- **Modules:**
  - `ChannelAttention(in_planes, ratio=16)`: Parallel `AdaptiveAvgPool2d(1)` and `AdaptiveMaxPool2d(1)` passed through a shared `1×1` Conv bottleneck (`in_planes -> in_planes//ratio -> in_planes`) with `Sigmoid` gating.
  - `SpatialAttention(kernel_size=7)`: Concatenates channel-wise mean and max maps (`2` channels) followed by a `7×7` `Conv2d` (`padding=3`) and `Sigmoid` gating.
- **Integration:** Inserted after `layer3` and `layer4` in `89.85%`, and in a `ResNet50CBAM` wrapper in `88.03%` and `90.76%`.

### ViT + Token-Adapted CBAM (`CBAMTokens`)
- **Implementations:** [CBAM 87.47%](../../CBAM%20and%20other/CBAM%2087.47%25/inception_enh.ipynb), [CBAM 87.88%](../../CBAM%20and%20other/CBAM%2087.88%25/inception.ipynb), [CBAM 88.22%](../../CBAM%20and%20other/CBAM%2088.22%25/inceptionv3_enh.ipynb), [CBAM 88.48%](../../CBAM%20and%20other/CBAM%2088.48%25/inception.ipynb), [CBAM 89.09%](../../CBAM%20and%20other/CBAM%2089.09%25/inception.ipynb).
- **Modules:**
  - `ChannelAttentionToken`: Linear projection bottleneck (`channels -> channels//reduction -> channels`) over token embeddings.
  - `SpatialAttentionToken`: Applies `Conv1d(in_channels=2, out_channels=1, kernel_size=7, padding=3)` across the token sequence axis (`B × N × C`).
- **Audit Clarification:** Despite notebook filenames (`inception.ipynb`, `inception_enh.ipynb`, `inceptionv3_enh.ipynb`), all 5 executed runs use `BACKBONE = "vit"` (`vit_base_patch16_224` wrapped in `ViTWithTokenCBAM` / `SkinViT224_CBAM`).

---

## 3. Vision Transformer, Swin & PyTorch CNN Variants

| Model / Alias | Underlying Backbone (`timm` / `torchvision`) | Key Architectural Extensions | Locations |
| :--- | :--- | :--- | :--- |
| **ViT-Base/16** | `timm` `vit_base_patch16_224` | Standard `16×16` patch tokens (`768`-dim), `Dropout` head variants | `VIT/` (most iterations), `37k dataset train models/` (all 6 notebooks) |
| **DermaViT224 / SkinViT224** | `timm` `vit_base_patch16_224` | Domain experiment aliases via `MODEL_MAP` | `CBAM and other/Derma vit 91.97%/`, `CBAM and other/skin vit 90.76%/` |
| **ViT + Adapter** | `timm` `vit_base_patch16_224` | Residual bottleneck `Adapter` (`Linear -> ReLU -> Linear + Dropout`) | `VIT/vit-88.3%/vit (1).ipynb`, `VIT/vit-89.39%/vit.ipynb` |
| **ViT-Base/8** | `timm` `vit_base_patch8_224` | Finer `8×8` patch tokenization | `VIT/vit-89.09%/`, `VIT/vit-89.55%/`, `VIT/vit-95.45%/` |
| **ViT-Large/16** | `timm` `vit_large_patch16_224` | Larger transformer capacity + `OneCycleLR` + SWA | `VIT/vit-90.45%/vit_large.ipynb` |
| **ViT-Base/4 (fallback)** | `vit_base_patch4_224` (with `timm` fallback factory) | Patch-4 experiment wrapper | `CBAM and other/vit 88.94%/inception.ipynb` |
| **Swin Transformer** | `timm` `swin_base_patch4_window7_224` | Hierarchical shifted windows; AMP + `FocalLoss` in `91.36%` | `CBAM and other/Swin  90.45%/`, `CBAM and other/Swin + AMP 91.36%/` |
| **PyTorch MobileNetV3Large** | `torchvision.models.mobilenet_v3_large` | Custom `Linear(960, 256)` + `Dropout(0.2)` classifier (`final_vit_pytorch.pt`) | `VIT/vit-87.88%/vit.ipynb` *(filename/folder says `vit`, code builds `MobileNetV3Large`)* |
