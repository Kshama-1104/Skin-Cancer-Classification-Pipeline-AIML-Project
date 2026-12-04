# Dataset Protocols

This repository does not redistribute raw medical images (see [used dataset/.gitkeep](../../used%20dataset/.gitkeep) and [Dataset Manifest](dataset-manifest.md)). All dataset statistics below are verified directly from executed notebook stdout logs and classification report `support` counts.

---

## Protocol A — Binary Malignancy Classification (`d.zip` and `edited.zip`)

- **Total Images:** `3,297`
- **Classes (`2`):** `benign`, `malignant`
- **Variants:**
  - `d.zip`: Standard binary dermoscopic dataset used in CNN, optimizer, Swin, ResNet+CBAM, Token-CBAM, and ViT runs up to `92.58%`.
  - `edited.zip`: Preprocessed/edited variant of the `3,297`-image binary dataset used in `VIT/vit-94.70%` through `VIT/vit-96.06%`.

### Split A1: Standard 80/20 Split
Used across `6 models normal training/`, `5 model with finetune/`, `5 model with finetune early stopage/`, `5 models with 4 optimizers/`, `CBAM and other/` (ResNet+CBAM, Swin, DermaViT, SkinViT, ViT), and `VIT/`:
- **Training Set:** `2,637` images
- **Validation Set:** `660` images (`360` benign, `300` malignant)
- **Independent Test Set:** None

### Split A2: 70/30 Stratified Shuffle Split
Used in `CBAM and other/CBAM 87.47%` through `CBAM 89.09%`:
- **Training Set:** `2,307` images
- **Validation Set:** `990` images (`561` benign, `429` malignant)
- **Independent Test Set:** None

---

## Protocol B — 14-Class Dermatological & Viral Classification (`n.zip`)

Used across all 6 experiments in [37k dataset train models/](../../37k%20dataset%20train%20models) and the full-dataset enhancement pipeline in [skin cancer metaheriquest/](../../skin%20cancer%20metaheriquest):

- **Total Images:** `36,656`
- **Split:** `29,322` training images (~80.0%) / `7,334` validation images (~20.0%)
- **Independent Test Set:** None
- **Class Count:** `14`

### Verified Class Labels & Training Distribution (`29,322` Training Samples)

| Index | Class Folder | Description / Clinical Context | Train Samples |
| :---: | :--- | :--- | :---: |
| 0 | `AK` | Actinic Keratosis | 693 |
| 1 | `BCC` | Basal Cell Carcinoma | 2,658 |
| 2 | `BKL` | Benign Keratosis-like Lesions | 2,099 |
| 3 | `Chickenpox` | Varicella (viral skin condition) | 900 |
| 4 | `Cowpox` | Cowpox (viral skin condition) | 792 |
| 5 | `DF` | Dermatofibroma | 191 |
| 6 | `HFMD` | Hand, Foot, and Mouth Disease | 1,932 |
| 7 | `Healthy` | Healthy skin control class | 1,368 |
| 8 | `MEL` | Melanoma | 3,617 |
| 9 | `Measles` | Measles (viral rash) | 660 |
| 10 | `Monkeypox` | Mpox (viral skin lesion) | 3,408 |
| 11 | `NV` | Melanocytic Nevi | 10,300 |
| 12 | `SCC` | Squamous Cell Carcinoma | 502 |
| 13 | `VASL` | Vascular Lesions | 202 |
| — | **Total** | **14 classes** | **29,322** |

> **Imbalance Handling:** Because `NV` (`10,300`) outnumbers `DF` (`191`) by ~53.9×, all 6 experiments in `37k dataset train models/` use PyTorch `WeightedRandomSampler` (`1 / class_count` weights) on the training loader.
