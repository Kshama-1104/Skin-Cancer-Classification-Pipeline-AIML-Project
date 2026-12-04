# Dataset Manifest & Reproducibility Status

This manifest inventories all external datasets and verified repository data artifacts referenced across the **78 experiment files** in this project, strictly separating **unavailable private Colab archives** from **verifiable repository files**.

> **Redistribution & Privacy Notice:** Raw medical/lesion image archives (`d.zip`, `edited.zip`, `n.zip`) are **not hosted** in this repository and contain no verified redistribution licenses inside the codebase. Do **not** upload raw patient/lesion archives directly to GitHub.

---

## 1. External Dataset Archives (`UNAVAILABLE` in Repository)

| Archive Path (Colab) | Notebook Count | Used In Tracks | Split & Image Counts | Class Schema | Verifiable Origin Evidence & Provenance | Redistribution License | Local Checksum |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| `/content/drive/MyDrive/d.zip` | `66` | TF/Keras CNN baselines, fine-tuning, early stopping, 20-optimizer matrix, `CBAM and other/`, `VIT/vit-87.42%`–`vit-92.58%` (incl. `vit-87.88%`) | `3,297` total (`2,637` train / `660` val in 80/20 `benign=360, malignant=300`; `2,307` train / `990` val in 70/30 `benign=561, malignant=429`) | `2` classes: `benign`, `malignant` | Folder layout `d/train/<class>`, `d/val/<class>`; upstream public source URL/citation not recorded in notebook code/outputs | Unverified upstream terms (external archive not included) | Unavailable (`N/A`) |
| `/content/drive/MyDrive/edited.zip` | `5` | `VIT/vit-94.70%` (`inception_enh.ipynb`, `vit_enh.ipynb`), `VIT/vit-95.45%`, `VIT/vit-95.76%`, `VIT/vit-96.06%` | `3,297` total (`2,637` train / `660` val; `benign=360, malignant=300`) | `2` classes: `benign`, `malignant` | Externally preprocessed/edited binary variant; **no committed enhancement script or parameter log reproduces `edited.zip` from `d.zip`** | Unverified upstream terms (external archive not included) | Unavailable (`N/A`) |
| `/content/drive/MyDrive/n.zip` | `10` | `37k dataset train models/` (`6` notebooks), `skin cancer metaheriquest/` (`Untitled0.ipynb`, `a2/vit_aug.ipynb`, `d1` notebooks) | `36,656` total (`29,322` train / `7,334` val) | `14` classes: `AK`, `BCC`, `BKL`, `Chickenpox`, `Cowpox`, `DF`, `HFMD`, `Healthy`, `MEL`, `Measles`, `Monkeypox`, `NV`, `SCC`, `VASL` | Preview paths in `a2/vit_aug.ipynb` show `ISIC_0024468.jpg`–`ISIC_0024763.jpg` under `n/train/AK/` (ISIC-style lesion filenames for neoplastic/benign classes combined with 6 viral/healthy categories); exact Kaggle/public bundle URL not embedded in notebooks | Unverified upstream terms (external archive not included) | Unavailable (`N/A`) |

---

## 2. Verified Repository Data & Checkpoint Artifacts (`AVAILABLE` in Git)

| Repository Artifact | Size | SHA-256 Digest | Verified Provenance & Identity |
| :--- | :---: | :--- | :--- |
| [VIT/vit-87.88%/final_vit_pytorch.pt](../../VIT/vit-87.88%25/final_vit_pytorch.pt) | `12.5 MB` (`13,085,163` B) | `5768d0cc2816a752db522cbae0216f22b48907f0c521004efc3c274a023b0589` | `OrderedDict` (`312` keys) trained in [VIT/vit-87.88%/vit.ipynb](../../VIT/vit-87.88%25/vit.ipynb) using `torchvision.models.mobilenet_v3_large` (`Linear(960, 256) -> Hardswish -> Dropout(0.2) -> Linear(256, 2)`) on `d.zip` (`87.88%` val acc). **Misnamed/misfiled as `vit` under `VIT/`; not ViT-Base.** |
| [5 models with 4 optimizers/MobileNetV3Large-SGD/best_mobilenetv3large_model.keras](../../5%20models%20with%204%20optimizers/MobileNetV3Large-SGD/best_mobilenetv3large_model.keras) | `21.1 MB` | `57d9cb3218838e9c18a64b17f89d025d664ff1b48ad06d105452cadb1efd4240` | Keras 3 ZIP (`config.json`, `metadata.json`, `model.weights.h5`; `Functional`) from `MobileNetV3Large-SGD.ipynb` (`88.48%` val acc on `d.zip`, noting `val_gen` applied stochastic augmentations). Requires TensorFlow 2.16+ / Keras 3. |
| [skin cancer metaheriquest/Enhancement_HPO_sample_then_full-20251028T033052Z-1-001.zip](../../skin%20cancer%20metaheriquest/Enhancement_HPO_sample_then_full-20251028T033052Z-1-001.zip) | Archived JSON/NPY | Verify with `sha256sum` locally | Output archive from [Untitled0.ipynb](../../skin%20cancer%20metaheriquest/Untitled0.ipynb) (`fitness_full = 2.13293759` over 36,656 images) containing `best_from_full.json` (`11` enhancement parameters). |
| [VIT/vit-97.70%/](../../VIT/vit-97.70%25) | 4 PNGs | See Git commit `7494be6c` | **Plot-only artifact:** Only `inception_repl_{accuracy,loss,confusion_matrix,roc}.png` were ever committed to Git history; no `.ipynb` source or weights file exists in repository history. Confusion matrix shows `645/660` (`97.73%`), while the folder label states `97.70%`. |

---

## 3. Supplying External Datasets & Reproducing Evaluation Cleanly

### Step 1: Prepare Local Directory Layout
Organize an external dataset (sourced under its upstream license terms, e.g., ISIC / HAM10000 for dermoscopic classes) into `<class>/` subfolders, then split into **3 isolated subsets** (`train/`, `val/`, `test/`) with a fixed seed using [split_dataset.py](../../skin%20cancer%20metaheriquest/d1/split_dataset.py):

```bash
python "skin cancer metaheriquest/d1/split_dataset.py" \
  --source-dir path/to/raw_by_class \
  --output-dir path/to/prepared_dataset \
  --train-ratio 0.70 \
  --val-ratio 0.15 \
  --test-ratio 0.15 \
  --seed 42 \
  --yes
```

*Resulting deterministic folder layout (`random.seed(42)`):*
```text
prepared_dataset/
├── train/<class>/
├── val/<class>/
└── test/<class>/      # Isolated held-out split; never used for checkpoint selection or augmentation search
```

### Step 2: Evaluate Saved Models on Frozen `test/` Without Validation Leakage
Use [scripts/evaluate_checkpoint.py](../../scripts/evaluate_checkpoint.py) to evaluate a checkpoint or TorchScript module deterministically on `test/` (with ImageNet `Resize(256) -> CenterCrop(224)` and zero test-time augmentations):

```bash
python scripts/evaluate_checkpoint.py \
  --model "skin cancer deploy web page/model_scripted.pt" \
  --test-dir path/to/prepared_dataset/test \
  --arch mobilenet_v3_large_256 \
  --seed 42 \
  --out-json reports/heldout_test_eval.json
```

> **Reporting Rule:** Historical notebook metrics in [experimental-results.md](experimental-results.md) are **validation-split metrics only** (and `17` TensorFlow/Keras baseline & optimizer notebooks evaluated `val_gen` with stochastic augmentations enabled). Never relabel those historical numbers as held-out test results; report newly executed `test/` evaluations separately with dataset origin, class counts, seed, and preprocessing mode.
