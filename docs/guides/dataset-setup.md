# Dataset Setup

Raw image datasets are external to this repository ([used dataset/.gitkeep](../../used%20dataset/.gitkeep)) and were originally mounted from private Google Drive archives during Colab execution (`d.zip`, `edited.zip`, `n.zip`).

---

## 1. Sourcing External Dermatological Images

Because private research ZIP archives are **not** hosted on public URLs in this repository, contributors reproducing experiments must prepare their own local datasets matching the class schemas below:
- **Binary Malignancy Schema (`2` classes):** Organize dermoscopic lesion images (such as benign vs. malignant subsets sourced from public ISIC / HAM10000 archives under their respective upstream data-use terms) into `benign/` and `malignant/`.
- **14-Class Dermatological & Viral Schema (`14` classes):** Combine neoplastic/benign dermoscopic categories (`AK`, `BCC`, `BKL`, `DF`, `MEL`, `NV`, `SCC`, `VASL`) with viral/healthy skin categories (`Chickenpox`, `Cowpox`, `HFMD`, `Healthy`, `Measles`, `Monkeypox`) matching [Dataset Protocols](../research/dataset-protocols.md).

> **Reproducibility & Release Limitation:** Without public mirrors or file hashes for the original `d.zip`, `edited.zip`, and `n.zip` archives, external researchers can run identical training/enhancement code on custom or public datasets matching these folder schemas, but cannot guarantee bit-exact replication of historical Colab validation percentages.

---

## 2. Expected Directory Layout

All PyTorch (`torchvision.datasets.ImageFolder`) and TensorFlow (`image_dataset_from_directory`) notebooks expect class-subdirectories under `train/` and `val/`:

```text
dataset_root/
├── train/
│   ├── benign/        # or 14 class folders: AK, BCC, BKL, ...
│   └── malignant/
└── val/
    ├── benign/
    └── malignant/
```

For Binary Classification (`d.zip` / `edited.zip`), verify `2,637` training and `660` validation images (`80/20`), or `2,307 / 990` (`70/30` for Token-CBAM runs).  
For 14-Class Classification (`n.zip`), verify `29,322` training and `7,334` validation images across all 14 classes listed in [Dataset Protocols](../research/dataset-protocols.md).

---

## 3. Splitting an Unsplit Dataset (`split_dataset.py`)

[skin cancer metaheriquest/d1/split_dataset.py](../../skin%20cancer%20metaheriquest/d1/split_dataset.py) copies `.png`, `.jpg`, and `.jpeg` images from class subdirectories into `train/` and `val/` with `random.seed(42)`.

**Important Usage Details:**
- The script does **not** accept CLI arguments (`--source_dir`, etc.).
- Configuration variables are defined inside `main()`:
  - `source_directory = "a1"`
  - `train_ratio = 0.8`
  - `val_ratio = 0.2`
  - `random_seed = 42`
- It prompts interactively (`Do you want to proceed with the split? (y/n):`).

To run it:
```bash
# Edit source_directory / ratios inside split_dataset.py first if needed
python "skin cancer metaheriquest/d1/split_dataset.py"
```

---

## 4. Applying Metaheuristic Enhancement (`vit_aug.ipynb`)

If reproducing the enhanced dataset used in 14-class experiments:
1. Run [skin cancer metaheriquest/Untitled0.ipynb](../../skin%20cancer%20metaheriquest/Untitled0.ipynb) to search optimal enhancement parameters, or use the verified `best_from_full` vector embedded in [skin cancer metaheriquest/a2/vit_aug.ipynb](../../skin%20cancer%20metaheriquest/a2/vit_aug.ipynb).
2. Update `ZIP_PATH`, `EXTRACT_DIR`, `ENHANCED_ROOT`, and `OUTPUT_ZIP_NAME` at the top of `vit_aug.ipynb` and run Cell 0 to generate the enhanced archive.
