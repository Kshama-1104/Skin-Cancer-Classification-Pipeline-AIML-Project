# Training Guide

Training pipelines are organized as self-contained notebooks intended primarily for Google Colab GPU environments.

---

## 1. Choosing an Experimental Track

| Goal | Directory | Recommended Starting Notebook |
| :--- | :--- | :--- |
| **Hybrid Enhancement Search (HPO)** | `skin cancer metaheriquest/` | [Untitled0.ipynb](../../skin%20cancer%20metaheriquest/Untitled0.ipynb) |
| **Apply Optimal Enhancement** | `skin cancer metaheriquest/a2/` | [vit_aug.ipynb](../../skin%20cancer%20metaheriquest/a2/vit_aug.ipynb) |
| **TF/Keras CNN Baseline** | `6 models normal training/` | [desnet_enh.ipynb](../../6%20models%20normal%20training/desnet/desnet_enh.ipynb) (`89.39%`) |
| **TF/Keras Optimizer Matrix** | `5 models with 4 optimizers/` | [DenseNet201-Nadam.ipynb](../../5%20models%20with%204%20optimizers/DenseNet201-Nadam/DenseNet201-Nadam.ipynb) (`89.85%`) |
| **CNN + 2D CBAM** | `CBAM and other/resnet + CBAM 90.76%/` | [resnet + CBAM.ipynb](../../CBAM%20and%20other/resnet%20+%20CBAM%2090.76%25/resnet%20+%20CBAM.ipynb) (`90.76%`) |
| **Swin Transformer + AMP** | `CBAM and other/Swin + AMP 91.36%/` | [Swin + AMP.ipynb](../../CBAM%20and%20other/Swin%20+%20AMP%2091.36%25/Swin%20+%20AMP.ipynb) (`91.36%`) |
| **Binary ViT (`d.zip`)** | `VIT/vit-92.58%/` | [vit_enh.ipynb](../../VIT/vit-92.58%25/vit_enh.ipynb) (`92.58%`) |
| **Binary ViT (`edited.zip`)** | `VIT/vit-96.06%/` or `VIT/vit-94.70%/` | [vit.ipynb](../../VIT/vit-96.06%25/vit.ipynb) (`96.06%`) or [vit_enh.ipynb](../../VIT/vit-94.70%25/vit_enh.ipynb) (`96.21%`) |
| **14-Class ViT (36,656 imgs)** | `37k dataset train models/` | [meta_vit.ipynb](../../37k%20dataset%20train%20models/91.11%25%2037k/meta_vit.ipynb) (`91.11%`) |

---

## 2. Adapting Colab Paths for Local or Drive Execution

Most notebooks define path constants near the top of Cell 0:
- `ZIP_PATH` (e.g., `"/content/drive/MyDrive/d.zip"` or `"/content/drive/MyDrive/n.zip"`)
- `TRAIN_DIR`, `VAL_DIR`
- `GRAPH_DIR`, `CHECKPOINT_PATH`, `FINAL_MODEL_PATH`

When running outside Google Colab:
1. Disable or guard `drive.mount(...)` (most PyTorch notebooks already wrap Colab Drive mounting in `if DRIVE_MOUNT:` or `try/except`).
2. Point `TRAIN_DIR` and `VAL_DIR` directly to your local extracted dataset folders and set `GRAPH_DIR` / `CHECKPOINT_PATH` to a writable local directory.

---

## 3. Compute & Runtime Notes

- **14-Class `vit_base_patch16_224` (`n.zip`):** Executed notebook logs report ~1,000–1,097 seconds (~16–18 minutes) per epoch on Colab GPU across 29,322 training / 7,334 validation images (`BATCH_SIZE=32`). A 14-epoch run takes ~4 hours.
- **Binary `3,297`-image runs:** Typically finish 26–38 epochs significantly faster, especially when `torch.cuda.amp.autocast` is enabled.
