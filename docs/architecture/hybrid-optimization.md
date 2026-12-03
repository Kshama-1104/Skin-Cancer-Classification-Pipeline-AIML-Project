# Hybrid Metaheuristic Image Enhancement

Located in [skin cancer metaheriquest/](../../skin%20cancer%20metaheriquest), the image enhancement pipeline formulates dermatological contrast and detail enhancement as an **11-dimensional black-box optimization problem** solved via a sequential hybrid metaheuristic loop.

---

## 1. Optimization Sequence

In [Untitled0.ipynb](../../skin%20cancer%20metaheriquest/Untitled0.ipynb), each generation sequentially updates a population of `POP_SIZE = 12` candidate vectors `v ∈ [0, 1]^11` across five metaheuristics for `MAX_ITER = 8` iterations (`SEED = 42`):

```mermaid
flowchart LR
    P0["Population P (N=12, D=11)"] --> PSO["1. PSO<br/>w=0.7, c1=1.5, c2=1.5"]
    PSO --> GWO["2. GWO<br/>alpha, beta, delta leaders<br/>a = 2*(1 - it/max_iter)"]
    GWO --> WOA["3. WOA<br/>encircling & spiral update (b=1.0)"]
    WOA --> GA["4. GA<br/>1-pt crossover (0.75) + Gaussian mut (0.08)"]
    GA --> HHO["5. HHO<br/>escaping energy E & soft/hard besiege"]
    HHO --> Clip["Clip to [0, 1]^11 & Evaluate"]
```

To keep wall-clock search tractable across 36,656 images:
1. **Subset Search Phase:** Evaluates all candidates on a reproducible random sample of `SAMPLE_SIZE = 3,000` images (using `multiprocessing.Pool` with `NUM_WORKERS = 6`).
2. **Full-Dataset Verification Phase:** Selects the `TOP_K_FINAL = 3` candidates and re-evaluates them across all `36,656` images.

---

## 2. 11-Parameter Search Space & Enhancement Pipeline

Each vector `v ∈ [0, 1]^11` is decoded deterministically (`decode_vector`) and applied in fixed order (`enhance_image_deterministic`):

| Parameter | Decoded Range | Transformation Stage |
| :--- | :--- | :--- |
| `clahe_prob` | `[0.0, 1.0]` | Alpha blend factor between original BGR and LAB-CLAHE image |
| `clahe_clip` | `[1.0, 8.0]` | `cv2.createCLAHE` clip limit on CIELAB `L` channel |
| `clahe_tile` | `(8,8)`, `(16,16)`, or `(32,32)` | `tileGridSize` thresholded at `v[2] < 0.33` / `< 0.66` |
| `brightness` | `[0.5, 1.7]` | `PIL.ImageEnhance.Brightness` (blended `0.6*orig + 0.4*jitter`) |
| `contrast` | `[0.5, 1.7]` | `PIL.ImageEnhance.Contrast` |
| `saturation` | `[0.5, 1.7]` | `PIL.ImageEnhance.Color` |
| `hue` | `[-0.2, 0.2]` | HSV hue shift (`hue * 180.0`) |
| `blur_sigma` | `[0.0, 3.0]` | `cv2.GaussianBlur` kernel `max(3, 2*round(3*sigma)+1)` |
| `sharpen` | `[0.0, 2.0]` | Unsharp mask weight (`cv2.addWeighted` with `sigmaX=1.0`) |
| `noise_std` | `[0.0, 0.05]` | Zero-mean Gaussian noise (`std * 255.0`), clipped `[0, 255]` |
| `unsharp_prob` | `[0.0, 1.0]` | Alpha blend factor between `blurred` and `sharpened` |

---

## 3. Objective Function & Verified Outputs

### No-Reference Quality Objective
For each image, the evaluator computes three grayscale metrics (`image_metrics_gray`) before (`orig`) and after (`enh`) enhancement:
- **Shannon Entropy** (`skimage.measure.shannon_entropy`)
- **Contrast** (grayscale pixel standard deviation `np.std(gray)`)
- **Edge Strength** (mean absolute `skimage.filters.sobel` gradient magnitude)

The fitness score is the mean weighted relative gain across evaluated images:

$$\text{Fitness} = \frac{1}{M} \sum_{k=1}^{M} \left( 0.45 \cdot \frac{E_{\text{enh}} - E_{\text{orig}}}{E_{\text{orig}} + \epsilon} + 0.30 \cdot \frac{C_{\text{enh}} - C_{\text{orig}}}{C_{\text{orig}} + \epsilon} + 0.25 \cdot \frac{G_{\text{enh}} - G_{\text{orig}}}{G_{\text{orig}} + \epsilon} \right)$$

> **Critical Methodological Distinction:** Because this objective optimizes **unsupervised no-reference image statistics** (entropy, contrast, Sobel edges) rather than classifier validation loss or AUC, it optimizes visual/structural contrast enhancement—**not** clinical diagnostic accuracy directly. Note that the optimal solution selected high `sharpen=2.0`, `clahe_clip=8.0`, and `noise_std=0.0373`, which naturally elevates entropy and edge magnitude.

### Verified Artifacts in Repository
1. **11-Parameter Full Run** ([Enhancement_HPO_sample_then_full-20251028T033052Z-1-001.zip](../../skin%20cancer%20metaheriquest/Enhancement_HPO_sample_then_full-20251028T033052Z-1-001.zip)):
   - `fitness_subset = 2.1100515198045153` (3,000 images)
   - `fitness_full = 2.132937591983258` (36,656 images)
   - Parameters: `clahe_prob=1.0`, `clahe_clip=8.0`, `clahe_tile=[32, 32]`, `brightness=1.2759`, `contrast=0.9493`, `saturation=1.6998`, `hue=0.1672`, `blur_sigma=0.3271`, `sharpen=2.0`, `noise_std=0.0373`, `unsharp_prob=1.0`.
2. **Earlier 9-Parameter Run** ([hpo_best_image_enhancement.json](../../skin%20cancer%20metaheriquest/hpo_best_image_enhancement.json)):
   - `best_fitness = 1.7029202118865945` (`pop_size = 10`, `max_iter = 8`, `sample_images = 200`).
3. **Full-Corpus Application** ([a2/vit_aug.ipynb](../../skin%20cancer%20metaheriquest/a2/vit_aug.ipynb)):
   - Processed `36,656 / 36,656` images (`0` failures) in `09:15`, exported `/content/drive/MyDrive/skin_lesion_dataset_enhanced.zip`, and computed paired `SSIM`, `PSNR`, entropy, contrast, and edge metrics for 6 preview images (`preview_metrics.csv`).
