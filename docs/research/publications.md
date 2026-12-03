# Research Publications

This repository underpins the following academic research outputs. Only verified bibliographic details are included.

---

## 1. Published Book Chapter (Springer Nature)

- **Title:** *Transformer-Enhanced CNN Framework for Automated Skin Cancer Classification*
- **Authors:** Dhruv Tripathi, Milit Prakash Sahajwani, Kshama Mishra, Gagandeep Singh, Kartikeya Sharma, Piyush Bhushan Singh
- **Status:** **Published**
- **Book / Series:** *Emerging Technologies in Automation, Computation and Electronics* (*Lecture Notes in Electrical Engineering*, Vol. 1654), pp. 411–420
- **Publisher:** Springer Nature Switzerland, Cham
- **DOI:** [https://doi.org/10.1007/978-3-032-27343-7_35](https://doi.org/10.1007/978-3-032-27343-7_35)

### Technical Scope & Repository Mapping
The chapter investigates combining Convolutional Neural Network local feature representations with Vision Transformer global self-attention and transfer learning for automated benign-vs.-malignant skin lesion classification. In this repository, those methodologies correspond directly to:
- CNN transfer-learning & optimizer comparisons (`6 models normal training/`, `5 model with finetune/`, `5 models with 4 optimizers/`)
- Attention hybrids (`CBAM and other/resnet + CBAM *`, `CBAM and other/CBAM *` token-CBAM on ViT)
- Progressive Vision Transformer and Swin evaluations (`VIT/`, `CBAM and other/Swin *`, `Derma vit 91.97%`)

---

## 2. Manuscript Currently Under Review

- **Title:** *Parallel Fitness-Driven Adaptive Controller in a Hybrid Metaheuristic Framework for Dermatological Image Enhancement in Skin Cancer Detection*
- **Authors:** Repository owner Kshama Mishra and co-authors *(complete author order not stored in repository; withheld pending verification)*
- **Status:** **Under Review** *(not yet published; venue withheld pending peer-review outcome)*

### Technical Scope & Repository Mapping
This manuscript investigates a parallelized, fitness-driven hybrid metaheuristic optimization controller combining **PSO, GWO, WOA, GA, and HHO** to tune dermatological image enhancement parameters (LAB-space CLAHE, color/contrast adjustments, smoothing/sharpening) prior to downstream classification. In this repository, the corresponding implementation and artifacts reside in:
- Hybrid HPO search & multiprocessing fitness evaluation: [skin cancer metaheriquest/Untitled0.ipynb](../../skin%20cancer%20metaheriquest/Untitled0.ipynb)
- Discovered enhancement vectors & archives: [hpo_best_image_enhancement.json](../../skin%20cancer%20metaheriquest/hpo_best_image_enhancement.json), `Enhancement_HPO_sample_then_full-*.zip`
- Full-corpus image enhancement (`36,656` images): [skin cancer metaheriquest/a2/vit_aug.ipynb](../../skin%20cancer%20metaheriquest/a2/vit_aug.ipynb)
- Downstream 14-class ViT training runs: [37k dataset train models/](../../37k%20dataset%20train%20models)
