# Project Structure

This repository preserves all historical experiment directories intact so existing notebook paths, plots, and checkpoints remain traceable.

```text
Skin-Cancer-Classification-Pipeline-AIML-Project/
├── .github/
│   ├── ISSUE_TEMPLATE/
│   │   ├── bug_report.yml               # Bug report form
│   │   ├── config.yml                   # Issue template chooser settings
│   │   ├── experiment_proposal.yml      # New research experiment proposal form
│   │   ├── feature_request.yml          # Feature request form
│   │   └── reproducibility_issue.yml    # Research reproducibility issue form
│   ├── workflows/
│   │   ├── ci.yml                       # Lightweight Python, YAML, & link validation CI
│   │   └── release.yml                  # SemVer tag validation & idempotent workflow_dispatch guard
│   ├── PULL_REQUEST_TEMPLATE.md         # Contributor PR checklist
│   ├── RELEASE_TEMPLATE.md              # Standardized research release note template
│   └── release.yml                      # Auto-generated GitHub release note categories
├── .gitignore
├── CHANGELOG.md                         # Release & repository milestone log
├── CODE_OF_CONDUCT.md                   # Contributor Covenant v2.1
├── CONTRIBUTING.md                      # Research integrity & contributor guide
├── LICENSE                              # Apache License 2.0 (Copyright 2026 Kshama Mishra)
├── NOTICE                               # Apache-2.0 Section 4(d) attribution & dependency notices
├── pyproject.toml                       # Editable package definition & CLI entrypoints
├── README.md                            # Primary project landing page
├── SECURITY.md                          # Security & clinical disclaimer policy
├── requirements.txt                     # Unified root research, validation & inference dependencies
├── backend/                             # FastAPI AI Platform API, SQLAlchemy 2.x, Alembic & Docker stack
│   ├── alembic/                         # Normalized schema migrations
│   ├── app/                             # Auth, API keys, registry, inference, HPO, research, billing & admin
│   ├── tests/                           # Pytest API, security, migration & inference test suite
│   ├── Dockerfile                       # Multi-service production container image
│   └── docker-compose.yml               # PostgreSQL, Redis, FastAPI, Celery worker & Nginx stack
├── skin_cancer_pipeline/                # Unified research, inference, & optimization Python package
│   ├── cli/                             # CLI entrypoints (`experiment`, `infer`, `optimize`)
│   ├── experiment/                      # Config, data loading/splitting, models, trainer, eval, SVG charts
│   ├── inference/                       # Model registry, verified loader, predictor service, Flask REST API
│   └── optimization/                    # 11-param enhancement, fitness, PSO/GWO/WOA/GA/HHO, sensitivity & ablation
├── models/
│   └── registry.json                    # Verified checkpoint metadata & SHA-256 registry
├── tests/                               # Automated unit & integration test suite (`unittest`)
├── docs/                                # Modular technical & research documentation
│   ├── README.md
│   ├── architecture/                    # System, pipeline, model, & hybrid HPO docs
│   ├── development/                     # Structure, standards, testing, troubleshooting
│   ├── guides/                          # Install, dataset, train, eval, inference, repro
│   └── research/                        # Methodology, protocols, results, papers, patent
├── scripts/
│   ├── evaluate_checkpoint.py           # Reproducible held-out test/ evaluation CLI
│   └── validate_repo.py                 # Lightweight repo validator (CI & local)
├── assets/                              # SVG visual assets
├── 37k dataset train models/            # 6 ViT-B/16 experiments on 36,656-image, 14-class corpus
├── 5 model with finetune/               # 5 TF/Keras fine-tuning notebooks (MixUp + AdamW)
├── 5 model with finetune early stopage/ # 5 TF/Keras fine-tuning notebooks + EarlyStopping
├── 5 models with 4 optimizers/          # 20 notebooks (5 CNNs x 4 optimizers) + .keras checkpoint
├── 6 models normal training/            # 6 baseline TF/Keras CNN notebooks
├── CBAM and other/                      # ResNet50+CBAM, ViT+CBAMTokens, Swin+AMP, DermaViT224
├── VIT/                                 # 22 ViT/MobileNet experimental dirs (87.42%–97.70%)
├── skin cancer checker/                 # Legacy local Keras CLI scripts, logs, sample PNGs
├── skin cancer deploy web page/         # Flask server, TorchScript exporter, d1/d2/d5/df apps
├── skin cancer metaheriquest/           # Hybrid PSO+GWO+WOA+GA+HHO HPO & split_dataset.py
└── used dataset/                        # Placeholder directory for local raw datasets
```

---

## Directory Preservation Policy

- Do **not** rename or reorganize the historical experiment folders (`37k dataset train models/`, `5 models with 4 optimizers/`, `CBAM and other/`, `VIT/`, etc.) unless executing an explicitly approved refactoring milestone, as external links and experiment citations depend on these paths.
- Place any new standalone Python utilities under `scripts/` or dedicated feature modules rather than scattering one-off scripts inside experiment folders.
