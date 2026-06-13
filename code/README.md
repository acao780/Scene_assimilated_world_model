# Code

Purpose: this folder contains all runnable Python code and lightweight verification entry points.

Install dependencies first:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Recommended verification:

```bash
python run_this_for_full_verification.py
```

## One-Command Scripts

| Script | Purpose |
|---|---|
| `run_this_for_full_verification.py` | Compile source, train a tiny Moving-MNIST baseline, run ETKF, and print RMSE/PCC/information metrics. |
| `run_this_for_training_baseline.py` | Train only the Moving-MNIST open-loop forecast baseline. |
| `run_this_for_data_assimilation.py` | Run ETKF data-assimilation evaluation. If the default checkpoint is missing, it trains a small baseline first. |
| `run_this_for_ensemble_sweep.py` | Run a small ensemble-size sweep for quality-speed tradeoff. |

## Core Code Layout

- `src/da_video/`: dataset generation, models, observation operators, ETKF update, and metrics.
- `src/scripts/`: training, evaluation, plotting, retrieval, and qualitative-video scripts.
- `src/rgda_pipeline/`: retrieval-guided video world-model pipeline.
- `data/mnist/raw/`: small MNIST archives used by the reproducible Moving-MNIST experiments.
- `results/verification_smoke/`: stored smoke-test outputs from package preparation.

## Large-Model Pipeline

The full retrieval-guided Wan/Video-as-Prompt pipeline requires external model checkpoints and video datasets. See:

- `src/RGDA_PIPELINE.md`
- `src/scripts/requirements_rgda_pipeline.txt`
- `src/scripts/requirements_vap_wan_smoketest.txt`
- `environment-l40.yml`
