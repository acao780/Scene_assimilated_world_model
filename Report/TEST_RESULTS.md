# Test Results

Date: 2026-06-13  
Package layout tested: `PPT_website/`, `code/`, `Report/`

## Summary

All lightweight local verification code, report build steps, and PPT website build steps passed. The controlled Moving-MNIST and latent ETKF results are reproducible directly from the `code/` folder. The full Wan/Video-as-Prompt qualitative pipeline depends on external model checkpoints and video datasets, so it was not rerun locally; its scripts, selected outputs, and reproduction instructions are included.

## Code Tests

Ran from `code/`.

| Test | Command | Result |
|---|---|---|
| Python source compilation | `python -m compileall src run_this_for_*.py` | Passed |
| Shell and Slurm syntax | `find src/scripts -type f \\( -name '*.sh' -o -name '*.slurm' \\) -print0 \| xargs -0 -n1 bash -n` | Passed |
| Full verification | `python run_this_for_full_verification.py --device cpu` | Passed |
| Baseline-only entry | `python run_this_for_training_baseline.py --device cpu --epochs 1 --train-sequences 8 --val-sequences 4 --batch-size 2 --latent-dim 16 --hidden-dim 16 --output-dir outputs/run_this_baseline_test` | Passed |
| DA-only entry | `python run_this_for_data_assimilation.py --device cpu --checkpoint outputs/run_this_baseline_test/best_model.pt --output-dir outputs/run_this_da_test --eval-sequences 2 --ensemble-size 4 --no-train-if-missing` | Passed |
| Ensemble sweep entry | `python run_this_for_ensemble_sweep.py --device cpu --checkpoint outputs/run_this_baseline_test/best_model.pt --output-dir outputs/run_this_sweep_test --eval-sequences 2 --ensemble-sizes 4,8 --no-train-if-missing` | Passed |

Key smoke metrics from `run_this_for_full_verification.py`:

- Open-loop RMSE: `0.393979`
- Open-loop PCC: `0.161840`
- DA RMSE: `0.392183`
- DA PCC: `0.162110`
- DA entropy: `-5.094218`
- DA relative entropy: `111.120540`
- DA mutual information: `0.982730`

Small ensemble sweep:

| Ensemble size | DA RMSE | DA PCC | Relative entropy | Mutual information |
|---:|---:|---:|---:|---:|
| 4 | 0.392183 | 0.162110 | 111.120540 | 0.982730 |
| 8 | 0.393095 | 0.162825 | 45.241733 | 0.907724 |

## Report Tests

Ran from `Report/`.

| Test | Command | Result |
|---|---|---|
| Rebuild final report PDF | `tectonic final_report.tex` | Passed |

Notes: LaTeX emitted only underfull hbox warnings. `final_report.pdf` was regenerated successfully from `final_report.tex`, `project_references.bib`, `neurips_2026.sty`, and local `assets/`.

## PPT Website and Presentation Tests

Ran from `PPT_website/`.

| Test | Command | Result |
|---|---|---|
| Install web dependencies | `npm install` | Passed |
| Dependency audit | `npm audit --omit=optional` | Passed, 0 vulnerabilities after upgrading Vite to 8.0.16 |
| Build website | `npm run build` | Passed |
| Python launcher syntax | `python -m py_compile run_this_for_web_presentation.py` | Passed |
| Rebuild presentation PDF | `tectonic rgda_presentation.tex` | Passed |

Notes: Beamer emitted only overfull box warnings. `rgda_presentation.pdf` was regenerated successfully after moving the needed slide images into `PPT_website/assets/`.

## Reproducibility Scope

Directly reproducible locally:

- Moving-MNIST generation and baseline training.
- Latent ETKF data-assimilation evaluation.
- RMSE, PCC, entropy, relative entropy, and mutual-information metrics.
- Ensemble-size tradeoff smoke experiment.
- Final report PDF build.
- PPT website build and presentation PDF build.

Requires external resources:

- Full Wan / Video-as-Prompt qualitative video generation.
- LanguageBind retrieval over an OpenVid-style video memory.

Those large-model steps require external checkpoints and datasets described in `code/src/RGDA_PIPELINE.md`, `code/src/scripts/requirements_rgda_pipeline.txt`, `code/src/scripts/requirements_vap_wan_smoketest.txt`, and `code/environment-l40.yml`.
