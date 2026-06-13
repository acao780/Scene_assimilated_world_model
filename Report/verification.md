# Verification Notes

Date: 2026-06-12  
Machine: local macOS workspace  
Purpose: confirm that the packaged source tree can run the lightweight Moving-MNIST and ETKF path end to end.

Update on 2026-06-13: the new one-command wrapper
`run_this_for_full_verification.py` was also executed successfully.

## Environment Note

The default `python3` in this directory resolved to a Homebrew Python without project packages. The Anaconda Python had the needed packages, but the user-site directory overrode its NumPy with a newer incompatible build. The smoke test therefore used:

```bash
PYTHONNOUSERSITE=1 /opt/anaconda3/bin/python3
```

This is equivalent to using a clean environment with the packages in `requirements.txt`.

## Commands Run

Recommended current command from the package root:

```bash
cd code
python run_this_for_full_verification.py
```

This wrapper performs the same three steps below and prints the purpose before running.
It writes fresh outputs to `code/outputs/run_this_full_verification/`.

```bash
python -m compileall src/da_video src/rgda_pipeline src/scripts
```

Result: passed.

```bash
PYTHONNOUSERSITE=1 /opt/anaconda3/bin/python3 src/scripts/train_baseline.py \
  --model openloop \
  --epochs 1 \
  --train-sequences 8 \
  --val-sequences 4 \
  --batch-size 2 \
  --latent-dim 16 \
  --hidden-dim 16 \
  --output-dir outputs/verification_baseline \
  --device cpu
```

Result: passed. The mini baseline wrote `best_model.pt`, `metrics.json`, and `sample_predictions.png`.

```bash
PYTHONNOUSERSITE=1 /opt/anaconda3/bin/python3 src/scripts/run_da_experiment.py \
  --checkpoint outputs/verification_baseline/best_model.pt \
  --eval-sequences 2 \
  --ensemble-size 4 \
  --latent-noise 0.03 \
  --hidden-noise 0.01 \
  --cell-noise 0.01 \
  --output-dir outputs/verification_da \
  --device cpu
```

Result: passed.

## Smoke Metrics

The smoke run is intentionally tiny and is not the reported experiment. It only checks code execution.

- Open-loop RMSE: `0.393979`
- Open-loop PCC: `0.161840`
- DA RMSE: `0.392183`
- DA PCC: `0.162110`
- DA entropy: `-5.094218`
- DA relative entropy: `111.120540`
- DA mutual information: `0.982730`
- Runtime ratio: `2.6295x`

Generated smoke outputs are stored in `code/results/verification_smoke/`.

## User-Facing Entry Points

| Script | Purpose |
|---|---|
| `run_this_for_full_verification.py` | One-command verification of compile, training, and ETKF evaluation. |
| `run_this_for_training_baseline.py` | Train only the lightweight Moving-MNIST forecast model. |
| `run_this_for_data_assimilation.py` | Run only the ETKF data-assimilation evaluation. |
| `run_this_for_ensemble_sweep.py` | Run a small ensemble-size tradeoff experiment. |
| `../PPT_website/run_this_for_web_presentation.py` | Launch the interactive Vite presentation. |
