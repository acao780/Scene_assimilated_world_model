# Scene-Assimilated Video World Models

Student: Daniel Yu, 2025611036  
Team size: 1  
Role: project design, Python implementation, experiments, report writing, and presentation.

## 1. Problem Statement and Motivation

Modern image-to-video models can generate visually plausible clips from one anchor image and a short text prompt, but the rollout is usually open-loop. After generation begins, the model has no explicit observation-feedback mechanism to correct geometry drift, weak motion, or physically implausible state transitions. This project studies whether ideas from data assimilation can make video world-model rollouts more observation-aware.

The core question is: can a retrieved real-video trajectory act as an external observation that corrects under-specified latent video dynamics?

## 2. Main Features

- A controlled Moving-MNIST benchmark with an open-loop latent video predictor.
- A latent Ensemble Transform Kalman Filter (ETKF) update for video state correction.
- DA metrics including RMSE, Pattern Correlation Coefficient (PCC), entropy, relative entropy, and mutual information.
- A retrieval-guided video-generation pipeline that uses LanguageBind retrieval, OpenVid-style video memory, Wan image-to-video generation, and a Video-as-Prompt in-context pathway.
- A web presentation with six qualitative side-by-side video comparisons.

## 3. Design Framework and Architecture

The project has two linked levels.

First, the Moving-MNIST study provides a controlled setting where the ground-truth future frames are known. A ConvLSTM-style latent video predictor forecasts future frames from context frames. At selected time steps, an observation operator reveals noisy full-frame, masked, or low-resolution observations. The ETKF updates the latent forecast ensemble into an analysis ensemble.

Second, the image-to-video study transfers the same forecast-observation-analysis idea to a retrieval-guided video world model. The base image-to-video model supplies forecast tokens, while the retrieved real video supplies observation tokens. In-context attention inside the video DiT is interpreted as a learned analysis update.

![Architecture overview](screenshots/01_method_architecture.png)

## 4. Key Technologies and Methods

- Python and PyTorch for model implementation.
- Matplotlib and PIL for result visualization.
- Latent ETKF for explicit data assimilation.
- LanguageBind for text/image/video retrieval in a shared embedding space.
- Wan and Video-as-Prompt for the qualitative image-to-video pilot.
- Vite for an interactive presentation frontend.

The main local implementation files are:

- `src/da_video/models.py`: latent video prediction models.
- `src/da_video/assimilation.py`: ETKF state update.
- `src/da_video/metrics.py`: RMSE, PCC, entropy, relative entropy, and mutual information.
- `src/da_video/observation.py`: sparse observation operators.
- `src/scripts/train_baseline.py`: baseline training.
- `src/scripts/run_da_experiment.py`: ETKF evaluation.
- `src/scripts/run_da_ensemble_sweep.py`: ensemble-size sweep.
- `src/rgda_pipeline/`: retrieval-guided video-generation pipeline.

## 5. Setup and Usage

Install the lightweight local dependencies:

```bash
cd ../code
pip install -r requirements.txt
```

Run a small reproducibility check:

```bash
python run_this_for_full_verification.py
```

The named one-command entry scripts are:

- `run_this_for_full_verification.py`: compile, train a tiny baseline, run ETKF, and print metrics.
- `run_this_for_training_baseline.py`: train the Moving-MNIST forecast model.
- `run_this_for_data_assimilation.py`: evaluate ETKF data assimilation.
- `run_this_for_ensemble_sweep.py`: sweep ensemble sizes for the quality-speed tradeoff.
- `../PPT_website/run_this_for_web_presentation.py`: launch the interactive presentation.

For the large RGDA pipeline, install `src/scripts/requirements_rgda_pipeline.txt` and prepare the external OpenVid, LanguageBind, Wan, and Video-as-Prompt checkpoints as described in `src/RGDA_PIPELINE.md`.

## 6. Results Under Different Conditions

The controlled ETKF sweep shows that increasing ensemble size improves the analysis state but increases runtime. The open-loop baseline has RMSE about `0.1495` and PCC about `0.7593`. With 500 ensemble members, the assimilated rollout reaches RMSE about `0.0898` and PCC about `0.8915`.

| Ensemble size | DA RMSE | DA PCC | Relative entropy | Mutual information | Runtime ratio |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.1410 | 0.7811 | 295.49 | 0.5709 | 1.80x |
| 64 | 0.1171 | 0.8237 | 136.41 | 0.3169 | 13.25x |
| 128 | 0.1056 | 0.8496 | 87.70 | 0.2098 | 26.01x |
| 200 | 0.0987 | 0.8683 | 56.41 | 0.1454 | 25.85x |
| 500 | 0.0898 | 0.8915 | 19.60 | 0.0622 | 40.36x |

![ETKF metrics](screenshots/02_etkf_metrics.png)

The Moving-MNIST visual comparison shows the qualitative effect of ETKF correction. Observed steps are marked in the generated grids, and the DA row stays closer to the target sequence than the open-loop row.

![Moving-MNIST comparison](screenshots/03_moving_mnist_comparison.png)

The qualitative video pilot compares the Wan baseline with retrieval-guided scene assimilation across six prompts. The retrieved observation usually increases action energy and scene-level motion, especially for running, basketball, and swing cases.

![Qualitative six-case comparison](screenshots/04_qualitative_results.png)

## 7. Discussion

The controlled benchmark supports the state-estimation interpretation: observation feedback reduces forecast error and closes the information gap between forecast and analysis distributions. The entropy and mutual-information trends are important because they show more than pixel-level improvement; they show that assimilation changes the latent uncertainty structure.

The qualitative video results are promising but mixed. When retrieval is semantically and geometrically aligned, the generated video gains stronger motion and more plausible action timing. When retrieval is mismatched, the same observation pathway can introduce blur, identity drift, framing changes, or excessive runtime cost.

## 8. Limitations and Future Work

- The large-model RGDA experiments are mostly qualitative because full video generation is expensive.
- Retrieval currently uses one nearest clip; multi-retrieval weighting and confidence gating should be added.
- The DiT attention pathway is an approximation to an analysis update, not a mathematically exact Kalman update.
- Future work should add geometry-aware retrieval, viewpoint filtering, and quantitative video motion metrics.

## 9. Screenshots and Outputs

The required screenshots and visualizations are included in `docs/screenshots/`:

- `01_method_architecture.png`
- `02_etkf_metrics.png`
- `03_moving_mnist_comparison.png`
- `04_qualitative_results.png`

Selected metric JSON files, plots, and video comparisons are stored in `results/` and `media/`.

## 10. AI Tool Declaration

AI tools were used for language polishing, planning, and some illustrative visual drafts. The student is responsible for all submitted content, code, results, and interpretations.
