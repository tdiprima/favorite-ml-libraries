# Technical notes

Start with the [README](README.md) for installation and basic use.

## Layout

| Path | Contents |
|---|---|
| `src/` | Eight independent example scripts |
| `data/` | Sample inputs |
| `main.py` | Placeholder that prints a greeting; it does not run the examples |
| `pyproject.toml`, `uv.lock` | Dependencies and exact locked versions |

The scripts take no command-line arguments. To change settings, edit the script. There is no automated test suite.

## Script details

| Script | Input | Method |
|---|---|---|
| `optuna_hyperparam_tuning.py` | Iris (built in) | SVM, 100 trials, 3-fold cross-validation; tunes `C` (1e-4 to 1e-2) and `kernel` (`linear`, `rbf`) |
| `optuna_with_pruner.py` | Iris (built in) | Same search, with shuffled folds and `MedianPruner` (5 startup trials, 1 warm-up step) |
| `mlflow_experiment_tracking.py` | Iris (built in) | Random forest, 100 trees, 80/20 split; logs parameter, accuracy, model, signature, and input example |
| `autogluon_tabular_predictor.py` | `data/data.csv` | `TabularPredictor` with default settings |
| `pycaret_model_comparison.py` | `data/my_dataset.csv` | `compare_models`, then `tune_model`; `session_id=123` |
| `neuralprophet_time_series_forecast.py` | `data/time_series_data.csv` | Default model, daily frequency, 30-day horizon |
| `huggingface_sentiment_analysis.py` | Sentence in the script | Default `sentiment-analysis` pipeline (`distilbert-base-uncased-finetuned-sst-2-english`) |
| `fastai_image_classifier.py` | Oxford-IIIT Pets (downloaded), `data/cat.jpg` | ResNet34, `fine_tune(1)`, 20% validation split |

The Optuna scripts set no sampler seed, so results change between runs. Their scores are not directly comparable because they split the data differently.

## Use your own data

Edit the file path in the script and match these columns:

| Script | Required columns | Also change |
|---|---|---|
| AutoGluon | Features plus a target column | `label="label"` |
| PyCaret | Features plus a category column | `target="target_column"` |
| NeuralProphet | `ds` (date) and `y` (number) | `freq` and `periods` |

For fastai, change the image path passed to `PILImage.create`. For Hugging Face, change the sentence passed to `classifier`.

For a fair AutoGluon ranking, pass held-out data to `leaderboard()` instead of the training data.

## Generated files

| Source | Location |
|---|---|
| MLflow | `mlflow.db` and `mlruns/` in the folder you run from |
| AutoGluon | `AutogluonModels/ag-<timestamp>/` in the folder you run from; each run adds a folder |
| fastai | Dataset in `~/.fastai` by default |
| Hugging Face | Model in `~/.cache/huggingface` by default |

`.gitignore` covers `mlruns/`, `lightning_logs/`, and `*.log`, but not `mlflow.db` or `AutogluonModels/`.

## Environment

- **Python:** use 3.11, as set in `.python-version`. `pyproject.toml` allows newer versions, but the locked PyTorch 2.1.2 and PyCaret 3.3.2 do not support them all.
- **Key pins:** `numpy<2`, `torch` 2.1.x, `transformers` 4.35.x. Upgrading one may require upgrading the others.
- **Platforms:** the lockfile has prebuilt Python 3.11 `llvmlite` and `numba` packages for Apple Silicon Macs, Linux, and 64-bit Windows, but not Intel Macs.
- **Credentials:** none are required.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Failed to build llvmlite` | On an Intel Mac, use the alternate install command in the [README](README.md#quick-start) |
| Data file not found | Run from `src/`; paths start with `../data/` |
| `uv run` starts reinstalling packages | Add `--no-sync` |
| `No module named 'numba'` or `'llvmlite'` | Expected for PyCaret after the Intel Mac install; use another platform |
