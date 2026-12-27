# Technical notes

Start with the [README](README.md) for installation and basic use.

## Layout

| Path | Contents |
|---|---|
| `src/` | Eight independent example scripts |
| `data/` | Sample inputs |
| `pyproject.toml`, `uv.lock` | Dependencies and exact locked versions |

The scripts take no command-line arguments. To change settings, edit the script. There is no automated test suite.

## Script details

| Script | Input | Method |
|---|---|---|
| `optuna_hyperparam_tuning.py` | Iris (built in) | SVM, 100 trials, 3-fold cross-validation; tunes `C` (1e-4 to 1e-2) and `kernel` (`linear`, `rbf`) |
| `optuna_with_pruner.py` | Iris (built in) | Same search, with shuffled folds and `MedianPruner` (5 startup trials, 1 warm-up step) |
| `mlflow_experiment_tracking.py` | Iris (built in) | Random forest, 100 trees, 80/20 split; logs parameter, accuracy, model, signature, and input example |
| `autogluon_tabular_predictor.py` | `data/customer_churn.csv` | `TabularPredictor` with default settings; trains on 80%, ranks models on the other 20% |
| `pycaret_model_comparison.py` | `data/machine_maintenance.csv` | `compare_models`, then `tune_model`; `session_id=123` |
| `neuralprophet_time_series_forecast.py` | `data/time_series_data.csv` | Default model, daily frequency, 30-day horizon |
| `huggingface_sentiment_analysis.py` | Sentence in the script | Default `sentiment-analysis` pipeline (`distilbert-base-uncased-finetuned-sst-2-english`) |
| `fastai_image_classifier.py` | Oxford-IIIT Pets (downloaded), `data/cat.jpg` | ResNet34, `fine_tune(1)`, 20% validation split |

The Optuna scripts set no sampler seed, so results change between runs. Their scores are not directly comparable because they split the data differently.

`data/customer_churn.csv` is synthetic: 1,000 made-up customers with `tenure_months`, `monthly_charge`, `support_calls`, and `contract_type`. `label` is 1 if the customer left and 0 if they stayed. Short tenure, high charges, more support calls, and monthly contracts raise the chance of leaving. Expect AutoGluon accuracy of roughly 80% to 90%.

`data/machine_maintenance.csv` is synthetic: 200 made-up machines with `temperature_c`, `vibration_mm_s`, and `hours_since_service`. `target_column` is `needs_repair` or `ok`. Heat, vibration, and time since service raise the chance of needing repair. Expect the best PyCaret models to reach roughly 90% accuracy.

## Use your own data

Edit the file path in the script and match these columns:

| Script | Required columns | Also change |
|---|---|---|
| AutoGluon | Features plus a target column | `label="label"` |
| PyCaret | Features plus a category column | `target="target_column"` |
| NeuralProphet | `ds` (date) and `y` (number) | `freq` and `periods` |

For fastai, change the image path passed to `PILImage.create`. For Hugging Face, change the sentence passed to `classifier`.

## Generated files

| Source | Location |
|---|---|
| MLflow | `mlflow.db` and `mlruns/` in the folder you run from |
| AutoGluon | `AutogluonModels/ag-<timestamp>/` in the folder you run from; each run adds a folder |
| fastai | Dataset in `~/.fastai` by default |
| Hugging Face | Model in `~/.cache/huggingface` by default |

Git ignores `mlflow.db`, `mlruns/`, `AutogluonModels/`, `lightning_logs/`, and `*.log`.

## Environment

- **Python:** 3.11 only, as set in `.python-version` and `pyproject.toml`.
- **Key pins:** `numpy<2`, `torch` 2.1.x, `transformers` 4.35.x. Upgrading one may require upgrading the others.
- **Platforms:** `llvmlite` is held below 0.46 and `numba` below 0.63 because newer releases have no prebuilt Intel Mac packages.
- **AutoGluon:** held below 1.6 because newer releases need pandas 2.2+, while PyCaret needs an older pandas. CatBoost, XGBoost, and fastai models are skipped with a warning; the rest still train.
- **Credentials:** none are required.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Failed to build llvmlite` | Install with `uv sync --locked` so the locked versions are used |
| Data file not found | Run from `src/`; paths start with `../data/` |
