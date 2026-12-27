# Favorite ML Libraries

Eight short, runnable examples showing what popular Python machine learning libraries do. Use them to compare tools quickly before choosing one for a real project.

## Quick start

**You need:** Python 3.11, [uv](https://docs.astral.sh/uv/), an internet connection, and about 2 GB of free disk space.

**1. Install.** From the project folder:

```bash
uv sync --locked
```

> **Intel Mac?** That command fails. Use this instead (everything except the PyCaret example is installed):
>
> ```bash
> uv sync --locked --no-install-package llvmlite --no-install-package numba
> ```

**2. Run the quickest example.** It uses built-in sample data and saves no files:

```bash
cd src
uv run --no-sync python optuna_with_pruner.py
```

**3. Check the result.** Success ends with lines like these (your numbers will vary):

```text
Best trial value: 0.9466666666666667
Best params: {'C': 0.009989838492532087, 'kernel': 'linear'}
Number of pruned trials: 43
```

This means the best settings found scored about 95% accuracy, and 43 weak attempts were stopped early.

## Pick an example

Run any of these from `src/` with `uv run --no-sync python <script>`.

| I want to... | Script | What you get |
|---|---|---|
| Find the best model settings | `optuna_hyperparam_tuning.py` | Best score and settings |
| Do that with early stopping | `optuna_with_pruner.py` | Same, plus attempts stopped early |
| Keep a record of experiments | `mlflow_experiment_tracking.py` | Accuracy, plus a saved run |
| Build a model from a spreadsheet | `autogluon_tabular_predictor.py` | Ranked list of models |
| Compare many models, tune the winner | `pycaret_model_comparison.py` | Comparison and tuned model |
| Forecast from past dates | `neuralprophet_time_series_forecast.py` | Last 5 days of a 30-day forecast |
| Tell if text is positive or negative | `huggingface_sentiment_analysis.py` | Label and confidence score |
| Tell cats from dogs in photos | `fastai_image_classifier.py` | Label and probability |

## Where results go

Results print in the terminal. Some examples also save files:

- **MLflow:** run `uv run --no-sync mlflow ui` from `src/`, then open <http://127.0.0.1:5000>.
- **AutoGluon:** trained models are saved in `src/AutogluonModels/`.

## Watch out for

- **Run from `src/`.** Several scripts cannot find their data from any other folder.
- **Downloads:** the Hugging Face and fastai examples download models or data on first run. fastai also trains an image model, which can be slow without a GPU.
- **These are demos.** Sample data is small, so do not base decisions on the scores. AutoGluon's ranking is scored on its own training data, which makes it look better than it is.
- **Do not commit generated files.** Git does not ignore `AutogluonModels/` or `mlflow.db`.

## More

[TECHNICAL.md](TECHNICAL.md) covers using your own data, versions, script details, and troubleshooting. Licensed under [MIT](LICENSE).
