"""
This script uses AutoGluon to automatically train, tune, and ensemble models
on tabular data for prediction. It trains a predictor and prints a leaderboard.
"""

import lightgbm  # noqa: F401  (must load before PyTorch, or training crashes on Intel Macs)
from autogluon.tabular import TabularDataset, TabularPredictor

path = "../data/customer_churn.csv"

# Load data and hold out 20% for a fair score
data = TabularDataset(path)
train_data = data.sample(frac=0.8, random_state=42)
test_data = data.drop(train_data.index)

# Train the predictor
predictor = TabularPredictor(label="label").fit(train_data)

# Print leaderboard
print(predictor.leaderboard(test_data))

# We're looking at a ranking of models by their test scores,
# showing which algorithms performed best.
