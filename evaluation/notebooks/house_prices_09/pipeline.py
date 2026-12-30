# Submitting From A Kernel, by dansbecker on Kaggle, version 9, licence Apache 2.0
# https://www.kaggle.com/code/dansbecker/submitting-from-a-kernel
#
# SHA-256 of the files this was made from (they are not in Git):
#   submitting-from-a-kernel.ipynb  5360e19bb27c2faa014feaff08dfab2a1ce08987a6f1a7d9f0c8de396111acfd
#   data/train.csv                  1e18addf81e5e4d347cc17ee6075bbe4a42b7fa26b9e5b063e8f692a5f929d41
#   data/test.csv                   8fdd3d829d4d986b58f845c9553b225e67dd8383624d90fb6ca1d4bed5798c1e
#
# MARKED version for the pilot (evaluation/PILOT.md). Changes to the original:
#   - the code is split into stages, and the file paths were changed
#   - test.csv is read before training, because training and prediction are one stage
#   - random_state=0 in the random forest, where it was missing
#   - removed, because it does not affect the predictions: printing the prices, and
#     the unused import of NumPy
#   - the predictions are returned with their Id, not saved as submission.csv
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from guard.recorder import stage

TASK = "regression"
DATA = Path(__file__).resolve().parent / "data"


def load():
    # Only the names: the tool runs load() in old, so reading the files must be a stage.
    return {"train_file": "train.csv", "test_file": "test.csv"}


def target(data):
    return pd.read_csv(DATA / data["train_file"])["SalePrice"]


@stage
def read_files(data):
    train = pd.read_csv(DATA / data["train_file"])
    test = pd.read_csv(DATA / data["test_file"])
    return {"train": train, "test": test}


@stage
def select_features(data):
    train, test = data["train"], data["test"]
    train_y = train.SalePrice
    predictor_cols = ['LotArea', 'OverallQual', 'YearBuilt', 'TotRmsAbvGrd']
    train_X = train[predictor_cols]
    test_X = test[predictor_cols]
    return {"train_y": train_y, "train_X": train_X, "test_X": test_X, "ids": test.Id}


@stage
def train_and_predict(data):
    my_model = RandomForestRegressor(random_state=0)
    my_model.fit(data["train_X"], data["train_y"])
    predicted_prices = my_model.predict(data["test_X"])
    return {"predictions": predicted_prices, "row_ids": data["ids"].to_numpy()}


STAGES = [read_files, select_features, train_and_predict]
