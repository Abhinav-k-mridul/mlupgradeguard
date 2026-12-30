# Titanic Tutorial, by alexisbcook on Kaggle, version 22, licence Apache 2.0
# https://www.kaggle.com/code/alexisbcook/titanic-tutorial
#
# SHA-256 of the files this was made from (they are not in Git):
#   titanic-tutorial.ipynb  b09d0f78564ed30c39d0f6008b087d83e006fc1f9a64f3dd21940d784b64c9bc
#   data/train.csv          7d118fef8b6ccf7f81111877bc388536f7b1e498a655e3d649d19aaa010e9f6f
#   data/test.csv           56023b9948236f3c7a1c9448fcf418b283e109ef177fa8c7e069158dd7dd52b2
#
# MARKED version for the pilot (evaluation/PILOT.md). Changes to the original:
#   - the code is split into stages, and the file paths were changed
#   - removed, because it does not affect the predictions: the file listing, both
#     .head() displays, the survival rates of women and men, and the final message
#   - the predictions are returned with their PassengerId, not saved as submission.csv
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from guard.recorder import stage

TASK = "classification"
DATA = Path(__file__).resolve().parent / "data"


def load():
    # Only the names: the tool runs load() in old, so reading the files must be a stage.
    return {"train_file": "train.csv", "test_file": "test.csv"}


@stage
def read_files(data):
    train_data = pd.read_csv(DATA / data["train_file"])
    test_data = pd.read_csv(DATA / data["test_file"])
    return {"train_data": train_data, "test_data": test_data}


@stage
def select_features(data):
    train_data, test_data = data["train_data"], data["test_data"]
    features = ["Pclass", "Sex", "SibSp", "Parch"]
    return {"y": train_data["Survived"], "X": train_data[features], "X_test": test_data[features],
            "passenger_ids": test_data["PassengerId"]}


@stage
def encode(data):
    return {**data, "X": pd.get_dummies(data["X"]), "X_test": pd.get_dummies(data["X_test"])}


@stage
def train_and_predict(data):
    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=1)
    model.fit(data["X"], data["y"])
    return {"predictions": model.predict(data["X_test"]), "row_ids": data["passenger_ids"].to_numpy()}


STAGES = [read_files, select_features, encode, train_and_predict]
