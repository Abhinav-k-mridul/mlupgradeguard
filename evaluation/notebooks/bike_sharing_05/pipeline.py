# [ch6] Baseline, by werooring on Kaggle, version 11, licence Apache 2.0
# https://www.kaggle.com/code/werooring/ch6-baseline
#
# SHA-256 of the files this was made from (they are not in Git):
#   ch6-baseline.ipynb
#     e3650f1794c4253eb677cbaa575c14b8720c3ce5b71665f4bb3ea05feae043c0
#   data/train.csv
#     0cf70c35eeb6405a40cc9e124854e2da901fa88fe7374a75d141e7401bf4c857
#   data/test.csv
#     3f1d0ebb197ba9b9a79280b30912093ce18959fac6e1931691092cda449eb63e
#   data/sampleSubmission.csv
#     58c27951183b10437d6752cf5bac708ae9f80490d991c24ff76de296f71cb2f2
#
# MARKED version for the pilot (evaluation/PILOT.md). Changes to the original:
#   - the code is split into stages, and the file paths were changed
#   - removed, because it does not affect the predictions: displays, the joined table of cell 8 that
#     is only shown, and the score on the training rows with its function (cells 18, 23 and 24)
#   - the predictions are returned with their datetime, not saved as a submission file
# The notebook uses no random numbers, so no seed was needed.
#
# The final predictions are the counts in the notebook's submission, for the 6,493 rows of test.csv.
# The model is the linear regression, the only one in the notebook.
#
# Expected before the tool was run: no changed stage.
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from guard.recorder import stage

TASK = "regression"
DATA = Path(__file__).resolve().parent / "data"


def load():
    # Only the names: the tool runs load() in old, so reading the files must be a stage.
    return {"train_file": "train.csv", "test_file": "test.csv", "submission_file": "sampleSubmission.csv"}


def target(data):
    return pd.read_csv(DATA / data["train_file"])["count"]


@stage
def read_files(data):
    train = pd.read_csv(DATA / data["train_file"])
    test = pd.read_csv(DATA / data["test_file"])
    submission = pd.read_csv(DATA / data["submission_file"])
    return {"train": train, "test": test, "submission": submission}


@stage
def remove_outliers(data):
    train = data["train"]
    train = train[train['weather'] != 4]
    return {"train": train, "test": data["test"], "submission": data["submission"]}


@stage
def join_tables(data):
    train = data["train"]
    all_data = pd.concat([train, data["test"]], ignore_index=True)
    return {"all_data": all_data, "train": train, "submission": data["submission"]}


@stage
def add_date_columns(data):
    all_data = data["all_data"]
    all_data['date'] = all_data['datetime'].apply(lambda x: x.split()[0])
    all_data['year'] = all_data['datetime'].apply(lambda x: x.split()[0].split('-')[0])
    all_data['month'] = all_data['datetime'].apply(lambda x: x.split()[0].split('-')[1])
    all_data['hour'] = all_data['datetime'].apply(lambda x: x.split()[1].split(':')[0])
    all_data["weekday"] = all_data['date'].apply(lambda dateString : datetime.strptime(dateString,"%Y-%m-%d").weekday())
    return {"all_data": all_data, "train": data["train"], "submission": data["submission"]}


@stage
def drop_columns(data):
    all_data = data["all_data"]
    drop_features = ['casual', 'registered', 'datetime', 'date', 'month', 'windspeed']
    all_data = all_data.drop(drop_features, axis=1)
    return {"all_data": all_data, "train": data["train"], "submission": data["submission"]}


@stage
def split_rows(data):
    all_data = data["all_data"]
    X_train = all_data[~pd.isnull(all_data['count'])]
    X_test = all_data[pd.isnull(all_data['count'])]
    return {"X_train": X_train, "X_test": X_test, "train": data["train"], "submission": data["submission"]}


@stage
def split_columns(data):
    X_train = data["X_train"].drop(['count'], axis=1)
    X_test = data["X_test"].drop(['count'], axis=1)
    y = data["train"]['count']
    return {"X_train": X_train, "X_test": X_test, "y": y, "submission": data["submission"]}


@stage
def log_count(data):
    log_y = np.log(data["y"])
    return {"X_train": data["X_train"], "X_test": data["X_test"], "log_y": log_y, "submission": data["submission"]}


@stage
def train_and_predict(data):
    submission = data["submission"]
    linear_reg_model = LinearRegression()
    linear_reg_model.fit(data["X_train"], data["log_y"])
    linearreg_preds = linear_reg_model.predict(data["X_test"])
    submission['count'] = np.exp(linearreg_preds)
    return {"predictions": submission['count'].to_numpy(), "row_ids": submission['datetime'].to_numpy()}


STAGES = [read_files, remove_outliers, join_tables, add_date_columns, drop_columns, split_rows,
          split_columns, log_count, train_and_predict]
