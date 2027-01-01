# BIKE SHARING DEMAND [ RMSLE:: 0.3194], by rajmehra03 on Kaggle, version 10, licence Apache 2.0
# https://www.kaggle.com/code/rajmehra03/bike-sharing-demand-rmsle-0-3194
#
# SHA-256 of the files this was made from (they are not in Git):
#   bike-sharing-demand-rmsle-0-3194.ipynb
#     e422d09ee8b30c47f9ae3bfbcc46abfd5029169bc545653dc43869c6dbc11fae
#   data/train.csv
#     0cf70c35eeb6405a40cc9e124854e2da901fa88fe7374a75d141e7401bf4c857
#   data/test.csv
#     3f1d0ebb197ba9b9a79280b30912093ce18959fac6e1931691092cda449eb63e
#
# MARKED version for the pilot (evaluation/PILOT.md). Changes to the original:
#   - the code is split into stages, and the file paths were changed
#   - random_state=0 in the random forest of the grid search (cell 58), where it was missing. The
#     train/test split already has random_state=42
#   - removed, because it does not affect the predictions: plots, displays, printing, the copy with
#     grouped temperatures (cell 45), the five models of cell 52 with their scores, and the grid
#     search with nearest neighbours (cell 60)
#   - one of the five models, SVR, had to be removed by rules 2 and 7, because its score stops in
#     both versions: some of its predictions are below -1, and the log error cannot be computed
#     for them. The submission does not use it, and this is not caused by the upgrade
#   - removed by rule 7: the correlation table of cell 23 (df[:].corr()), which is only used for a
#     plot. From the source of pandas, the published notebook is expected to stop there in new,
#     because the column datetime is still text. The same table in cell 34 is removed as a plot
#   - removed: the lines that hide warnings (cell 3)
#   - the predictions are returned with their datetime, and the notebook's own validation score
#     (cell 58) as "metric". They are not saved as a submission file
#
# NOT repaired: "auto" in max_features (cell 58). Neither version of scikit-learn accepts it, so 5
# of the 15 fits of the search fail with a warning, and the search goes on with sqrt and log2. This
# is not caused by the upgrade.
#
# Run it with LOKY_MAX_CPU_COUNT=1, so that n_jobs=-1 uses one thread.
#
# The final predictions are the counts in the notebook's submission, for the 6,493 rows of test.csv.
# The model is the grid search with the random forest, because it makes the submission (rule 5).
#
# Expected before the tool was run: one_hot changes in representation only (uint8 becomes bool).
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_log_error
from sklearn.model_selection import GridSearchCV, train_test_split

from guard.recorder import stage

TASK = "regression"
DATA = Path(__file__).resolve().parent / "data"


def load():
    # Only the names: the tool runs load() in old, so reading the files must be a stage.
    return {"train_file": "train.csv", "test_file": "test.csv"}


def target(data):
    return pd.read_csv(DATA / data["train_file"])["count"]


@stage
def read_files(data):
    train = pd.read_csv(DATA / data["train_file"])
    test = pd.read_csv(DATA / data["test_file"])
    df = train.copy()
    test_df = test.copy()
    return {"df": df, "test_df": test_df}


@stage
def one_hot(data):
    df = data["df"]
    test_df = data["test_df"]
    season = pd.get_dummies(df['season'], prefix='season')
    df = pd.concat([df, season], axis=1)
    season = pd.get_dummies(test_df['season'], prefix='season')
    test_df = pd.concat([test_df, season], axis=1)
    weather = pd.get_dummies(df['weather'], prefix='weather')
    df = pd.concat([df, weather], axis=1)
    weather = pd.get_dummies(test_df['weather'], prefix='weather')
    test_df = pd.concat([test_df, weather], axis=1)
    return {"df": df, "test_df": test_df}


@stage
def drop_encoded(data):
    df = data["df"]
    test_df = data["test_df"]
    df.drop(['season', 'weather'], inplace=True, axis=1)
    test_df.drop(['season', 'weather'], inplace=True, axis=1)
    return {"df": df, "test_df": test_df}


@stage
def add_date_columns(data):
    df = data["df"]
    test_df = data["test_df"]
    df["hour"] = [t.hour for t in pd.DatetimeIndex(df.datetime)]
    df["day"] = [t.dayofweek for t in pd.DatetimeIndex(df.datetime)]
    df["month"] = [t.month for t in pd.DatetimeIndex(df.datetime)]
    df['year'] = [t.year for t in pd.DatetimeIndex(df.datetime)]
    df['year'] = df['year'].map({2011: 0, 2012: 1})
    test_df["hour"] = [t.hour for t in pd.DatetimeIndex(test_df.datetime)]
    test_df["day"] = [t.dayofweek for t in pd.DatetimeIndex(test_df.datetime)]
    test_df["month"] = [t.month for t in pd.DatetimeIndex(test_df.datetime)]
    test_df['year'] = [t.year for t in pd.DatetimeIndex(test_df.datetime)]
    test_df['year'] = test_df['year'].map({2011: 0, 2012: 1})
    return {"df": df, "test_df": test_df}


@stage
def drop_columns(data):
    df = data["df"]
    df.drop('datetime', axis=1, inplace=True)
    df.drop(['casual', 'registered'], axis=1, inplace=True)
    return {"df": df, "test_df": data["test_df"]}


@stage
def split_columns(data):
    df = data["df"]
    return {"x": df.drop('count', axis=1), "y": df['count'], "test_df": data["test_df"]}


@stage
def split_rows(data):
    x_train, x_test, y_train, y_test = train_test_split(data["x"], data["y"], test_size=0.25, random_state=42)
    return {"x_train": x_train, "x_test": x_test, "y_train": y_train, "y_test": y_test, "test_df": data["test_df"]}


@stage
def train_and_predict(data):
    test_df = data["test_df"]
    no_of_test = [500]
    params_dict = {'n_estimators': no_of_test, 'n_jobs': [-1], 'max_features': ["auto", 'sqrt', 'log2']}
    clf_rf = GridSearchCV(estimator=RandomForestRegressor(random_state=0), param_grid=params_dict,
                          scoring='neg_mean_squared_log_error')
    clf_rf.fit(data["x_train"], data["y_train"])
    pred = clf_rf.predict(data["x_test"])
    rmsle = np.sqrt(mean_squared_log_error(pred, data["y_test"]))
    pred = clf_rf.predict(test_df.drop('datetime', axis=1))
    return {"predictions": pred, "row_ids": test_df['datetime'].to_numpy(), "metric": float(rmsle)}


STAGES = [read_files, one_hot, drop_encoded, add_date_columns, drop_columns, split_columns, split_rows,
          train_and_predict]
