# EDA & Ensemble Model (Top 10 Percentile), by viveksrinivasan on Kaggle, version 0 ("Version 0 of 10"),
# licence Apache 2.0
# https://www.kaggle.com/code/viveksrinivasan/eda-ensemble-model-top-10-percentile
#
# SHA-256 of the files this was made from (they are not in Git):
#   eda-ensemble-model-top-10-percentile.ipynb
#     8d6e023cd01e2204fceec60fc0b4140b29170a5e78b29efe07fce2834bf2ade3
#   data/train.csv
#     0cf70c35eeb6405a40cc9e124854e2da901fa88fe7374a75d141e7401bf4c857
#   data/test.csv
#     3f1d0ebb197ba9b9a79280b30912093ce18959fac6e1931691092cda449eb63e
#
# MARKED version for the pilot (evaluation/PILOT.md). Changes to the original:
#   - the code is split into stages, and the file paths were changed
#   - the input of a stage is called "inputs", because the notebook has its own table called data
#   - random_state=0 in the random forest that fills windspeed (cell 49) and in the gradient
#     boosting (cell 68), where it was missing. The notebook sets no seed anywhere
#   - removed, because it does not affect the predictions: plots, displays, printing, everything
#     done with the first copy of the training table (cells 6 to 39), a second random forest
#     (cell 66) and all scores
#   - removed by rules 2 and 7: the linear regression, ridge and lasso (cells 60, 62 and 64). The
#     submission does not use them, and they stop in both versions, so this is not caused by the
#     upgrade: they cannot multiply the text in the column year by a number. The plots of ridge and
#     lasso also read grid_scores_, which neither version of scikit-learn has
#   - removed: the lines that hide warnings (cell 4)
#   - the predictions are returned with their datetime, not saved as a submission file
#
# NOT repaired: DataFrame.append in cell 45, and again in cell 49. Old pandas warns about it, and
# new pandas no longer has it. It affects the final predictions, so by rule 7 the expected outcome
# is BREAK, at stage join_tables.
#
# The final predictions are the counts in the notebook's submission, for the 6,493 rows of test.csv.
# The model is the gradient boosting, because it makes the submission (rule 5).
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

from guard.recorder import stage

TASK = "regression"
DATA = Path(__file__).resolve().parent / "data"


def load():
    # Only the names: the tool runs load() in old, so reading the files must be a stage.
    return {"train_file": "train.csv", "test_file": "test.csv"}


def target(inputs):
    return pd.read_csv(DATA / inputs["train_file"])["count"]


@stage
def read_files(inputs):
    dataTrain = pd.read_csv(DATA / inputs["train_file"])
    dataTest = pd.read_csv(DATA / inputs["test_file"])
    return {"dataTrain": dataTrain, "dataTest": dataTest}


@stage
def join_tables(inputs):
    dataTrain = inputs["dataTrain"]
    dataTest = inputs["dataTest"]
    data = dataTrain.append(dataTest)
    data.reset_index(inplace=True)
    data.drop('index',inplace=True,axis=1)
    return {"data": data}


@stage
def add_date_columns(inputs):
    data = inputs["data"]
    data["date"] = data.datetime.apply(lambda x : x.split()[0])
    data["hour"] = data.datetime.apply(lambda x : x.split()[1].split(":")[0]).astype("int")
    data["year"] = data.datetime.apply(lambda x : x.split()[0].split("-")[0])
    data["weekday"] = data.date.apply(lambda dateString : datetime.strptime(dateString,"%Y-%m-%d").weekday())
    data["month"] = data.date.apply(lambda dateString : datetime.strptime(dateString,"%Y-%m-%d").month)
    return {"data": data}


@stage
def fill_windspeed(inputs):
    data = inputs["data"]
    dataWind0 = data[data["windspeed"]==0]
    dataWindNot0 = data[data["windspeed"]!=0]
    rfModel_wind = RandomForestRegressor(random_state=0)
    windColumns = ["season","weather","humidity","month","temp","year","atemp"]
    rfModel_wind.fit(dataWindNot0[windColumns], dataWindNot0["windspeed"])

    wind0Values = rfModel_wind.predict(X= dataWind0[windColumns])
    dataWind0["windspeed"] = wind0Values
    data = dataWindNot0.append(dataWind0)
    data.reset_index(inplace=True)
    data.drop('index',inplace=True,axis=1)
    return {"data": data}


@stage
def to_categories(inputs):
    data = inputs["data"]
    categoricalFeatureNames = ["season","holiday","workingday","weather","weekday","month","year","hour"]
    for var in categoricalFeatureNames:
        data[var] = data[var].astype("category")
    return {"data": data}


@stage
def split_rows(inputs):
    data = inputs["data"]
    dataTrain = data[pd.notnull(data['count'])].sort_values(by=["datetime"])
    dataTest = data[~pd.notnull(data['count'])].sort_values(by=["datetime"])
    datetimecol = dataTest["datetime"]
    yLabels = dataTrain["count"]
    return {"dataTrain": dataTrain, "dataTest": dataTest, "datetimecol": datetimecol, "yLabels": yLabels}


@stage
def drop_columns(inputs):
    dataTrain = inputs["dataTrain"]
    dataTest = inputs["dataTest"]
    dropFeatures = ['casual',"count","datetime","date","registered"]
    dataTrain  = dataTrain.drop(dropFeatures,axis=1)
    dataTest  = dataTest.drop(dropFeatures,axis=1)
    return {**inputs, "dataTrain": dataTrain, "dataTest": dataTest}


@stage
def log_count(inputs):
    yLabels = inputs["yLabels"]
    yLabelsLog = np.log1p(yLabels)
    return {"dataTrain": inputs["dataTrain"], "dataTest": inputs["dataTest"],
            "datetimecol": inputs["datetimecol"], "yLabelsLog": yLabelsLog}


@stage
def train_and_predict(inputs):
    dataTrain = inputs["dataTrain"]
    dataTest = inputs["dataTest"]
    yLabelsLog = inputs["yLabelsLog"]
    gbm = GradientBoostingRegressor(n_estimators=4000,alpha=0.01, random_state=0); ### Test 0.41
    gbm.fit(dataTrain,yLabelsLog)
    predsTest = gbm.predict(X= dataTest)
    counts = [max(0, x) for x in np.exp(predsTest)]
    return {"predictions": np.array(counts), "row_ids": inputs["datetimecol"].to_numpy()}


STAGES = [read_files, join_tables, add_date_columns, fill_windspeed, to_categories, split_rows,
          drop_columns, log_count, train_and_predict]
