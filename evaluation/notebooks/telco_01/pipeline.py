# CUSTOMER CHURN PREDICTION, by bhartiprasad17 on Kaggle, version 11, licence Apache 2.0
# https://www.kaggle.com/code/bhartiprasad17/customer-churn-prediction
#
# SHA-256 of the files this was made from (they are not in Git):
#   customer-churn-prediction.ipynb
#     048784a273d9b5b1784d581b337117d15a54b3b00eac912194c8167f6108c77d
#   data/WA_Fn-UseC_-Telco-Customer-Churn.csv
#     88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a
#
# MARKED version for the pilot (evaluation/PILOT.md). Changes to the original:
#   - the code is split into stages, and the file path was changed
#   - random_state=0 in clf1 and clf3 of the voting classifier, where it was missing
#   - removed, because it does not affect the predictions: plots, displays, summary tables and
#     reports, the unused imports, the six other models, a fillna whose result is not kept
#     (cell 39), df_std (cell 94, only plotted) and two unused lists of columns (cell 95)
#   - removed by rule 7: the random forest (cells 106 to 109), an unused model. From the source
#     of scikit-learn, its max_features = "auto" is not allowed in old or in new
#   - removed: warnings.filterwarnings('ignore'), with which the notebook hides all warnings
#   - the predictions are returned with their row label in the CSV file and the true answers
#
# The final predictions are the classes for the notebook's own test split. The model is the
# voting classifier of cell 128, the last model evaluated.
from pathlib import Path

import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from guard.recorder import stage

TASK = "classification"
DATA = Path(__file__).resolve().parent / "data"


def load():
    # Only the name: the tool runs load() in old, so reading the file must be a stage.
    return {"file": "WA_Fn-UseC_-Telco-Customer-Churn.csv"}


@stage
def read_file(data):
    df = pd.read_csv(DATA / data["file"])
    return {"df": df}


@stage
def drop_id(data):
    df = data["df"]
    df = df.drop(['customerID'], axis = 1)
    return {"df": df}


@stage
def total_charges_to_numbers(data):
    df = data["df"]
    df['TotalCharges'] = pd.to_numeric(df.TotalCharges, errors='coerce')
    return {"df": df}


@stage
def remove_zero_tenure(data):
    df = data["df"]
    df.drop(labels=df[df['tenure'] == 0].index, axis=0, inplace=True)
    return {"df": df}


@stage
def senior_to_text(data):
    df = data["df"]
    df["SeniorCitizen"]= df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    return {"df": df}


@stage
def encode_text(data):
    df = data["df"]
    def object_to_int(dataframe_series):
        if dataframe_series.dtype=='object':
            dataframe_series = LabelEncoder().fit_transform(dataframe_series)
        return dataframe_series

    df = df.apply(lambda x: object_to_int(x))
    return {"df": df}


@stage
def split_columns(data):
    df = data["df"]
    X = df.drop(columns = ['Churn'])
    y = df['Churn'].values
    return {"X": X, "y": y}


@stage
def split_rows(data):
    X = data["X"]
    y = data["y"]
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size = 0.30, random_state = 40, stratify=y)
    return {"X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test}


@stage
def scale(data):
    X_train = data["X_train"]
    X_test = data["X_test"]
    num_cols = ["tenure", 'MonthlyCharges', 'TotalCharges']
    scaler= StandardScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])
    return {**data, "X_train": X_train, "X_test": X_test}


@stage
def train_and_predict(data):
    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train = data["y_train"]
    clf1 = GradientBoostingClassifier(random_state=0)
    clf2 = LogisticRegression()
    clf3 = AdaBoostClassifier(random_state=0)
    eclf1 = VotingClassifier(estimators=[('gbc', clf1), ('lr', clf2), ('abc', clf3)], voting='soft')
    eclf1.fit(X_train, y_train)
    predictions = eclf1.predict(X_test)
    return {"predictions": predictions, "row_ids": X_test.index.to_numpy(), "targets": data["y_test"]}


STAGES = [read_file, drop_id, total_charges_to_numbers, remove_zero_tenure, senior_to_text, encode_text,
          split_columns, split_rows, scale, train_and_predict]
