# Telco Customer Churn || 80+% Accuracy, by danishmubashar on Kaggle, version 7, licence Apache 2.0
# https://www.kaggle.com/code/danishmubashar/telco-customer-churn-80-accuracy
#
# SHA-256 of the files this was made from (they are not in Git):
#   telco-customer-churn-80-accuracy.ipynb
#     9243199d61136fb9685675896b9bfafa2f7e4a9157fcf0823c92ab74a6b09fd6
#   data/WA_Fn-UseC_-Telco-Customer-Churn.csv
#     88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a
#
# MARKED version for the pilot (evaluation/PILOT.md). Changes to the original:
#   - the code is split into stages, also the two steps of the Pipeline, and the file path was changed
#   - removed, because it does not affect the predictions: plots, displays, printing, the unused
#     imports, the other eight models with their grid searches (among them XGBoost), the table of
#     scores and the choice of the best model
#   - removed by rule 7: accuracy.round(3) and best_accuracy.round(2) in cell 42, which are only
#     printed. From the source of scikit-learn, the published notebook is expected to stop there in
#     new, because accuracy_score now returns a plain Python number
#   - removed: warnings.filterwarnings('ignore'), with which the notebook hides all warnings
#   - the predictions are returned with their row label in the CSV file and the true answers
#
# The final predictions are the classes for the notebook's own test split. The model is Naive
# Bayes, the last model evaluated in the loop of cell 42 (rule 5).
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler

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
def total_charges_to_numbers(data):
    df = data["df"]
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    return {"df": df}


@stage
def drop_id(data):
    df = data["df"]
    df = df.drop(columns=['customerID'])
    return {"df": df}


@stage
def drop_missing(data):
    df = data["df"]
    df.dropna(inplace=True)
    return {"df": df}


@stage
def encode_target(data):
    df = data["df"]
    le = LabelEncoder()
    df['Churn'] = le.fit_transform(df['Churn'])
    return {"df": df}


@stage
def one_hot(data):
    df = data["df"]
    categorical_cols = df.select_dtypes(include='object').columns.tolist()
    if 'Churn' in categorical_cols:
        categorical_cols.remove('Churn')
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    return {"df": df}


@stage
def scale(data):
    df = data["df"]
    numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    scaler = StandardScaler()
    df[numerical_cols] = scaler.fit_transform(df[numerical_cols])
    return {"df": df}


@stage
def split_columns(data):
    df = data["df"]
    X = df.drop('Churn', axis=1)  # Features
    y = df['Churn']               # Target
    return {"X": X, "y": y}


@stage
def split_rows(data):
    X = data["X"]
    y = data["y"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,random_state=42, stratify=y)
    return {"X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test}


@stage
def min_max_scale(data):
    X_train = data["X_train"]
    X_test = data["X_test"]
    # the first step of the notebook's Pipeline. It returns arrays, so the row labels are kept apart
    row_ids = X_test.index.to_numpy()
    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return {**data, "X_train": X_train, "X_test": X_test, "row_ids": row_ids}


@stage
def train_and_predict(data):
    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train = data["y_train"]
    # the second step of the notebook's Pipeline
    model = GaussianNB()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return {"predictions": y_pred, "row_ids": data["row_ids"], "targets": data["y_test"].to_numpy()}


STAGES = [read_file, total_charges_to_numbers, drop_id, drop_missing, encode_target, one_hot, scale,
          split_columns, split_rows, min_max_scale, train_and_predict]
