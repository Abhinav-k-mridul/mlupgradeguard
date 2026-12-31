# Heart Disease, by aromadsouza on Kaggle, version 12, licence Apache 2.0
# https://www.kaggle.com/code/aromadsouza/heart-disease
#
# SHA-256 of the files this was made from (they are not in Git):
#   heart-disease.ipynb
#     a576a8735d51dc1ac2e5f80a9807cd135c97ae8cf85cc6f464b76ea3d3c1c752
#   data/heart.csv
#     948420b084d8a3a0ca42b8419fce9aee175879e43f8aedf712377899a67aa49b
#
# MARKED version for the pilot (evaluation/PILOT.md). Changes to the original:
#   - the code is split into stages, and the file path was changed
#   - the ColumnTransformer of cell 10 is split into its three steps, and joining their results
#   - random_state=0 in the train/test split (cell 11), the last tree (cell 81) and the last
#     search (cell 82), where it was missing. The notebook sets no seed anywhere
#   - the table read from the file is called df, because "data" is the name of a stage's input
#   - removed, because it does not affect the predictions: plots, displays, set_config (it only
#     changes how models are shown), the resampling with imbalanced-learn, all other models and
#     all scores
#   - removed by rules 2 and 7: the import of plot_confusion_matrix (cell 42), which neither
#     version of scikit-learn has, and BaggingClassifier(base_estimator=...) (cell 50), an unused
#     model with an argument that new scikit-learn no longer has
#   - the predictions are returned with their row label and the true answers
#
# NOT repaired: OneHotEncoder(sparse=False) in cell 10. From the source of scikit-learn, it gives
# a warning in old and is expected to stop with an error in new. It affects the final
# predictions, so by rule 7 the expected outcome is BREAK, at stage one_hot.
#
# The final predictions are the classes for the notebook's own test split. The model is the
# decision tree in a randomized search, the last model evaluated (rule 5).
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from guard.recorder import stage

TASK = "classification"
DATA = Path(__file__).resolve().parent / "data"


def load():
    # Only the name: the tool runs load() in old, so reading the file must be a stage.
    return {"file": "heart.csv"}


@stage
def read_file(data):
    df = pd.read_csv(DATA / data["file"])
    return {"df": df}


@stage
def select_columns(data):
    df = data["df"]
    x =df.iloc[:,0:11]
    y=df['HeartDisease']
    return {"x": x, "y": y}


@stage
def split_rows(data):
    x = data["x"]
    y = data["y"]
    x_train,x_test,y_train,y_test=train_test_split(x,y,test_size= 0.2, random_state=0)
    return {"x_train": x_train, "x_test": x_test, "y_train": y_train, "y_test": y_test}


@stage
def one_hot(data):
    x_train = data["x_train"]
    x_test = data["x_test"]
    nomi_col=[2,6,10]
    nominal = OneHotEncoder(sparse=False)
    nominal_train = nominal.fit_transform(x_train.iloc[:, nomi_col])
    nominal_test = nominal.transform(x_test.iloc[:, nomi_col])
    return {**data, "nominal_train": nominal_train, "nominal_test": nominal_test}


@stage
def encode_ordinal(data):
    x_train = data["x_train"]
    x_test = data["x_test"]
    ordi_col=[1,8]
    ordinal = OrdinalEncoder()
    ordinal_train = ordinal.fit_transform(x_train.iloc[:, ordi_col])
    ordinal_test = ordinal.transform(x_test.iloc[:, ordi_col])
    return {**data, "ordinal_train": ordinal_train, "ordinal_test": ordinal_test}


@stage
def scale(data):
    x_train = data["x_train"]
    x_test = data["x_test"]
    num_col=[0,3,4,5,7,9]
    number = StandardScaler()
    number_train = number.fit_transform(x_train.iloc[:, num_col])
    number_test = number.transform(x_test.iloc[:, num_col])
    return {**data, "number_train": number_train, "number_test": number_test}


@stage
def join_columns(data):
    # the ColumnTransformer of cell 10 joins its three parts in this order
    train = np.hstack([data["nominal_train"], data["ordinal_train"], data["number_train"]])
    test = np.hstack([data["nominal_test"], data["ordinal_test"], data["number_test"]])
    # plain arrays have no row labels, so they are kept apart
    row_ids = data["x_test"].index.to_numpy()
    return {"train": train, "test": test, "y_train": data["y_train"], "y_test": data["y_test"], "row_ids": row_ids}


@stage
def train_and_predict(data):
    train = data["train"]
    test = data["test"]
    y_train = data["y_train"]
    model22 = DecisionTreeClassifier(random_state=0)
    params1 = {'criterion':['entropy'],
             'max_depth':[5],
             'min_samples_split':[20],
             'min_samples_leaf':[30]}
    search = RandomizedSearchCV(model22,params1,cv=3,n_jobs=-1,verbose=3,random_state=0)
    search.fit(train, y_train)
    prediction13 = search.predict(test)
    return {"predictions": prediction13, "row_ids": data["row_ids"], "targets": data["y_test"]}


STAGES = [read_file, select_columns, split_rows, one_hot, encode_ordinal, scale, join_columns,
          train_and_predict]
