# Heart disease EDA with ML, by mohamedwasef on Kaggle, version 2, licence Apache 2.0
# https://www.kaggle.com/code/mohamedwasef/heart-disease-eda-with-ml
#
# SHA-256 of the files this was made from (they are not in Git):
#   heart-disease-eda-with-ml.ipynb
#     f1c522199fc274e29d144290df158f27cb7bdb4176d6a70196dcac71db221dde
#   data/heart.csv
#     948420b084d8a3a0ca42b8419fce9aee175879e43f8aedf712377899a67aa49b
#
# MARKED version for the pilot (evaluation/PILOT.md). Changes to the original:
#   - the code is split into stages, and the file path was changed
#   - random_state=0 in the train/test split (cell 119) and the decision tree (cell 137), where it
#     was missing. The notebook sets no seed anywhere
#   - removed, because it does not affect the predictions: plots, displays, printing, summary
#     tables, the four columns of groups made only for the charts (cells 78, 87, 94 and 100, dropped
#     again in cell 106), correlations, the five other models and all scores
#   - removed: warnings.filterwarnings('ignore'), with which the notebook hides all warnings
#   - the predictions are returned with their row label and the true answers
#
# The final predictions are the classes for the notebook's own test split. The model is the
# decision tree, the last model evaluated (rule 5).
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

from guard.recorder import stage

TASK = "classification"
DATA = Path(__file__).resolve().parent / "data"


def load():
    # Only the name: the tool runs load() in old, so reading the file must be a stage.
    return {"file": "heart.csv"}


@stage
def read_file(data):
    heart_data = pd.read_csv(DATA / data["file"])
    return {"heart_data": heart_data}


@stage
def drop_duplicates(data):
    heart_data = data["heart_data"]
    heart_data.drop_duplicates(inplace=True)
    return {"heart_data": heart_data}


@stage
def flag_blood_pressure(data):
    heart_data = data["heart_data"]
    heart_data.loc[ heart_data['RestingBP'] <= 120, 'RestingBP'] = 0 #normal (0)
    heart_data.loc[(heart_data['RestingBP'] > 120), 'RestingBP'] = 1 #abnormal (1)
    return {"heart_data": heart_data}


@stage
def encode_text(data):
    heart_data = data["heart_data"]
    to_categorical=['Sex','ChestPainType','RestingECG','ExerciseAngina','ST_Slope']
    L_encoder=LabelEncoder()
    for label in to_categorical:
        heart_data[label]=L_encoder.fit_transform(heart_data[label])
    return {"heart_data": heart_data}


@stage
def cut_into_groups(data):
    heart_data = data["heart_data"]
    heart_data["Age"]=pd.cut(heart_data["Age"],4,labels=[1,2,3,4])
    heart_data["Cholesterol"]=pd.cut(heart_data["Cholesterol"],3,labels=[1,2,3])
    heart_data["MaxHR"]=pd.cut(heart_data["MaxHR"],3,labels=[1,2,3])
    heart_data["Oldpeak"]=pd.cut(heart_data["Oldpeak"],2,labels=[1,2])
    return {"heart_data": heart_data}


@stage
def groups_to_numbers(data):
    heart_data = data["heart_data"]
    heart_data['Age']=heart_data['Age'].astype(int)
    heart_data['Cholesterol']=heart_data['Cholesterol'].astype(int)
    heart_data['MaxHR']=heart_data['MaxHR'].astype(int)
    heart_data['Oldpeak']=heart_data['Oldpeak'].astype(int)
    return {"heart_data": heart_data}


@stage
def split_columns(data):
    heart_data = data["heart_data"]
    X=heart_data.drop('HeartDisease',axis=1)
    y=heart_data['HeartDisease']
    return {"X": X, "y": y}


@stage
def split_rows(data):
    X = data["X"]
    y = data["y"]
    # y_tets is the notebook's own spelling
    x_train,x_test,y_train,y_tets=train_test_split(X,y,shuffle=True,test_size=0.3, random_state=0)
    return {"x_train": x_train, "x_test": x_test, "y_train": y_train, "y_tets": y_tets}


@stage
def train_and_predict(data):
    x_train = data["x_train"]
    x_test = data["x_test"]
    y_train = data["y_train"]
    DT = DecisionTreeClassifier(random_state=0)
    DT.fit(x_train,y_train)
    DT_predict=DT.predict(x_test)
    return {"predictions": DT_predict, "row_ids": x_test.index.to_numpy(), "targets": data["y_tets"]}


STAGES = [read_file, drop_duplicates, flag_blood_pressure, encode_text, cut_into_groups, groups_to_numbers,
          split_columns, split_rows, train_and_predict]
