# Heart Failure Prediction: CV Score (90%+) | 5 Models, by tanmay111999 on Kaggle, version 4, licence Apache 2.0
# https://www.kaggle.com/code/tanmay111999/heart-failure-prediction-cv-score-90-5-models
#
# SHA-256 of the files this was made from (they are not in Git):
#   heart-failure-prediction-cv-score-90-5-models.ipynb
#     10aeeee29b793e29b89ac05cada9708c8fa8c345bf501b4cc415339190c1c658
#   data/heart.csv
#     948420b084d8a3a0ca42b8419fce9aee175879e43f8aedf712377899a67aa49b
#
# MARKED version for the pilot (evaluation/PILOT.md). Changes to the original:
#   - the code is split into stages, and the file path was changed
#   - the table read from the file is called df, because "data" is the name of a stage's input
#   - removed, because it does not affect the predictions: plots, displays, printing, the grouped
#     columns and percentages for the plots, the chi-squared and ANOVA tests (the columns are chosen
#     by hand in cell 89), the other four models and all scores
#   - removed by rules 2 and 7: plot_roc_curve (import in cell 88, call in cell 91), which only draws
#     a plot. From the source of scikit-learn, the published notebook is expected to stop at that
#     import in old and in new, because neither version has this function
#   - removed: warnings.filterwarnings('ignore'), with which the notebook hides all warnings
#   - the predictions are returned with their row number in the CSV file and the true answers
#
# The final predictions are the classes for the notebook's own test split. The model is
# K-nearest neighbours, the last model evaluated (rule 5).
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler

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
def encode_text(data):
    df = data["df"]
    le = LabelEncoder()
    df1 = df.copy(deep = True)
    df1['Sex'] = le.fit_transform(df1['Sex'])
    df1['ChestPainType'] = le.fit_transform(df1['ChestPainType'])
    df1['RestingECG'] = le.fit_transform(df1['RestingECG'])
    df1['ExerciseAngina'] = le.fit_transform(df1['ExerciseAngina'])
    df1['ST_Slope'] = le.fit_transform(df1['ST_Slope'])
    return {"df1": df1}


@stage
def min_max_scale(data):
    df1 = data["df1"]
    mms = MinMaxScaler() # Normalization
    df1['Oldpeak'] = mms.fit_transform(df1[['Oldpeak']])
    return {"df1": df1}


@stage
def standard_scale(data):
    df1 = data["df1"]
    ss = StandardScaler() # Standardization
    df1['Age'] = ss.fit_transform(df1[['Age']])
    df1['RestingBP'] = ss.fit_transform(df1[['RestingBP']])
    df1['Cholesterol'] = ss.fit_transform(df1[['Cholesterol']])
    df1['MaxHR'] = ss.fit_transform(df1[['MaxHR']])
    return {"df1": df1}


@stage
def select_features(data):
    df1 = data["df1"]
    features = df1[df1.columns.drop(['HeartDisease','RestingBP','RestingECG'])].values
    target = df1['HeartDisease'].values
    # plain arrays have no row labels, so they are kept apart
    row_ids = df1.index.to_numpy()
    return {"features": features, "target": target, "row_ids": row_ids}


@stage
def split_rows(data):
    features = data["features"]
    target = data["target"]
    x_train, x_test, y_train, y_test = train_test_split(features, target, test_size = 0.20, random_state = 2)
    # the same split again, for the row labels
    row_ids = train_test_split(data["row_ids"], test_size = 0.20, random_state = 2)[1]
    return {"x_train": x_train, "x_test": x_test, "y_train": y_train, "y_test": y_test, "row_ids": row_ids}


@stage
def train_and_predict(data):
    x_train = data["x_train"]
    x_test = data["x_test"]
    y_train = data["y_train"]
    classifier_knn = KNeighborsClassifier(leaf_size = 1, n_neighbors = 3,p = 1)
    classifier_knn.fit(x_train,y_train)
    prediction = classifier_knn.predict(x_test)
    return {"predictions": prediction, "row_ids": data["row_ids"], "targets": data["y_test"]}


STAGES = [read_file, encode_text, min_max_scale, standard_scale, select_features, split_rows,
          train_and_predict]
