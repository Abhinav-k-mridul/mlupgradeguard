# Titanic Data Science Solutions, by startupsci on Kaggle, version 17, licence Apache 2.0
# https://www.kaggle.com/code/startupsci/titanic-data-science-solutions
#
# SHA-256 of the files this was made from (they are not in Git):
#   titanic-data-science-solutions.ipynb  9e4100ee795ed879d38ca20d95c408bbc24c3d532bf9c3387a8f6a1df8979479
#   data/train.csv                        7d118fef8b6ccf7f81111877bc388536f7b1e498a655e3d649d19aaa010e9f6f
#   data/test.csv                         56023b9948236f3c7a1c9448fcf418b283e109ef177fa8c7e069158dd7dd52b2
#
# MARKED version for the pilot (evaluation/PILOT.md). Changes to the original:
#   - the code is split into stages, and the file paths were changed
#   - random_state=0 in the random forest, where it was missing
#   - removed, because it does not affect the predictions: plots, displays, summary
#     tables, AgeBand and FareBand (only displayed), the other eight models, all
#     scores, the coefficient table, and the unused import of random
#   - the predictions are returned with their PassengerId, not saved as submission.csv
from pathlib import Path

import numpy as np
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
    train_df = pd.read_csv(DATA / data["train_file"])
    test_df = pd.read_csv(DATA / data["test_file"])
    return {"train_df": train_df, "test_df": test_df}


@stage
def drop_ticket_cabin(data):
    train_df = data["train_df"].drop(['Ticket', 'Cabin'], axis=1)
    test_df = data["test_df"].drop(['Ticket', 'Cabin'], axis=1)
    return {"train_df": train_df, "test_df": test_df}


@stage
def extract_title(data):
    for dataset in [data["train_df"], data["test_df"]]:
        dataset['Title'] = dataset.Name.str.extract(' ([A-Za-z]+)\.', expand=False)
    return data


@stage
def group_titles(data):
    for dataset in [data["train_df"], data["test_df"]]:
        dataset['Title'] = dataset['Title'].replace(['Lady', 'Countess','Capt', 'Col',\
            'Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona'], 'Rare')

        dataset['Title'] = dataset['Title'].replace('Mlle', 'Miss')
        dataset['Title'] = dataset['Title'].replace('Ms', 'Miss')
        dataset['Title'] = dataset['Title'].replace('Mme', 'Mrs')
    return data


@stage
def encode_title(data):
    title_mapping = {"Mr": 1, "Miss": 2, "Mrs": 3, "Master": 4, "Rare": 5}
    for dataset in [data["train_df"], data["test_df"]]:
        dataset['Title'] = dataset['Title'].map(title_mapping)
        dataset['Title'] = dataset['Title'].fillna(0)
    return data


@stage
def drop_name(data):
    train_df = data["train_df"].drop(['Name', 'PassengerId'], axis=1)
    test_df = data["test_df"].drop(['Name'], axis=1)
    return {"train_df": train_df, "test_df": test_df}


@stage
def encode_sex(data):
    for dataset in [data["train_df"], data["test_df"]]:
        dataset['Sex'] = dataset['Sex'].map( {'female': 1, 'male': 0} ).astype(int)
    return data


@stage
def fill_age(data):
    guess_ages = np.zeros((2,3))
    for dataset in [data["train_df"], data["test_df"]]:
        for i in range(0, 2):
            for j in range(0, 3):
                guess_df = dataset[(dataset['Sex'] == i) & \
                                      (dataset['Pclass'] == j+1)]['Age'].dropna()

                age_guess = guess_df.median()

                # Convert random age float to nearest .5 age
                guess_ages[i,j] = int( age_guess/0.5 + 0.5 ) * 0.5

        for i in range(0, 2):
            for j in range(0, 3):
                dataset.loc[ (dataset.Age.isnull()) & (dataset.Sex == i) & (dataset.Pclass == j+1),\
                        'Age'] = guess_ages[i,j]

        dataset['Age'] = dataset['Age'].astype(int)
    return data


@stage
def band_age(data):
    for dataset in [data["train_df"], data["test_df"]]:
        dataset.loc[ dataset['Age'] <= 16, 'Age'] = 0
        dataset.loc[(dataset['Age'] > 16) & (dataset['Age'] <= 32), 'Age'] = 1
        dataset.loc[(dataset['Age'] > 32) & (dataset['Age'] <= 48), 'Age'] = 2
        dataset.loc[(dataset['Age'] > 48) & (dataset['Age'] <= 64), 'Age'] = 3
        dataset.loc[ dataset['Age'] > 64, 'Age']  # as in the original: this line assigns nothing
    return data


@stage
def add_family_size(data):
    for dataset in [data["train_df"], data["test_df"]]:
        dataset['FamilySize'] = dataset['SibSp'] + dataset['Parch'] + 1
    return data


@stage
def add_is_alone(data):
    for dataset in [data["train_df"], data["test_df"]]:
        dataset['IsAlone'] = 0
        dataset.loc[dataset['FamilySize'] == 1, 'IsAlone'] = 1
    return data


@stage
def drop_family_columns(data):
    train_df = data["train_df"].drop(['Parch', 'SibSp', 'FamilySize'], axis=1)
    test_df = data["test_df"].drop(['Parch', 'SibSp', 'FamilySize'], axis=1)
    return {"train_df": train_df, "test_df": test_df}


@stage
def add_age_class(data):
    for dataset in [data["train_df"], data["test_df"]]:
        dataset['Age*Class'] = dataset.Age * dataset.Pclass
    return data


@stage
def fill_embarked(data):
    train_df = data["train_df"]
    freq_port = train_df.Embarked.dropna().mode()[0]
    for dataset in [data["train_df"], data["test_df"]]:
        dataset['Embarked'] = dataset['Embarked'].fillna(freq_port)
    return data


@stage
def encode_embarked(data):
    for dataset in [data["train_df"], data["test_df"]]:
        dataset['Embarked'] = dataset['Embarked'].map( {'S': 0, 'C': 1, 'Q': 2} ).astype(int)
    return data


@stage
def fill_fare(data):
    test_df = data["test_df"]
    test_df['Fare'].fillna(test_df['Fare'].dropna().median(), inplace=True)
    return data


@stage
def band_fare(data):
    for dataset in [data["train_df"], data["test_df"]]:
        dataset.loc[ dataset['Fare'] <= 7.91, 'Fare'] = 0
        dataset.loc[(dataset['Fare'] > 7.91) & (dataset['Fare'] <= 14.454), 'Fare'] = 1
        dataset.loc[(dataset['Fare'] > 14.454) & (dataset['Fare'] <= 31), 'Fare']   = 2
        dataset.loc[ dataset['Fare'] > 31, 'Fare'] = 3
        dataset['Fare'] = dataset['Fare'].astype(int)
    return data


@stage
def split_features(data):
    train_df, test_df = data["train_df"], data["test_df"]
    X_train = train_df.drop("Survived", axis=1)
    Y_train = train_df["Survived"]
    X_test  = test_df.drop("PassengerId", axis=1).copy()
    return {"X_train": X_train, "Y_train": Y_train, "X_test": X_test, "passenger_ids": test_df["PassengerId"]}


@stage
def train_and_predict(data):
    random_forest = RandomForestClassifier(n_estimators=100, random_state=0)
    random_forest.fit(data["X_train"], data["Y_train"])
    Y_pred = random_forest.predict(data["X_test"])
    return {"predictions": Y_pred, "row_ids": data["passenger_ids"].to_numpy()}


STAGES = [read_files, drop_ticket_cabin, extract_title, group_titles, encode_title, drop_name, encode_sex, fill_age,
          band_age, add_family_size, add_is_alone, drop_family_columns, add_age_class, fill_embarked, encode_embarked,
          fill_fare, band_fare, split_features, train_and_predict]
