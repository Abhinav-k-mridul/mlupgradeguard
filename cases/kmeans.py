"""KMeans features: distances to 25 cluster centres are used as features.

The default n_init (number of random starts) went from 10 to "auto", which is 1 here.
"""
from sklearn.cluster import KMeans
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from cases.common import TRAIN, fit_and_predict, scale

# Written before the case was first run.
EXPECTED_STAGE = "cluster_features"
EXPECT_PREDICTIONS_CHANGE = True


def load():
    X, y = make_classification(n_samples=1200, n_features=12, n_informative=6, n_classes=3, random_state=0)
    return {"X": X, "y": y}


def cluster_features(data):
    kmeans = KMeans(n_clusters=25, random_state=0).fit(data["X"][:TRAIN])
    return {**data, "X": kmeans.transform(data["X"])}


def train_and_predict(data):
    return fit_and_predict(LogisticRegression(max_iter=5000, random_state=0), data)


STAGES = [scale, cluster_features, train_and_predict]
