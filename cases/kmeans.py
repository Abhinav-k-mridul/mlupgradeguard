"""KMeans features: distances to 25 cluster centres are used as features.

The default n_init (number of random starts) went from 10 to "auto", which is 1 here.
"""
from sklearn.cluster import KMeans
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from cases.common import TRAIN, fit_and_predict, scale
from guard.recorder import stage

TASK = "classification"

# Written before the case was first run.
EXPECTED_STAGE = "cluster_features"
EXPECT_PREDICTIONS_CHANGE = True

# Replay answers for every stage that differs. Written 2026-12-28, before replay was first run.
# train_and_predict: already seen to differ on identical input in Step 2 (see CLAUDE.md).
EXPECTED_REPLAY = {"cluster_features": "changed", "train_and_predict": "changed"}

# Cause answers: (status, library, setting, suggested fix). Written 2026-12-28, before causes were first run.
# Logistic regression: scikit-learn 1.4 rescaled the solver's objective, which no setting undoes.
ORIGINAL_EXPECTED_CAUSES = {
    "cluster_features": ("confirmed", "scikit-learn", "KMeans(n_init)", "KMeans(n_init=10)"),
    "train_and_predict": ("library identified", "scikit-learn", None, None),
}

# Correction, 2026-12-28: train_and_predict, library combination, found by the tool and a check by hand.
# Upgrading only scikit-learn or only SciPy changes the result, but only both together give the new one.
EXPECTED_CAUSES = {
    "cluster_features": ("confirmed", "scikit-learn", "KMeans(n_init)", "KMeans(n_init=10)"),
    "train_and_predict": ("library combination", "scikit-learn + SciPy", None, None),
}

# Combinations of upgraded stages that stop with an error, and whether switching all changed
# stages together gives the full upgrade's result.
EXPECTED_FAILING = []
EXPECTED_COMPLETE = True


def load():
    X, y = make_classification(n_samples=1200, n_features=12, n_informative=6, n_classes=3, random_state=0)
    return {"X": X, "y": y}


@stage
def cluster_features(data, n_clusters=25, random_state=0):
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state).fit(data["X"][:TRAIN])
    return {**data, "X": kmeans.transform(data["X"])}


@stage
def train_and_predict(data, max_iter=5000, random_state=0):
    return fit_and_predict(LogisticRegression(max_iter=max_iter, random_state=random_state), data)


STAGES = [scale, cluster_features, train_and_predict]
