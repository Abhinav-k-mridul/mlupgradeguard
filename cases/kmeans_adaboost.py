"""KMeans features followed by AdaBoost: two stages change at the same time.

Both stages are the ones used alone in cases/kmeans.py and cases/adaboost.py.
"""
from cases.adaboost import train_and_predict
from cases.common import scale
from cases.kmeans import cluster_features, load  # load is used by the recorder

TASK = "classification"

# Written before the case was first run.
EXPECTED_STAGE = "cluster_features"  # the first one
EXPECT_PREDICTIONS_CHANGE = True
EXPECTED_REPLAY = {"cluster_features": "changed", "train_and_predict": "changed"}

# Cause answers: (status, library, setting, suggested fix). Written 2026-12-28, before causes were first run.
EXPECTED_CAUSES = {
    "cluster_features": ("confirmed", "scikit-learn", "KMeans(n_init)", "KMeans(n_init=10)"),
    "train_and_predict": ("confirmed", "scikit-learn", "AdaBoostClassifier(algorithm)", None),
}

# Combinations of upgraded stages that stop with an error, and whether switching all changed
# stages together gives the full upgrade's result.
EXPECTED_FAILING = []
EXPECTED_COMPLETE = True

STAGES = [scale, cluster_features, train_and_predict]
