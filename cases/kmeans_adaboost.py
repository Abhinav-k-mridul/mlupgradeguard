"""KMeans features followed by AdaBoost: two stages change at the same time.

Both stages are the ones used alone in cases/kmeans.py and cases/adaboost.py.
"""
from cases.adaboost import train_and_predict
from cases.common import scale
from cases.kmeans import cluster_features, load  # load is used by the recorder

# Written before the case was first run.
EXPECTED_STAGE = "cluster_features"  # the first one
EXPECT_PREDICTIONS_CHANGE = True
EXPECTED_REPLAY = {"cluster_features": "changed", "train_and_predict": "changed"}

STAGES = [scale, cluster_features, train_and_predict]
