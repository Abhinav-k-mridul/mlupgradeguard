"""Shared by all cases. Each case has 1200 rows: 900 to train, 300 to test."""
from guard.recorder import stage

TRAIN = 900


@stage
def scale(data):
    """Stage: standardise the features, learning the scale from training rows only."""
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(data["X"][:TRAIN])
    return {**data, "X": scaler.transform(data["X"])}


def fit_and_predict(model, data):
    """Train on the first rows, then predict the rest, with probabilities if the model has them.
    The true answers are saved as "targets", so that accuracy can be measured.
    """
    model.fit(data["X"][:TRAIN], data["y"][:TRAIN])
    result = {**data, "predictions": model.predict(data["X"][TRAIN:]), "targets": data["y"][TRAIN:]}
    if hasattr(model, "predict_proba"):
        result["probabilities"] = model.predict_proba(data["X"][TRAIN:])
    return result
