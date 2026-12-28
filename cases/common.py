"""Shared by all cases. Each case has 1200 rows: 900 to train, 300 to test."""
TRAIN = 900


def scale(data):
    """Stage: standardise the features, learning the scale from training rows only."""
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(data["X"][:TRAIN])
    return {**data, "X": scaler.transform(data["X"])}


def fit_and_predict(model, data):
    """Train on the first rows and predict the rest."""
    model.fit(data["X"][:TRAIN], data["y"][:TRAIN])
    return {**data, "predictions": model.predict(data["X"][TRAIN:])}
