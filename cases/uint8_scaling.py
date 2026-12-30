"""Small whole numbers overflow while scaling.

x.max() is a uint8 number, 240. In NumPy 1, 240 + 60 gives 300. NumPy 2 keeps the
type uint8, which ends at 255, so the sum wraps around to 300 - 256 = 44.
"""
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from cases.common import fit_and_predict
from guard.recorder import stage

TASK = "classification"

# All answers below were written 2026-12-30, before the case was first run.
EXPECTED_STAGE = "scale_pixels"
EXPECT_PREDICTIONS_CHANGE = True
EXPECTED_DIVISOR = {"old": 300, "all_but_numpy": 300, "new": 44}

# New gives an overflow warning, so the change is not fully silent.
EXPECTED_SILENCE = "warned"
EXPECTED_WARNING = ("RuntimeWarning", "overflow")

# The nearest-neighbours model gave identical results on identical input in cases/knn.py.
EXPECTED_REPLAY = {"scale_pixels": "changed", "train_and_predict": "affected only"}

# (status, library, setting, suggested fix). NumPy cannot be upgraded alone, so the tool
# cannot tell whether NumPy is enough by itself. There is no setting, and no rule in rules.json.
EXPECTED_CAUSES = {
    "scale_pixels": ("library identified", "NumPy, alone or together with another library", None, None),
}
EXPECTED_FAILING = []
EXPECTED_COMPLETE = True


def load():
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 241, (1200, 4)).astype("uint8")
    pixels[0, 0] = 240  # the largest value is certainly 240
    size = rng.normal(size=(1200, 2))
    # The answer depends on both, so their relative scale matters to the model.
    y = (pixels[:, 0] / 240 + size[:, 0] > 0.5).astype("int64")
    return {"pixels": pixels, "size": size, "y": y}


@stage
def scale_pixels(data):
    x = data["pixels"]
    divisor = x.max() + 60
    return {"X": np.hstack([x / divisor, data["size"]]), "y": data["y"], "divisor": int(divisor)}


@stage
def train_and_predict(data, n_neighbors=5):
    return fit_and_predict(KNeighborsClassifier(n_neighbors=n_neighbors), data)


STAGES = [scale_pixels, train_and_predict]
