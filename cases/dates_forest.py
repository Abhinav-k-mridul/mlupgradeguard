"""Mixed-format dates followed directly by a random forest, without filling
missing values.

New pandas makes some dates missing. The old forest refuses missing values, the
new one accepts them, so the forest differs only on the upgraded data.
"""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from cases.common import fit_and_predict
from cases.dates import load, parse_dates  # load is used by the recorder
from guard.recorder import stage

TASK = "classification"

# Written before the case was first run.
EXPECTED_STAGE = "parse_dates"  # the first one
EXPECT_PREDICTIONS_CHANGE = True
EXPECTED_REPLAY = {"parse_dates": "changed", "train_and_predict": "changed only on upgraded data"}

# Cause answers: (status, library, setting, suggested fix). Written 2026-12-28, before causes were first run.
# Accepting missing values is a new ability of the forest, not a setting.
EXPECTED_CAUSES = {
    "parse_dates": ("confirmed", "pandas", "to_datetime(format)", "to_datetime(format='mixed')"),
    "train_and_predict": ("library identified", "scikit-learn", None, None),
}

# Combinations of upgraded stages that stop with an error, and whether switching all changed
# stages together gives the full upgrade's result.
EXPECTED_FAILING = [["parse_dates"]]  # the old forest refuses the missing dates
EXPECTED_COMPLETE = True


@stage
def train_and_predict(data, random_state=0):
    dates = data["X"]["date"]
    numbers = pd.DataFrame({"month": dates.dt.month, "weekday": dates.dt.dayofweek})  # a missing date gives NaN
    result = fit_and_predict(RandomForestClassifier(random_state=random_state), {**data, "X": numbers})
    # Correction, 2026-12-28: return only the model's results and pass the dates on
    # untouched. Before, the stage also returned `numbers`, whose type changes from
    # int64 to int32 in new pandas, so replay rightly said "changed". The expected
    # answer above was not edited. cases/dates.py still covers the type change.
    return {**result, "X": data["X"]}


STAGES = [parse_dates, train_and_predict]
