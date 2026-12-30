"""Trial B, classification: dates that new pandas cannot read are dropped, so the split
and the predicted rows are different. Rows are matched by their label in the table."""
from datetime import date, timedelta

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from guard.recorder import stage

TASK = "classification"
FORMATS = ["%Y-%m-%d", "%d %b %Y", "%B %d, %Y"]


def load():
    rng = np.random.default_rng(0)
    days = [date(2022, 1, 1) + timedelta(days=int(n)) for n in rng.integers(0, 730, 1200)]
    text = [d.strftime(FORMATS[i]) for d, i in zip(days, rng.integers(0, 3, 1200))]
    high = np.array([int(d.month >= 7) for d in days]) ^ (rng.random(1200) < 0.1)
    return {"table": pd.DataFrame({"date": text, "amount": rng.normal(size=1200), "high": high})}


@stage
def parse_dates(data):
    table = data["table"]
    return {"table": table.assign(date=pd.to_datetime(table["date"], errors="coerce"))}


@stage
def drop_missing(data):
    return {"table": data["table"].dropna()}


@stage
def split(data):
    train, test = train_test_split(data["table"], test_size=0.25, random_state=0)
    return {"train": train, "test": test}


@stage
def train_and_predict(data):
    X, X_test = (np.column_stack([t["date"].dt.month, t["amount"]]) for t in (data["train"], data["test"]))
    model = DecisionTreeClassifier(random_state=0).fit(X, data["train"]["high"])
    return {"predictions": model.predict(X_test), "targets": data["test"]["high"].to_numpy(),
            "row_ids": data["test"].index.to_numpy()}


STAGES = [parse_dates, drop_missing, split, train_and_predict]
