"""A pipeline that does not say whether it predicts classes or numbers."""
from guard.recorder import stage


def load():
    return {"x": 1}


@stage
def works(data):
    return data


STAGES = [works]
