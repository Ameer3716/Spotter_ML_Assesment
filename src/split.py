
"""Time splits for development, final testing and a new-city stress test."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from audit import REPORTS, load_csv, safe_json

SEED = 42


@dataclass(frozen=True)
class Window:
    name: str
    start: str
    end: str

    def partition(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        fit = frame[frame.date.lt(self.start)]
        test = frame[frame.date.ge(self.start) & frame.date.lt(self.end)]
        if fit.empty or test.empty or fit.date.max() >= test.date.min():
            raise ValueError(f"Invalid time split: {self.name}")
        return fit, test


FOLDS = (Window("May to June", "2025-05-01", "2025-07-01"),
         Window("July to August", "2025-07-01", "2025-09-01"))
HOLDOUT = Window("September to October", "2025-09-01", "2025-11-01")
AUGUST = Window("August diagnostic", "2025-08-01", "2025-09-01")


def city_test(frame: pd.DataFrame):
    fit, test = FOLDS[-1].partition(frame)
    counts = pd.concat([fit.pickup,fit.delivery]).value_counts()
    eligible = sorted(counts.index[counts.ge(counts.median())])
    hidden = sorted(np.random.default_rng(SEED).choice(eligible, size=6, replace=False).tolist())
    fit = fit.loc[~fit.pickup.isin(hidden) & ~fit.delivery.isin(hidden)]
    test = test.loc[test.pickup.isin(hidden) | test.delivery.isin(hidden)]
    assert len(test) and not set(hidden).intersection(set(fit.pickup) | set(fit.delivery))
    return fit, test, hidden


def span(frame):
    return {"rows":int(len(frame)), "start":str(frame.date.min().date()), "end":str(frame.date.max().date())}


if __name__ == "__main__":
    train = load_csv("train_test")
    result = {}
    for window in (*FOLDS,HOLDOUT,AUGUST):
        fit,test = window.partition(train)
        result[window.name] = {"fit":span(fit),"test":span(test)}
    fit,test,hidden = city_test(train)
    result["Hidden cities"] = {"fit":span(fit),"test":span(test),"cities":hidden}
    safe_json(REPORTS / "splits.json", result)
    print(result)
