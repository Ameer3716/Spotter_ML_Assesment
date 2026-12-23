
"""Preserve the prediction rows and learn imputation from the fit rows."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from audit import REPORTS, load_csv, safe_json
from split import FOLDS

COORDS = ["pickup_lat","pickup_lon","delivery_lat","delivery_lon"]
PRICE_LOW, PRICE_HIGH = 1.2, 4.0


def in_price_range(frame):
    return (frame.posted_rate / frame.distance).between(PRICE_LOW, PRICE_HIGH)


def numeric_input(series):
    parsed = pd.to_numeric(series, errors="coerce").astype(float)
    return parsed.where(np.isfinite(parsed))


@dataclass
class Cleaner:
    weight_median: float
    market_median: float

    @classmethod
    def fit(cls, frame):
        weight = numeric_input(frame.weight).abs()
        market = numeric_input(frame.market_index)
        return cls(float(weight.where(weight.gt(0)).median()),
                   float(market.where(market.gt(0)).median()))

    def transform(self, frame):
        cleaned = frame.copy()
        weights = numeric_input(cleaned.weight).abs().replace(0,np.nan)
        market = numeric_input(cleaned.market_index).where(lambda x:x.gt(0))
        same_date = market.groupby(cleaned.date).transform("median")
        cleaned["weight_missing"] = weights.isna().astype(int)
        cleaned["weight"] = weights.fillna(self.weight_median)
        cleaned["market_index"] = market.fillna(same_date).fillna(self.market_median)
        for col in ["pickup","delivery","equipment"]:
            cleaned[col] = cleaned[col].str.strip()
        if cleaned.date.isna().any() or not np.isfinite(cleaned.distance).all() or not cleaned.distance.gt(0).all():
            raise ValueError("An input has an invalid date or road distance.")
        assert len(cleaned) == len(frame) and cleaned.index.equals(frame.index)
        return cleaned


if __name__ == "__main__":
    train,valid = load_csv("train_test"), load_csv("validation")
    stats = {}
    for window in FOLDS:
        fit,test = window.partition(train)
        eligible = fit.loc[in_price_range(fit)]
        cleaner = Cleaner.fit(eligible)
        samples = {"fit":eligible, "test":test,"submission_inputs":valid}
        info = {"removed_fit_prices":int(len(fit)-len(eligible)),
                "flagged_test_prices":int((~in_price_range(test)).sum()),
                "fit_weight_median":cleaner.weight_median,"fit_market_fallback":cleaner.market_median}
        for tag,frame in samples.items():
            clean = cleaner.transform(frame)
            assert not clean[["weight","market_index"]].isna().any().any()
            assert (clean.weight[frame.weight.lt(0)].to_numpy() == -frame.weight[frame.weight.lt(0)].to_numpy()).all()
            assert int(clean.weight_missing.sum()) == int(frame.weight.isna().sum())
            info[tag]={"rows":len(clean),"weight_sign_fixes":int(frame.weight.lt(0).sum()),
                       "weight_fills":int(frame.weight.isna().sum()),"index_fills":int(frame.market_index.isna().sum())}
        stats[window.name] = info
    safe_json(REPORTS/"cleaning.json",stats)
    print(stats)
