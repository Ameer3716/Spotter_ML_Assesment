
"""Reference forecasts and shared error metrics in the original price units."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from audit import REPORTS, load_csv, safe_json
from clean import Cleaner, in_price_range
from split import FOLDS

MILE_BANDS = [0, 200, 350, 550, 800, 1100, 1500, 2000, 2600, np.inf]


def metrics(actual, prediction):
    actual, prediction = np.asarray(actual,dtype=float), np.asarray(prediction,dtype=float)
    assert len(actual) and actual.shape == prediction.shape and np.isfinite(prediction).all()
    err = prediction-actual
    pct = np.abs(err)/actual * 100
    return {"n":len(actual), "mae":float(np.abs(err).mean()), "rmse":float(np.sqrt((err**2).mean())),
            "mape":float(pct.mean()), "mdape":float(np.median(pct)),
            "r2":float(1 - (err**2).sum()/((actual-actual.mean())**2).sum()) if np.ptp(actual)>0 else None,
            "bias":float(err.mean())}


def both_scores(test, prediction):
    good = in_price_range(test).to_numpy()
    return {"all":metrics(test.posted_rate, prediction),
            "in_range":metrics(test.posted_rate[good], np.asarray(prediction)[good])}


def baseline_predictions(fit, test):
    clean_fit = fit.loc[in_price_range(fit)]
    cleaner = Cleaner.fit(clean_fit)
    train, future = cleaner.transform(clean_fit), cleaner.transform(test)
    rate_mile = train.posted_rate / train.distance
    overall = rate_mile.median()
    band = lambda x: pd.cut(x, MILE_BANDS, labels=False)
    avg = (pd.DataFrame({"equipment":train.equipment, "band":band(train.distance), "rpm":rate_mile})
           .groupby(["equipment","band"], observed=True).rpm.median())
    by_equipment = rate_mile.groupby(train.equipment).median()
    group_keys = pd.MultiIndex.from_arrays([future.equipment,band(future.distance)], names=["equipment","band"])
    band_rates = pd.Series(avg.reindex(group_keys).to_numpy(), index=future.index)
    band_rates = band_rates.fillna(future.equipment.map(by_equipment)).fillna(overall)
    prep = ColumnTransformer([
        ("distance_spline",SplineTransformer(n_knots=6,degree=3),["log_distance"]),
        ("number",StandardScaler(),["weight","weight_missing","market_index"]),
        ("equipment",OneHotEncoder(handle_unknown="ignore",sparse_output=False),["equipment"]),
    ])
    ridge = make_pipeline(prep,Ridge(alpha=2))
    train = train.assign(log_distance=np.log(train.distance))
    future = future.assign(log_distance=np.log(future.distance))
    ridge.fit(train,np.log(rate_mile))
    return {"Median RPM": overall * future.distance.to_numpy(),
            "Equipment and distance band": band_rates.to_numpy() * future.distance.to_numpy(),
            "Ridge baseline": np.exp(ridge.predict(future)) * future.distance.to_numpy()}


if __name__ == "__main__":
    train = load_csv("train_test")
    records = {}
    for window in FOLDS:
        fit,test = window.partition(train)
        records[window.name] = {k:both_scores(test,p) for k,p in baseline_predictions(fit,test).items()}
    safe_json(REPORTS/"baselines.json",records)
    for name, scores in records.items():
        for key, value in scores.items():
            print(name,key,"MAE all/clean",round(value["all"]["mae"],2),round(value["in_range"]["mae"],2))
