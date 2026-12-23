
"""Fit candidate models on the development windows and freeze a selection."""
from dataclasses import asdict, replace

import numpy as np

from audit import REPORTS, load_csv, safe_json
from baselines import both_scores
from clean import Cleaner, in_price_range
from features import Features, make_ridge
from models import Candidate, Fitted
from split import AUGUST, FOLDS, city_test


def mean_mae(result,slice_name):
    return float(np.mean([value[slice_name]["mae"] for value in result["folds"].values()]))


def candidates():
    entries = [Candidate("Ridge log RPM","ridge"),
               Candidate("Ridge dollars","ridge",target="dollars"),
               Candidate("Ridge with geometry","ridge",geo=True)]
    for name,family in [("LightGBM","lgbm"),("XGBoost","xgb"),("CatBoost","cat"),("Linear level + LightGBM","level")]:
        entries.extend([
            Candidate(f"{name} squared log RPM",family,geo=True),
            Candidate(f"{name} robust log RPM",family,loss="robust",geo=True),
        ])
    entries.append(Candidate("LightGBM squared dollars","lgbm",target="dollars",geo=True))
    return entries


def evaluate(config,folds):
    results = {window:both_scores(test,Fitted(config).fit(fit).predict(test))
               for window,fit,test in folds}
    item = {"config":asdict(config),"folds":results}
    item["mean_clean_mae"] = mean_mae(item,"in_range")
    item["mean_full_mae"] = mean_mae(item,"all")
    print(f"{config.name}: full {item['mean_full_mae']:.2f}, in-range {item['mean_clean_mae']:.2f}",flush=True)
    return item


def refine(config):
    grid = {
        "ridge":[{"alpha":.6},{"alpha":10}],
        "lgbm":[{"n_estimators":260,"num_leaves":15},{"n_estimators":250,"num_leaves":31}],
        "xgb":[{"n_estimators":250,"max_depth":3},{"n_estimators":270,"max_depth":6}],
        "cat":[{"iterations":360,"depth":4},{"iterations":340,"depth":6}],
        "level":[{"n_estimators":120,"num_leaves":11,"min_child_samples":90},
                 {"n_estimators":235,"num_leaves":15,"min_child_samples":65}],
    }
    for index,params in enumerate(grid[config.family],start=1):
        yield replace(config,name=f"{config.name} tune {index}",params=params)


def quote_diagnostic(frame):
    fit,test = AUGUST.partition(frame)
    fit = fit.loc[in_price_range(fit)]
    cleaner = Cleaner.fit(fit)
    transform = Features(geo=True,weekday=True,cities=True)
    x_fit = transform.transform(cleaner.transform(fit))
    x_test = transform.transform(cleaner.transform(test))
    y = np.log(fit.posted_rate / fit.distance)
    scores = {}
    for include in (False,True):
        # Isolated diagnostic only. Submission training never calls this function.
        a,b = x_fit.copy(),x_test.copy()
        if include:
            a["raw_quote_diagnostic"], b["raw_quote_diagnostic"] = fit.quote_signal,test.quote_signal
        model = make_ridge(a,transform.categorical)
        model.fit(a,y)
        predictions = np.exp(model.predict(b))*test.distance.to_numpy()
        scores["with_quote" if include else "without_quote"] = both_scores(test,predictions)
        if include:
            scores["raw_quote_only"] = both_scores(test,test.quote_signal.to_numpy()*test.distance.to_numpy())
    return scores


def main():
    frame = load_csv("train_test")
    folds = [(window.name,*window.partition(frame)) for window in FOLDS]
    entries = [evaluate(config,folds) for config in candidates()]
    ranking = sorted(entries,key=lambda item:item["mean_clean_mae"])
    champions = {}
    for item in ranking:
        config = item["config"]
        champions.setdefault(config["family"],Candidate(**config))
    for top in list(champions.values())[:2]:
        entries.extend(evaluate(config,folds) for config in refine(top))
    chosen = min(entries,key=lambda item:item["mean_clean_mae"])
    model = Candidate(**chosen["config"])
    ablation = evaluate(replace(model,geo=not model.geo,name=f"{model.name} geometry ablation"),folds)
    entries.append(ablation)
    if ablation["mean_clean_mae"] < chosen["mean_clean_mae"]:
        chosen = ablation
        model = Candidate(**chosen["config"])
    fit,test,hidden = city_test(frame)
    geo_scores = {}
    for geometry in (False,True):
        trial = replace(model,geo=geometry)
        geo_scores["with_geometry" if geometry else "without_geometry"] = both_scores(
            test,Fitted(trial).fit(fit).predict(test))
    # Keep the geometry decision based on the predeclared ordinary development ranking.
    audit = quote_diagnostic(frame)
    record = {"entries":entries,"chosen":chosen,"hidden_cities":hidden,
              "hidden_city_scores":geo_scores,"quote_diagnostic":audit}
    safe_json(REPORTS/"model_comparison.json",record)
    safe_json(REPORTS/"original_selected_model.json",asdict(model))
    print("Selected",model.name,flush=True)
    print("August in-range MAE without and with quote:",*[round(audit[k]["in_range"]["mae"],2)
        for k in ["without_quote","with_quote"]],flush=True)


if __name__ == "__main__":
    main()
