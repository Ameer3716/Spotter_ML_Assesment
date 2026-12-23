
"""Use development windows to decide which feature groups are worth testing."""
from dataclasses import asdict

import numpy as np

from audit import REPORTS, load_csv, safe_json
from baselines import both_scores
from clean import Cleaner, in_price_range
from features import Features, make_ridge
from split import FOLDS

OPTIONS = {
    "core no market":Features(market=False),
    "core + market":Features(),
    "core + market + geometry":Features(geo=True),
    "core + market + geometry + weekday":Features(geo=True,weekday=True),
    "all groups":Features(geo=True,weekday=True,cities=True),
    "all except market":Features(geo=True,weekday=True,cities=True,market=False),
    "all except weekday":Features(geo=True,cities=True),
    "all except geometry":Features(weekday=True,cities=True),
}


def main():
    frame = load_csv("train_test")
    report = {}
    for name, specification in OPTIONS.items():
        results = {}
        for window in FOLDS:
            fit, test = window.partition(frame)
            fit = fit.loc[in_price_range(fit)]
            cleaner = Cleaner.fit(fit)
            x_fit = specification.transform(cleaner.transform(fit))
            x_test = specification.transform(cleaner.transform(test))
            model = make_ridge(x_fit,specification.categorical)
            model.fit(x_fit,np.log(fit.posted_rate / fit.distance))
            p = np.exp(model.predict(x_test))*test.distance.to_numpy()
            results[window.name] = both_scores(test,p)
        mean = float(np.mean([v["in_range"]["mae"] for v in results.values()]))
        report[name] = {"spec":asdict(specification),"mean_clean_mae":mean,"folds":results}
        print(f"{name}: {mean:.2f}")
    best = min(report, key=lambda name:report[name]["mean_clean_mae"])
    report["selected"] = best
    safe_json(REPORTS/"features.json",report)
    print("Selected starting set:",best)


if __name__ == "__main__":
    main()
