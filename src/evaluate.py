
"""Lock the model, examine development errors and open the final holdout once."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from audit import REPORTS, load_csv, safe_json, save_plot
from baselines import both_scores, metrics
from clean import in_price_range
from models import Candidate, Fitted
from split import FOLDS, HOLDOUT


def rows_with_errors(model, fit, test, prediction=None):
    seen = set(fit.pickup) | set(fit.delivery)
    result = test[["load_id","date","pickup","delivery","distance","equipment","posted_rate"]].copy()
    result["prediction"] = model.predict(test) if prediction is None else prediction
    result["error"] = result.prediction - result.posted_rate
    result["absolute_error"] = result.error.abs()
    result["in_range"] = in_price_range(test)
    result["city_status"] = np.where(test.pickup.isin(seen)&test.delivery.isin(seen),"Both seen","New city")
    result["distance_band"] = pd.cut(result.distance,[0,350,750,1500,np.inf],
                                     labels=["Up to 350","351 to 750","751 to 1500","Over 1500"])
    result["month"] = result.date.dt.strftime("%Y-%m")
    result["region"] = pd.cut(test.pickup_lon,[-np.inf,-102,-88,np.inf],labels=["West","Central","East"])
    return result


def breakouts(rows):
    result = {}
    for key in ["distance_band","equipment","month","city_status","region"]:
        result[key] = {}
        for value, group in rows.groupby(key,observed=True):
            clean = group.loc[group.in_range]
            result[key][str(value)] = {"all":metrics(group.posted_rate,group.prediction),
                                       "in_range":metrics(clean.posted_rate,clean.prediction) if len(clean) else None}
    return result


def worst(rows,name):
    folder = REPORTS/"private"
    folder.mkdir(parents=True,exist_ok=True)
    worst_rows = rows.nlargest(30,"absolute_error")
    worst_rows.to_csv(folder/f"{name}_worst_30.csv",index=False,float_format="%.6f")
    return {"outside_price_bounds":int((~worst_rows.in_range).sum()),
            "max_abs_error":float(worst_rows.absolute_error.max()),
            "max_in_range_error":float(rows.loc[rows.in_range,"absolute_error"].max())}


def plot_holdout(rows, *, name="07_holdout", label="holdout"):
    fig,axes=plt.subplots(1,2,figsize=(9.8,3.6),layout="constrained")
    good=rows.loc[rows.in_range]
    hb=axes[0].hexbin(good.posted_rate,good.prediction,gridsize=36,mincnt=1,bins="log",cmap="Blues")
    bound=max(float(good.posted_rate.max()),float(good.prediction.max()))
    axes[0].plot([0,bound],[0,bound],linestyle=":",color="#C1632F")
    axes[0].set(xlabel="Actual price ($)",ylabel="Predicted price ($)",title=f"In-range {label} prices")
    fig.colorbar(hb,ax=axes[0],label="Rows")
    named=good.groupby("distance_band",observed=True).absolute_error.mean()
    axes[1].bar(named.index,named,color="#007E80")
    axes[1].tick_params(axis="x",rotation=22)
    axes[1].set(ylabel="MAE ($)",xlabel="Road miles",title="In-range error by distance")
    save_plot(fig,name)


def main():
    dest = REPORTS/"holdout.json"
    if dest.exists():
        raise RuntimeError("Final holdout already scored. Read reports/holdout.json.")
    config = Candidate(**json.loads((REPORTS/"original_selected_model.json").read_text(encoding="utf-8")))
    frame = load_csv("train_test")
    dev = []
    gap = {}
    for window in FOLDS:
        fit,test = window.partition(frame)
        model = Fitted(config).fit(fit)
        dev.append(rows_with_errors(model,fit,test))
        clean = fit.loc[in_price_range(fit)]
        gap[window.name] = {"train_in_range":metrics(clean.posted_rate,model.predict(clean)),
                           "test_in_range":metrics(test.loc[in_price_range(test),"posted_rate"],
                                                  dev[-1].loc[dev[-1].in_range,"prediction"])}
    development = pd.concat(dev)
    safe_json(REPORTS/"development_errors.json",
              {"breakouts":breakouts(development),"train_test_gap":gap,"worst":worst(development,"development")})

    fit,test = HOLDOUT.partition(frame)
    model = Fitted(config).fit(fit)
    predictions = rows_with_errors(model,fit,test)
    report = {"candidate":config.name,"scores":both_scores(test,predictions.prediction.to_numpy()),
              "breakouts":breakouts(predictions),"worst":worst(predictions,"holdout"),
              "filtered_fit_rows":int(in_price_range(fit).sum())}
    plot_holdout(predictions)
    safe_json(dest,report)
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
