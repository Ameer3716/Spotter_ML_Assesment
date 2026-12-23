
"""Compare price-level trends on six retrospective two-month windows."""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","2")
os.environ.setdefault("OMP_NUM_THREADS","3")

from dataclasses import asdict, replace
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from audit import REPORTS, load_csv, safe_json, save_plot
from baselines import both_scores
from clean import in_price_range
from evaluate import breakouts, plot_holdout, rows_with_errors, worst
from models import ALTERNATION_PASSES, Candidate, Fitted
from split import Window, span

LABELS = ("Current", "Ridge days", "Daily alternating")
COLORS = ("#8297A6", "#135967", "#CF6A31")


def expanding_windows():
    starts = pd.date_range("2025-04-01","2025-09-01",freq="MS")
    return [
        Window(start.strftime("%b") + " to " + (start+pd.DateOffset(months=1)).strftime("%b"),
               start.strftime("%Y-%m-%d"),(start+pd.DateOffset(months=2)).strftime("%Y-%m-%d"))
        for start in starts
    ]


def draw_comparison(rows, chosen):
    fig, axes = plt.subplots(2,1,figsize=(9.4,5.25),sharex=True,layout="constrained")
    windows = list(dict.fromkeys(rows.window))
    positions = np.arange(len(windows))
    for i,label in enumerate(LABELS):
        values = rows.loc[rows.model.eq(label)]
        for ax,metric in zip(axes,("mae","bias"),strict=True):
            ax.bar(positions+(i-1)*.24, values[metric], .23,color=COLORS[i],
                   edgecolor="#173440" if label==chosen else "none",label=label)
    axes[0].set(ylabel="MAE ($)",title="Two-month forecasts across expanding training windows")
    axes[0].legend(frameon=False,loc="upper left",ncol=3)
    axes[1].set(ylabel="Mean bias ($)",xticks=positions,xticklabels=windows)
    axes[1].axhline(0,color="#394E5C",linewidth=.8)
    for ax in axes:
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",alpha=.15)
    axes[1].set_xlabel("Retrospective test window")
    save_plot(fig,"08_trend_comparison")


def main():
    frame=load_csv("train_test")
    prior=Candidate(**json.loads((REPORTS/"original_selected_model.json").read_text(encoding="utf-8")))
    candidates=(prior,
                replace(prior,name="Ridge days plus LightGBM",trend="ridge_days"),
                replace(prior,name="Daily residual level plus LightGBM",trend="daily_alternating"))
    windows=expanding_windows()
    entries=[]
    september={}
    for window in windows:
        fit,test=window.partition(frame)
        for label, candidate in zip(LABELS,candidates,strict=True):
            model=Fitted(candidate).fit(fit)
            prices=model.predict(test)
            assert (prices>0).all()
            scores=both_scores(test,prices)
            entries.append({"window":window.name,"fit":span(fit),"test":span(test),"model":label,"scores":scores})
            if window is windows[-1]:
                assert window.name=="Sep to Oct"
                september[label]=(fit,test,model,prices)
            print(f"{window.name:11} {label:17} MAE {scores['all']['mae']:8.2f} bias {scores['all']['bias']:8.2f}",flush=True)
    averages={}
    for label in LABELS:
        subset=[record for record in entries if record["model"]==label]
        averages[label]={part:{key:float(np.mean([v["scores"][part][key] for v in subset]))
                               for key in ("mae","bias")} for part in ("all","in_range")}
    chosen=min(LABELS,key=lambda k:averages[k]["all"]["mae"])
    selected=candidates[LABELS.index(chosen)]
    print("Mean full-window errors",averages,flush=True)
    print("Selected",selected.name,flush=True)
    safe_json(REPORTS/"trend_comparison.json",{
        "protocol":"Retrospective after the original holdout. Two-month windows overlap. Positive bias means overprediction.",
        "selection_metric":"Unweighted mean of full-window MAE",
        "daily_alternation_passes":ALTERNATION_PASSES,
        "candidates":dict(zip(LABELS,map(asdict,candidates),strict=True)),
        "selected":chosen,"averages":averages,"windows":entries,
    })
    all_rows=[{"window":e["window"],"model":e["model"],"fit_before":str(
        pd.Timestamp(e["fit"]["end"])+pd.Timedelta(days=1))[:10],
        "test_rows":e["test"]["rows"],"mae":e["scores"]["all"]["mae"],"bias":e["scores"]["all"]["bias"],
        "in_range_mae":e["scores"]["in_range"]["mae"],"in_range_bias":e["scores"]["in_range"]["bias"]}
        for e in entries]
    table=pd.DataFrame(all_rows)
    table.to_csv(REPORTS/"trend_comparison.csv",index=False,lineterminator="\n",float_format="%.6f")
    draw_comparison(table,chosen)
    fit,test,model,prices=september[chosen]
    errors=rows_with_errors(model,fit,test,prices)
    report={"candidate":selected.name,"status":"Retrospective. This period was used in model selection.",
            "scores":both_scores(test,prices),"breakouts":breakouts(errors),
            "worst":worst(errors,"retrospective_september_october"),
            "filtered_fit_rows":int(in_price_range(fit).sum())}
    safe_json(REPORTS/"revised_september_october.json",report)
    plot_holdout(errors,name="09_retrospective_errors",label="September and October")
    safe_json(REPORTS/"selected_model.json",asdict(selected))


if __name__ == "__main__":
    main()
