
"""Refit the frozen design and rebuild both required prediction CSVs."""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","2")
os.environ.setdefault("OMP_NUM_THREADS","3")

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from audit import DATA, REPORTS, ROOT, city_coordinates, load_csv, safe_json
from clean import in_price_range
from models import Candidate, Fitted, daily_level_features


def description(values):
    values=np.asarray(values,dtype=float)
    assert len(values) and np.isfinite(values).all() and (values>0).all()
    return {"n":int(len(values)), "min":float(values.min()), "median":float(np.median(values)),
            "mean":float(values.mean()),"max":float(values.max())}


def write_csv(frame,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent,prefix=path.name,suffix=".tmp",delete=False,
                            mode="w",encoding="utf-8",newline="") as file:
        frame.to_csv(file,index=False,lineterminator="\n",float_format="%.6f")
        temp=Path(file.name)
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def december_inputs(labeled,nov_dec,december):
    coords=city_coordinates(labeled)
    if coords.city.duplicated().any():
        raise ValueError("A training city has conflicting coordinates.")
    coords=coords.set_index("city")
    frame=december.copy()
    for end in ("pickup","delivery"):
        for coord in ("lat","lon"):
            frame[f"{end}_{coord}"]=frame[end].map(coords[coord]).astype(float)
    date_median=nov_dec.groupby("date").market_index.median()
    frame["market_index"]=frame.date.map(date_median)
    if frame[["pickup_lat","pickup_lon","delivery_lat","delivery_lon","market_index"]].isna().any().any():
        raise ValueError("The fixed lane needs complete training coordinates and validation daily index.")
    return frame


def main():
    model_path=REPORTS/"selected_model.json"
    candidate=Candidate(**json.loads(model_path.read_text(encoding="utf-8")))
    labeled=load_csv("train_test")
    if "posted_rate" not in labeled:
        raise ValueError("The development file must contain labeled prices.")
    validation=load_csv("validation")
    if "posted_rate" in validation:
        raise ValueError("Validation must be an input-only file.")
    template=load_csv("validation_predictions_template")
    December_path=DATA/"december_chart_inputs.csv"
    december_original=pd.read_csv(December_path,dtype=str,keep_default_na=False)
    december=december_inputs(labeled,validation,load_csv("december_chart_inputs"))

    model=Fitted(candidate).fit(labeled)
    validation_rates=model.predict(validation)
    # Join on the ID so a different validation row order cannot move a price to the wrong load.
    keyed=pd.Series(validation_rates,index=validation.load_id)
    expected={f"TE-{i:06d}" for i in range(1,12001)}
    assert keyed.index.is_unique and template.load_id.is_unique and set(keyed.index)==set(template.load_id)==expected
    submitted=template[["load_id"]].assign(predicted_rate=template.load_id.map(keyed))
    out=december_original.copy()
    out["predicted_rate"]=model.predict(december)
    counterfactual=Fitted(candidate,market=False).fit(labeled).predict(december)
    sensitivity=pd.DataFrame({"date":december_original.date,"market_index":december.market_index,
                              "with_market_index":out.predicted_rate,"without_market_index":counterfactual})
    assert list(submitted)==["load_id","predicted_rate"]
    assert list(out)==["pickup","delivery","distance","equipment","weight","date","predicted_rate"]
    pd.testing.assert_frame_equal(out.drop(columns="predicted_rate"),december_original.drop(columns="predicted_rate"))
    assert out.date.tolist()==pd.date_range("2025-12-01","2025-12-31").strftime("%Y-%m-%d").tolist()

    valid_stats=description(submitted.predicted_rate)
    dec_stats=description(out.predicted_rate)
    alternative_stats=description(counterfactual)
    clean=labeled.loc[in_price_range(labeled)]
    dates=december_original.date.to_numpy()
    max_jump_index=int(np.argmax(np.abs(np.diff(out.predicted_rate))))
    historical=clean[(clean.pickup=="Lexington") & (clean.delivery=="Fort Wayne")
                     & (clean.equipment=="Dry Van") & clean.distance.between(330,390)]
    stats={"candidate":candidate.name,"fit_rows":int(len(clean)), "excluded_fit_rows":int(len(labeled)-len(clean)),
           "validation":valid_stats, "december":dec_stats,"december_without_index":alternative_stats,
           "december_daily_index":description(december.market_index),
           "validation_rate_per_mile":description(validation_rates/validation.distance),
           "validation_rpm_outside_fit_bounds":int((~pd.Series(validation_rates/validation.distance).between(1.2,4)).sum()),
           "december_max_daily_change":float(abs(np.diff(out.predicted_rate)[max_jump_index])),
           "december_max_change_date":dates[max_jump_index+1],
           "december_outside_historical_range":int((~out.predicted_rate.between(historical.posted_rate.min(),
                                                                                 historical.posted_rate.max())).sum()),
           "december_market_vs_no_market_mean_abs_difference":float(np.abs(out.predicted_rate-counterfactual).mean()),
           "historical_comparable_lane":description(historical.posted_rate)}
    if candidate.trend == "daily_alternating":
        stats["daily_level_coefficients"] = {
            "intercept":float(model.level.intercept_),
            **{name:float(value) for name,value in zip(model.level.feature_names_in_,model.level.coef_,strict=True)},
        }
        level_inputs = daily_level_features(model.cleaner.transform(december),market=True)
        stats["december_level_log_range"] = [float(model.level.predict(level_inputs).min()),
                                              float(model.level.predict(level_inputs).max())]
    # Compute and check all outputs before replacing any supplied fields.
    write_csv(submitted,ROOT/"validation_predictions.csv")
    write_csv(out,December_path)
    write_csv(out,REPORTS/"december_predictions.csv")
    write_csv(sensitivity,REPORTS/"december_sensitivity.csv")
    safe_json(REPORTS/"prediction_checks.json",stats)
    print(json.dumps(stats,indent=2))


if __name__ == "__main__":
    main()
