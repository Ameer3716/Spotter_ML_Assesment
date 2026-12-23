
"""Inspect the four original inputs and create the assessment figures."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
NUMERIC = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "distance",
           "weight", "market_index", "quote_signal", "posted_rate", "predicted_rate"]
REQUIRED = {
    "train_test": ["load_id", "pickup", "delivery", *NUMERIC[:-1], "equipment", "date"],
    "validation": ["load_id", "pickup", "delivery", *NUMERIC[:-2], "equipment", "date"],
    "december_chart_inputs": ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"],
    "validation_predictions_template": ["load_id", "predicted_rate"],
}
BLUE, TEAL, ORANGE = "#275471", "#007E80", "#C1632F"


def load_csv(name: str, *, path: Path | None = None) -> pd.DataFrame:
    source = path or (DATA / f"{name}.csv")
    table = pd.read_csv(source, dtype="string", keep_default_na=False, encoding="utf-8-sig")
    if table.empty or set(table.columns) != set(REQUIRED[name]):
        raise ValueError(f"Unexpected schema or empty input: {source}")
    for col in set(table) & set(NUMERIC):
        table[col] = pd.to_numeric(table[col].str.strip(), errors="coerce").astype(float)
    if "date" in table:
        table["date"] = pd.to_datetime(table["date"], format="%Y-%m-%d", errors="coerce")
    return table


def safe_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8")


def haversine_miles(lat1, lon1, lat2, lon2):
    a, b = np.radians(lat1), np.radians(lat2)
    h = np.sin((b-a)/2)**2 + np.cos(a)*np.cos(b)*np.sin(np.radians(lon2-lon1)/2)**2
    return 3958.76 * 2 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def city_coordinates(frame: pd.DataFrame) -> pd.DataFrame:
    pairs = [frame[[end, f"{end}_lat", f"{end}_lon"]].set_axis(["city", "lat", "lon"], axis=1)
             for end in ("pickup", "delivery")]
    return pd.concat(pairs, ignore_index=True).drop_duplicates()


def round_number(value, places=5):
    return round(float(value), places) if pd.notna(value) and np.isfinite(value) else None


def source_path(name):
    path = DATA / f"{name}.csv"
    backup = ROOT / "backups" / "original" / path.name
    return backup if name == "december_chart_inputs" and backup.is_file() else path


def summary(name, frame):
    path = source_path(name)
    raw = pd.read_csv(path, dtype="string", keep_default_na=False, encoding="utf-8-sig")
    tokens = ("", "na", "n/a", "null", "unknown", "-1", "0", "999999")
    counts = {}
    for col in raw:
        values = raw[col].str.strip().str.lower()
        found = {token or "(blank)": int(values.eq(token).sum()) for token in tokens}
        if any(found.values()):
            counts[col] = {k: v for k, v in found.items() if v}
    numerics = {}
    for col in set(NUMERIC) & set(frame):
        original = raw[col].str.strip()
        converted = frame[col]
        median = converted.median() if converted.notna().any() else None
        numerics[col] = {"min": round_number(converted.min()), "median": round_number(median),
                         "max": round_number(converted.max()), "negative": int(converted.lt(0).sum()),
                         "zero": int(converted.eq(0).sum()),
                         "nonblank_unparsed": int((original.ne("") & converted.isna()).sum()),
                         "currency_or_comma": int(original.str.contains(r"[$,]", regex=True).sum())}
    result = {"shape": list(frame.shape), "columns": list(frame), "types": frame.dtypes.astype(str).to_dict(),
              "missing": {k: int(v) for k, v in frame.isna().sum().items()}, "token_counts": counts,
              "numeric": dict(sorted(numerics.items())), "duplicate_rows": int(frame.duplicated().sum()),
              "duplicate_ids": int(frame.load_id.duplicated().sum()) if "load_id" in frame else None,
              "id_blank": int(frame.load_id.str.strip().eq("").sum()) if "load_id" in frame else None,
              "date_min": frame.date.min().strftime("%Y-%m-%d") if "date" in frame else None,
              "date_max": frame.date.max().strftime("%Y-%m-%d") if "date" in frame else None,
              "bad_dates": int(frame.date.isna().sum()) if "date" in frame else None}
    for c in ("pickup", "delivery", "equipment"):
        if c in frame:
            result[f"{c}_counts"] = {k: int(v) for k, v in frame[c].value_counts().items()}
            result[f"{c}_extra_spaces"] = int(frame[c].ne(frame[c].str.strip()).sum())
            result[f"{c}_normalized_collisions"] = int(frame[c].nunique() - frame[c].str.strip().str.casefold().nunique())
    if "pickup" in frame:
        result["same_city"] = int(frame.pickup.eq(frame.delivery).sum())
    if "pickup_lat" in frame:
        straight = haversine_miles(frame.pickup_lat, frame.pickup_lon, frame.delivery_lat, frame.delivery_lon)
        valid = straight.gt(0)
        ratio = frame.distance[valid] / straight[valid]
        result["road_distance"] = {"straight_zero": int(straight.eq(0).sum()),
                                   "road_shorter_than_straight": int((ratio < 1).sum()),
                                   "road_over_twice_straight": int((ratio > 2).sum()),
                                   "ratio_quantiles": {str(k): round_number(v) for k, v in ratio.quantile([0, .01, .5, .99, 1]).items()}}
    return result


def save_plot(fig, file):
    folder = REPORTS / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{file}.png", dpi=155, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_figures(train, valid, cities, month_results, validation_months):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.labelcolor": "#263642",
                         "axes.titlelocation": "left"})
    results = []
    fig, axes = plt.subplots(2, 5, figsize=(13.1, 5.4), sharex=True, sharey=True, layout="constrained")
    in_range = train.loc[train.rpm.between(1.2,4)]
    for ax, (month, group) in zip(axes.flat, in_range.groupby(in_range.date.dt.strftime("%Y-%m")), strict=True):
        sub = group.sample(min(950, len(group)), random_state=42)
        corr = month_results[month]["in_range_rpm_correlation"]
        distance_corr = month_results[month]["distance_spearman"]
        ax.scatter(sub.rpm, sub.quote_signal, s=6, alpha=.37, color=TEAL if corr > 0 else ORANGE, linewidths=0)
        ax.set_title(f"{pd.Timestamp(month).strftime('%b')}   Price/mile r {corr:+.2f}\nRoad miles rho {distance_corr:+.2f}",fontsize=9)
        ax.set_xlim(1.2,4.0)
        ax.grid(alpha=.15)
    future = ", ".join(f"{pd.Timestamp(month).strftime('%b')} {r:+.2f}" for month,r in validation_months.items())
    fig.supxlabel(f"Actual dollars per mile (1.20 to 4.00)\nValidation quote signal vs road miles (Spearman): {future}")
    fig.supylabel("Quote signal")
    fig.suptitle("The quote signal changes meaning by month", fontweight="bold", x=.03, ha="left")
    save_plot(fig, "01_quote_signal")
    direct = [m[-2:] for m, r in month_results.items() if r["correlation"] > .25]
    reverse = [m[-2:] for m, r in month_results.items() if r["correlation"] < -.25]
    results.append(("01_quote_signal", f"Price per mile is positive in months {', '.join(direct)} and negative in {', '.join(reverse)}. August differs. The quote signal tracks road miles in informative months, but the validation correlations are {future}.",
                    "Exclude the field from all submission features. Use it only in an isolated August test."))

    fig, axes = plt.subplots(1, 2, figsize=(10.1, 3.7), layout="constrained")
    for ax, col, name in zip(axes, ["posted_rate","rpm"], ["Posted rate ($)","Dollars per mile"], strict=True):
        ax.hist(train[col].dropna(), bins=95, color=BLUE, alpha=.9)
        ax.set(xlabel=name, ylabel="Rows", yscale="log")
        ax.grid(axis="y", alpha=.16)
    for boundary in [1.2, 4]:
        axes[1].axvline(boundary, color=ORANGE, linestyle=":")
    fig.suptitle("Price distributions and the proposed error bounds", x=.03, ha="left", fontweight="bold")
    save_plot(fig, "02_price_distributions")
    odd = int((~train.rpm.between(1.2, 4)).sum())
    results.append(("02_price_distributions", f"{odd:,} training rows fall outside $1.20 to $4.00 per mile.",
                    "Keep every valid test row in the headline metrics and compare with an in-range slice."))

    fig, axes = plt.subplots(1, 2, figsize=(10.1, 3.6), layout="constrained")
    hb = axes[0].hexbin(train.distance, train.rpm, gridsize=46, mincnt=1, bins="log", cmap="Blues")
    fig.colorbar(hb, ax=axes[0], label="Rows per cell")
    axes[0].set(xlabel="Road distance (miles)", ylabel="Dollars per mile")
    eq = list(train.equipment.value_counts().index)
    axes[1].boxplot([train.loc[train.equipment == e, "rpm"].dropna() for e in eq], tick_labels=eq, showfliers=False)
    axes[1].set_ylabel("Dollars per mile")
    for label in axes[1].get_xticklabels():
        label.set_rotation(24)
    fig.suptitle("Longer loads cost less per mile and equipment matters", x=.03, ha="left", fontweight="bold")
    save_plot(fig, "03_distance_and_equipment")
    rho = train[["distance", "rpm"]].corr(method="spearman").iloc[0,1]
    results.append(("03_distance_and_equipment", f"Distance and price per mile have Spearman correlation {rho:.2f}.",
                    "Use mileage and equipment in the model and in a strong baseline."))

    fig, axes = plt.subplots(2, 1, figsize=(10.1, 4.8), sharex=True, layout="constrained")
    for frame, label, color in [(train, "Training", BLUE),(valid, "Validation inputs", ORANGE)]:
        trend = frame.set_index("date").resample("W").median(numeric_only=True)
        if label=="Training":
            axes[0].plot(trend.index, trend.rpm, color=color)
        axes[1].plot(trend.index, trend.market_index, color=color, label=label)
    axes[0].set_ylabel("Median $ per mile")
    axes[1].set_ylabel("Median market index")
    axes[1].legend(frameon=False)
    fig.suptitle("Weekly prices and market index", x=.03, ha="left", fontweight="bold")
    save_plot(fig, "04_weekly_prices")
    results.append(("04_weekly_prices", "Weekly rate and market index move through the year. Validation provides the index only.",
                    "Test a model with a separate linear market effect. Leave future labels unavailable."))

    fig, axes = plt.subplots(1, 2, figsize=(10.1, 3.4), sharex=True, layout="constrained")
    for ax, values, title in [(axes[0],train.weight,"Supplied weight"), (axes[1],train.weight.abs(),"After sign correction")]:
        ax.hist(values.dropna(),bins=70,color=TEAL)
        ax.set(title=title,xlabel="Weight (lb)",ylabel="Rows",yscale="log")
    save_plot(fig, "05_weight")
    results.append(("05_weight", f"{int(train.weight.lt(0).sum()):,} training weights have the wrong sign.",
                    "Take the absolute value. Impute missing weights from the fit rows and keep a missing flag."))

    fig, ax = plt.subplots(figsize=(10.1, 5.0), layout="constrained")
    for status, color, marker in [("Seen in training", BLUE,"o"),("Validation only", ORANGE,"^")]:
        part = cities.loc[cities.status.eq(status)]
        ax.scatter(part.lon,part.lat,s=50,c=color,marker=marker,label=status,alpha=.85)
        for row in part.loc[part.status.eq("Validation only")].itertuples():
            ax.annotate(row.city,(row.lon,row.lat),xytext=(5,4),textcoords="offset points",fontsize=8)
    ax.set(xlabel="Longitude",ylabel="Latitude",title="City coordinates from the supplied files")
    ax.grid(alpha=.18)
    ax.legend(frameon=False,loc="lower right")
    save_plot(fig,"06_city_map")
    new = int(cities.status.eq("Validation only").sum())
    results.append(("06_city_map", f"{new} city names are absent from training.",
                    "Use continuous geography and test a city holdout. No external map data is needed."))
    return [{"plot": file, "finding": finding, "decision": decision} for file, finding, decision in results]


def main():
    train, valid, dec, template = [load_csv(n,path=source_path(n)) for n in REQUIRED]
    train["rpm"] = train.posted_rate / train.distance
    month_results = {}
    for month, group in train.groupby(train.date.dt.strftime("%Y-%m")):
        ordinary = group.loc[group.rpm.between(1.2,4)]
        month_results[month] = {
            "rows": int(len(group)), "correlation": round_number(group.rpm.corr(group.quote_signal)),
            "in_range_rows":int(len(ordinary)),
            "in_range_rpm_correlation":round_number(ordinary.rpm.corr(ordinary.quote_signal)),
            "distance_correlation":round_number(group.distance.corr(group.quote_signal)),
            "distance_spearman":round_number(group.distance.corr(group.quote_signal,method="spearman")),
            "direct_mae": round_number((group.quote_signal - group.rpm).abs().mean()),
            "reverse_mae": round_number((4.15 - group.quote_signal - group.rpm).abs().mean())}
    validation_months = {month:round_number(group.distance.corr(group.quote_signal,method="spearman"))
                         for month,group in valid.groupby(valid.date.dt.strftime("%Y-%m"))}

    coords_train, coords_valid = city_coordinates(train), city_coordinates(valid)
    coords = pd.concat([coords_train, coords_valid], ignore_index=True).drop_duplicates()
    seen = set(coords_train.city)
    new = sorted(set(coords_valid.city) - seen)
    coords["status"] = np.where(coords.city.isin(seen), "Seen in training", "Validation only")
    lane = train[train.pickup.eq("Lexington") & train.delivery.eq("Fort Wayne")
                 & train.equipment.eq("Dry Van") & train.distance.between(330,390)]
    features = [c for c in REQUIRED["validation"] if c not in {"load_id", "quote_signal"}]
    copies = train.groupby(features, dropna=False).posted_rate.agg(["size", "min", "max"])
    day_index_counts = {label: int(f.groupby("date").market_index.nunique().gt(1).sum())
                        for label, f in [("training",train),("validation",valid)]}
    result = {
        "inputs": {name: summary(name, f.drop(columns="rpm", errors="ignore"))
                   for name, f in zip(REQUIRED, (train,valid,dec,template), strict=True)},
        "target":"posted_rate", "identifier":"load_id", "time":"date",
        "quote_by_month": month_results,
        "validation_quote_distance_by_month":validation_months,
        "validation_quote_spearman": {col: round_number(valid.quote_signal.corr(valid[col], method="spearman"))
                                      for col in ("distance","weight","market_index")},
        "validation_quote_equipment_medians": {k:round_number(v) for k,v in valid.groupby("equipment").quote_signal.median().items()},
        "market_days_with_multiple_values": day_index_counts,
        "median_daily_index_iqr": {
            label: round_number((f.groupby("date").market_index.quantile(.75)
                                  - f.groupby("date").market_index.quantile(.25)).median())
            for label, f in [("training",train),("validation",valid)]},
        "market_missing_without_same_day_value": {
            label:int((f.market_index.isna() & f.date.map(f.groupby("date").market_index.median()).isna()).sum())
            for label,f in [("training",train),("validation",valid)]},
        "suspect_rate_rows": int((~train.rpm.between(1.2,4)).sum()),
        "rpm_distance_spearman": round_number(train.distance.corr(train.rpm, method="spearman")),
        "rpm_market_spearman": round_number(train.rpm.corr(train.market_index, method="spearman")),
        "new_cities": new, "new_city_rows": int((~valid.pickup.isin(seen) | ~valid.delivery.isin(seen)).sum()),
        "city_count": int(coords.city.nunique()), "cities_with_multiple_coordinate_pairs": int(coords.city.duplicated().sum()),
        "same_features_groups": int(copies["size"].gt(1).sum()),
        "same_features_price_gap_over_100": int((copies["max"]-copies["min"]).gt(100).sum()),
        "training_only_columns": sorted(set(train) - set(valid) - {"rpm"}),
        "validation_columns_absent_in_december": sorted(set(valid) - set(dec)),
        "template_id_match": bool(set(template.load_id) == set(valid.load_id)),
        "validation_nov_dec": {key:int(value) for key,value in valid.date.dt.strftime("%Y-%m").value_counts().sort_index().items()},
        "historical_fixed_lane_330_to_390_mi": {"rows":int(len(lane)), "min":round_number(lane.posted_rate.min()),
                                             "median":round_number(lane.posted_rate.median()), "max":round_number(lane.posted_rate.max())},
        "figures": make_figures(train,valid,coords,month_results,validation_months),
    }
    safe_json(REPORTS / "audit.json", result)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
