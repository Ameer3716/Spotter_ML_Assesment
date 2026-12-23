
"""Construct features available before the load price is known."""
from dataclasses import dataclass

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from audit import haversine_miles
from clean import COORDS


@dataclass(frozen=True)
class Features:
    geo: bool = False
    weekday: bool = False
    cities: bool = False
    market: bool = True

    def transform(self, frame):
        table = frame[["distance","weight","weight_missing","equipment"]].copy()
        table["log_distance"] = np.log(table.distance)
        if self.market:
            table["market_index"] = frame.market_index
        if self.geo:
            table[COORDS] = frame[COORDS]
            p, d = np.radians(frame.pickup_lat), np.radians(frame.delivery_lat)
            delta = np.radians(frame.delivery_lon-frame.pickup_lon)
            bearing = np.arctan2(np.sin(delta)*np.cos(d),
                np.cos(p)*np.sin(d)-np.sin(p)*np.cos(d)*np.cos(delta))
            table["eastward"] = np.sin(bearing)
            table["northward"] = np.cos(bearing)
            table["straight_distance"] = haversine_miles(frame.pickup_lat,frame.pickup_lon,
                                                        frame.delivery_lat,frame.delivery_lon)
        if self.weekday:
            table["weekday"] = frame.date.dt.dayofweek.astype(str)
        if self.cities:
            table[["pickup","delivery"]] = frame[["pickup","delivery"]]
        # An allowlist is safer than dropping a short list of forbidden columns.
        assert not {"load_id","posted_rate","quote_signal","date"}.intersection(table)
        assert not table.isna().any().any()
        return table

    @property
    def categorical(self):
        return ["equipment"] + (["weekday"] if self.weekday else []) + (["pickup","delivery"] if self.cities else [])


def make_ridge(frame, categories, alpha=3):
    numeric = [c for c in frame if c not in set(categories) | {"distance","log_distance"}]
    encoded = ColumnTransformer([
        ("distance",SplineTransformer(n_knots=7,degree=3,extrapolation="linear"),["log_distance"]),
        ("numeric",StandardScaler(),numeric),
        ("categories",OneHotEncoder(handle_unknown="ignore",sparse_output=False),categories),
    ])
    return make_pipeline(encoded,Ridge(alpha=alpha))
