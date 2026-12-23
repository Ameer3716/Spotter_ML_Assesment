
"""Candidate models. Every estimator is fit on past labeled rows only."""
from dataclasses import dataclass, field

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

from clean import Cleaner, in_price_range
from features import Features, make_ridge
from split import SEED

THREADS = 3
TREND_ORIGIN = pd.Timestamp("2025-01-01")
ALTERNATION_PASSES = 3


@dataclass(frozen=True)
class Candidate:
    name: str
    family: str
    target: str = "log_rpm"
    loss: str = "squared"
    geo: bool = False
    params: dict = field(default_factory=dict)
    trend: str = "none"


def days_since_origin(frame):
    return (frame.date - TREND_ORIGIN).dt.days


def daily_level_features(frame, *, market):
    result = days_since_origin(frame).rename("days_since_origin").to_frame()
    if market:
        result["daily_market_index"] = frame.market_index.groupby(frame.date).transform("median")
    return result


class Fitted:
    def __init__(self, candidate, *, market=True):
        self.candidate = candidate
        if candidate.trend not in {"none", "ridge_days", "daily_alternating"}:
            raise ValueError(f"Unknown trend: {candidate.trend}")
        if candidate.trend != "none" and (candidate.family, candidate.target) != ("level", "log_rpm"):
            raise ValueError("Trend variants require the two-stage log rate model.")
        self.market = market
        daily = candidate.trend == "daily_alternating"
        self.features = Features(geo=candidate.geo, weekday=not daily, cities=True, market=market and not daily)
        self.cleaner = None
        self.encoder = None
        self.level = None
        self.model = None

    def fit(self, frame):
        eligible = in_price_range(frame)
        fit = frame.loc[eligible]
        self.cleaner = Cleaner.fit(fit)
        if self.candidate.trend == "daily_alternating":
            # Aggregate input-only index over the entire date before filtering suspect targets.
            inputs = self.cleaner.transform(frame)
            fit_inputs = inputs.loc[eligible]
            daily = daily_level_features(inputs, market=self.market).loc[eligible]
        else:
            fit_inputs = self.cleaner.transform(fit)
            daily = None
        x = self.features.transform(fit_inputs)
        y = fit.posted_rate.to_numpy()
        if self.candidate.target == "log_rpm":
            y = np.log(y / fit.distance.to_numpy())
        self._fit(x, y, fit_inputs, daily)
        return self

    def _fit(self, x, y, frame, daily):
        config = self.candidate
        categories = self.features.categorical
        fields = dict(config.params)
        robust = config.loss == "robust"
        if config.family == "ridge":
            self.model = make_ridge(x,categories,alpha=fields.get("alpha",3))
        elif config.family == "cat":
            settings = dict(iterations=220,depth=5,learning_rate=.08,random_seed=SEED,
                            thread_count=THREADS,allow_writing_files=False,verbose=False,
                            loss_function="MAE" if robust else "RMSE",cat_features=categories)
            self.model = CatBoostRegressor(**(settings | fields))
        else:
            if config.family == "level" and daily is None:
                # Extrapolate linearly if the market index moves beyond the fit range.
                level_x = self._ridge_level_features(x, frame)
                self.level = make_ridge(level_x,categories,alpha=3)
                self.level.fit(level_x,y)
                y = y - self.level.predict(level_x)
                x = x.drop(columns="market_index",errors="ignore")
            assert not {"days_since_origin", "daily_market_index", "date", "quote_signal"}.intersection(x)
            numbers = [col for col in x if col not in categories]
            self.encoder = ColumnTransformer([
                ("category",OneHotEncoder(handle_unknown="ignore"),categories),
                ("numbers","passthrough",numbers),
            ],sparse_threshold=1.0)
            x = self.encoder.fit_transform(x)
            if config.family in {"lgbm","level"}:
                settings = dict(n_estimators=170,num_leaves=23,min_child_samples=45,learning_rate=.07,
                                n_jobs=THREADS,random_state=SEED,verbosity=-1,deterministic=True,
                                force_col_wise=True,objective="huber" if robust else "regression")
                if robust:
                    settings["alpha"] = .08 if config.target == "log_rpm" else 120.0
                self.model = LGBMRegressor(**(settings | fields))
            elif config.family == "xgb":
                settings = dict(n_estimators=190,max_depth=5,learning_rate=.07,n_jobs=THREADS,
                                random_state=SEED,tree_method="hist",
                                objective="reg:absoluteerror" if robust else "reg:squarederror")
                self.model = XGBRegressor(**(settings | fields))
            else:
                raise ValueError(f"Unknown model family {config.family}")
        if daily is None:
            self.model.fit(x,y)
        else:
            self._fit_daily_alternating(x, y, frame.date, daily)

    def _ridge_level_features(self, x, frame):
        if self.candidate.trend == "ridge_days":
            return x.assign(days_since_origin=days_since_origin(frame))
        return x

    def _fit_daily_alternating(self, x, y, dates, level_inputs):
        """Fit the linear level to daily median log residuals and the tree to individual loads."""
        self.level = LinearRegression()
        load_effect = np.zeros_like(y)

        def refit_level():
            summary = level_inputs.assign(residual=y - load_effect).groupby(dates).median()
            self.level.fit(summary[level_inputs.columns], summary.residual)

        for _ in range(ALTERNATION_PASSES):
            refit_level()
            self.model.fit(x, y - self.level.predict(level_inputs))
            load_effect = self.model.booster_.predict(x, num_threads=THREADS)
        refit_level()

    def predict(self, frame):
        prepared = self.cleaner.transform(frame)
        x = self.features.transform(prepared)
        if self.candidate.trend == "daily_alternating":
            level = self.level.predict(daily_level_features(prepared, market=self.market))
        elif self.level is not None:
            level = self.level.predict(self._ridge_level_features(x, prepared))
        else:
            level = 0.0
        if self.level is not None:
            x = x.drop(columns="market_index",errors="ignore")
        if self.encoder is not None:
            x = self.encoder.transform(x)
        if self.candidate.family in {"lgbm","level"}:
            y = self.model.booster_.predict(x,num_threads=THREADS) + level
        else:
            y = self.model.predict(x) + level
        if self.candidate.target == "log_rpm":
            y = np.exp(y) * frame.distance.to_numpy()
        return np.asarray(y)
