
"""Candidate models. Every estimator is fit on past labeled rows only."""
from dataclasses import dataclass, field

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

from clean import Cleaner, in_price_range
from features import Features, make_ridge
from split import SEED

THREADS = 3


@dataclass(frozen=True)
class Candidate:
    name: str
    family: str
    target: str = "log_rpm"
    loss: str = "squared"
    geo: bool = False
    params: dict = field(default_factory=dict)


class Fitted:
    def __init__(self, candidate, *, market=True):
        self.candidate = candidate
        self.features = Features(geo=candidate.geo, weekday=True, cities=True, market=market)
        self.cleaner = None
        self.encoder = None
        self.level = None
        self.model = None

    def fit(self, frame):
        fit = frame.loc[in_price_range(frame)]
        self.cleaner = Cleaner.fit(fit)
        x = self.features.transform(self.cleaner.transform(fit))
        y = fit.posted_rate.to_numpy()
        if self.candidate.target == "log_rpm":
            y = np.log(y / fit.distance.to_numpy())
        self._fit(x,y)
        return self

    def _fit(self, x, y):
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
            if config.family == "level":
                # Extrapolate linearly if the market index moves beyond the fit range.
                self.level = make_ridge(x,categories,alpha=3)
                self.level.fit(x,y)
                y = y - self.level.predict(x)
                x = x.drop(columns="market_index",errors="ignore")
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
        self.model.fit(x,y)

    def predict(self, frame):
        x = self.features.transform(self.cleaner.transform(frame))
        level = self.level.predict(x) if self.level is not None else 0.0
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
