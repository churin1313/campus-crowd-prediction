"""Models and helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class HourDowBaseline(BaseEstimator, RegressorMixin):
    """Predict the historical mean for each (day_of_week, hour) slot."""

    def fit(self, X, y):
        d = pd.DataFrame({"dow": X["day_of_week"].to_numpy(), "hr": X["hour"].to_numpy(), "y": np.asarray(y)})
        self.means_ = d.groupby(["dow", "hr"])["y"].mean().to_dict()
        self.global_ = float(np.mean(y))
        return self

    def predict(self, X):
        keys = zip(X["day_of_week"].to_numpy(), X["hour"].to_numpy())
        return np.array([self.means_.get(k, self.global_) for k in keys])


def get_models(seed: int = 42) -> dict:
    return {
        "baseline_hour_dow": HourDowBaseline(),
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "random_forest": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=seed
        ),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.08, random_state=seed
        ),
    }


def crowd_level(count: float, thresholds: tuple[float, float]) -> str:
    """Map a predicted head-count to Low / Medium / High using training-set terciles."""
    lo, hi = thresholds
    return "Low" if count <= lo else "Medium" if count <= hi else "High"
