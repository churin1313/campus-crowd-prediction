"""Feature engineering."""
from __future__ import annotations

import numpy as np
import pandas as pd

BASE_FEATURES = [
    "hour", "day_of_week", "is_weekend", "is_holiday",
    "temperature", "is_start_of_semester", "is_during_semester", "month",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the model matrix: raw calendar/weather flags + cyclical time encodings."""
    X = df[[c for c in BASE_FEATURES if c in df.columns]].copy()
    if "timestamp" in df.columns:
        tod = df["timestamp"] / 3600.0  # fractional hour of day (10-minute resolution)
    else:
        tod = df["hour"].astype(float)
    X["time_of_day"] = tod
    X["tod_sin"] = np.sin(2 * np.pi * tod / 24)
    X["tod_cos"] = np.cos(2 * np.pi * tod / 24)
    X["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    X["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    return X.astype(float)
