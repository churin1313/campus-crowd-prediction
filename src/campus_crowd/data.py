"""Data loading: the OpenML campus gym dataset, or a synthetic stand-in."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OPENML_ID = 43752  # "Crowdedness at the Campus Gym"
TARGET = "number_people"
NUMERIC_COLS = [
    "number_people", "timestamp", "day_of_week", "is_weekend", "is_holiday",
    "temperature", "is_start_of_semester", "is_during_semester", "month", "hour",
]


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_localize(None)
    for c in NUMERIC_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=[TARGET]).sort_values("date").reset_index(drop=True)
    return df


def load_openml(data_dir: str | Path = "data") -> pd.DataFrame:
    """Download the dataset from OpenML (cached to data/campus_gym.csv)."""
    cache = Path(data_dir) / "campus_gym.csv"
    if cache.exists():
        return _clean(pd.read_csv(cache))
    from sklearn.datasets import fetch_openml

    frame = fetch_openml(data_id=OPENML_ID, as_frame=True, parser="auto").frame
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(cache, index=False)
    return _clean(frame)


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load your own data (library, canteen, ...) with the same columns."""
    return _clean(pd.read_csv(path))


def make_synthetic(days: int = 365, seed: int = 0, start: str = "2023-01-02") -> pd.DataFrame:
    """Simulate a venue's occupancy every 10 minutes with the same schema as the gym data.

    Handy for offline work, tests, or as a template for simulating a library/canteen.
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=days * 144, freq="10min")
    tod = idx.hour + idx.minute / 60
    dow = idx.dayofweek.to_numpy()
    month = idx.month.to_numpy()
    weekend = (dow >= 5).astype(int)

    holiday_days = set(rng.choice(np.unique(idx.normalize()), size=8, replace=False))
    holiday = np.array([d in holiday_days for d in idx.normalize()]).astype(int)
    during = (~np.isin(month, [6, 7, 8, 12])).astype(int)
    start_sem = np.isin(idx.normalize(), pd.to_datetime(["2023-01-09", "2023-08-28"])).astype(int)
    # semester-start flag spans the first two weeks
    start_sem = (
        pd.Series(start_sem, index=idx).rolling(14 * 144, min_periods=1).max().to_numpy().astype(int)
    )

    temp = 58 + 22 * np.sin(2 * np.pi * (idx.dayofyear.to_numpy() - 100) / 365) + rng.normal(0, 4, len(idx))

    def bump(c, w):
        return np.exp(-0.5 * ((tod - c) / w) ** 2)

    profile = 0.6 * bump(12.5, 1.5) + 1.0 * bump(17.5, 2.0) + 0.5 * bump(9, 1.2)
    profile = np.where((tod < 6) | (tod > 23), 0, profile)
    lam = 38 * profile
    lam *= np.where(weekend == 1, 0.6, 1.0)
    lam *= np.where(during == 1, 1.0, 0.6)
    lam *= np.where(start_sem == 1, 1.25, 1.0)
    lam *= np.where(holiday == 1, 0.4, 1.0)
    lam *= 1 + 0.008 * (temp - 58)
    counts = rng.poisson(np.clip(lam, 0, None))

    df = pd.DataFrame({
        "number_people": counts,
        "date": idx,
        "timestamp": (idx.hour * 3600 + idx.minute * 60).to_numpy(),
        "day_of_week": dow,
        "is_weekend": weekend,
        "is_holiday": holiday,
        "temperature": temp.round(2),
        "is_start_of_semester": start_sem,
        "is_during_semester": during,
        "month": month,
        "hour": idx.hour.to_numpy(),
    })
    return df
