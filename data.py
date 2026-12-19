"""Load the campus gym dataset (OpenML #43752)."""
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml

CACHE = Path("data/campus_gym.csv")

TARGET = "number_people"
FEATURES = [
    "hour",
    "day_of_week",
    "is_weekend",
    "is_holiday",
    "temperature",
    "is_start_of_semester",
    "is_during_semester",
    "month",
]


def load_data():
    # Download once, then reuse the saved copy.
    if not CACHE.exists():
        frame = fetch_openml(data_id=43752, as_frame=True).frame
        frame.to_csv(CACHE, index=False)

    df = pd.read_csv(CACHE)
    df["date"] = pd.to_datetime(df["date"], utc=True)
    return df.sort_values("date").reset_index(drop=True)
