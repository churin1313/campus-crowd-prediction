"""Predict the crowd for one moment.  Example:
    python predict.py "2026-02-03 17:30" 55
"""
import sys

import joblib
import pandas as pd

from data import FEATURES

when = pd.Timestamp(sys.argv[1])
temperature = float(sys.argv[2])

row = pd.DataFrame([{
    "hour": when.hour,
    "day_of_week": when.dayofweek,
    "is_weekend": int(when.dayofweek >= 5),
    "is_holiday": 0,               # change to 1 on a holiday
    "temperature": temperature,
    "is_start_of_semester": 0,     # change to 1 in the first weeks of term
    "is_during_semester": 1,       # change to 0 during breaks
    "month": when.month,
}])[FEATURES]

saved = joblib.load("outputs/model.joblib")
people = max(0, saved["model"].predict(row)[0])

if people <= saved["low"]:
    level = "Low"
elif people <= saved["high"]:
    level = "Medium"
else:
    level = "High"

print(f"About {people:.0f} people -> {level} crowd")
