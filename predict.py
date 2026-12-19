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
    "is_holiday": 0,               # 1 on holiday
    "temperature": temperature,
    "is_start_of_semester": 0,     # 1 on first part of term
    "is_during_semester": 1,       # 0 during breaks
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
