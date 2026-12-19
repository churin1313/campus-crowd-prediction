"""Predict the crowd level for a given moment.

    python -m campus_crowd.predict --when "2026-02-03 17:30" --temperature 55
"""
from __future__ import annotations

import argparse

import joblib
import pandas as pd

from .features import build_features
from .models import crowd_level


def predict_one(bundle: dict, when: str, temperature: float, holiday=0, start_of_semester=0, during_semester=1):
    ts = pd.Timestamp(when)
    row = pd.DataFrame([{
        "date": ts, "timestamp": ts.hour * 3600 + ts.minute * 60, "hour": ts.hour,
        "day_of_week": ts.dayofweek, "is_weekend": int(ts.dayofweek >= 5), "is_holiday": holiday,
        "temperature": temperature, "is_start_of_semester": start_of_semester,
        "is_during_semester": during_semester, "month": ts.month,
    }])
    X = build_features(row)[bundle["features"]]
    count = max(0.0, float(bundle["model"].predict(X)[0]))
    return count, crowd_level(count, tuple(bundle["thresholds"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--when", required=True, help='e.g. "2026-02-03 17:30"')
    ap.add_argument("--temperature", type=float, required=True)
    ap.add_argument("--holiday", type=int, default=0)
    ap.add_argument("--start-of-semester", type=int, default=0)
    ap.add_argument("--during-semester", type=int, default=1)
    ap.add_argument("--model", default="outputs/best_model.joblib")
    a = ap.parse_args(argv)
    count, level = predict_one(joblib.load(a.model), a.when, a.temperature, a.holiday,
                               a.start_of_semester, a.during_semester)
    print(f"Predicted people: {count:.0f}  ->  crowd level: {level}")


if __name__ == "__main__":
    main()
