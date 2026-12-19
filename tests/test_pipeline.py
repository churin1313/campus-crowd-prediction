import numpy as np

from campus_crowd.data import TARGET, make_synthetic
from campus_crowd.features import build_features
from campus_crowd.models import crowd_level, get_models
from campus_crowd.train import main as train_main
from campus_crowd.predict import predict_one

import joblib


def test_features_have_no_nans():
    df = make_synthetic(days=20)
    X = build_features(df)
    assert not X.isna().any().any()
    assert {"tod_sin", "tod_cos", "dow_sin", "dow_cos"} <= set(X.columns)


def test_models_beat_global_mean():
    df = make_synthetic(days=90)
    X, y = build_features(df), df[TARGET]
    cut = int(len(df) * 0.8)
    naive = np.abs(y.iloc[cut:] - y.iloc[:cut].mean()).mean()
    m = get_models()["hist_gradient_boosting"].fit(X.iloc[:cut], y.iloc[:cut])
    assert np.abs(y.iloc[cut:] - m.predict(X.iloc[cut:])).mean() < naive


def test_crowd_level():
    assert crowd_level(1, (5, 10)) == "Low"
    assert crowd_level(7, (5, 10)) == "Medium"
    assert crowd_level(20, (5, 10)) == "High"


def test_train_and_predict_end_to_end(tmp_path):
    train_main(["--data", "synthetic", "--days", "60", "--out", str(tmp_path)])
    assert (tmp_path / "metrics.csv").exists() and (tmp_path / "pred_vs_actual.png").exists()
    count, level = predict_one(joblib.load(tmp_path / "best_model.joblib"), "2026-02-03 17:30", 55)
    assert count >= 0 and level in {"Low", "Medium", "High"}
