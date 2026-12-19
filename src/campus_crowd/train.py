"""Train, evaluate and save models.

    python -m campus_crowd.train --data openml
    python -m campus_crowd.train --data synthetic
    python -m campus_crowd.train --data csv --csv my_library.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: E402
from sklearn.model_selection import TimeSeriesSplit, cross_val_score  # noqa: E402

from .data import TARGET, load_csv, load_openml, make_synthetic  # noqa: E402
from .features import build_features  # noqa: E402
from .models import get_models  # noqa: E402


def evaluate(y_true, y_pred) -> dict:
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
    }


def run(args) -> pd.DataFrame:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.data == "openml":
        df = load_openml(args.data_dir)
    elif args.data == "csv":
        df = load_csv(args.csv)
    else:
        df = make_synthetic(days=args.days)
    print(f"Loaded {len(df):,} rows  ({df['date'].min()} -> {df['date'].max()})")

    X, y = build_features(df), df[TARGET].astype(float)
    cut = int(len(df) * (1 - args.test_size))  # chronological split: no leakage from the future
    Xtr, Xte, ytr, yte = X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]

    rows, preds, fitted = [], {}, {}
    for name, model in get_models(args.seed).items():
        model.fit(Xtr, ytr)
        p = np.clip(model.predict(Xte), 0, None)
        row = {"model": name, **evaluate(yte, p)}
        if args.cv:
            cv = cross_val_score(model, Xtr, ytr, cv=TimeSeriesSplit(5), scoring="neg_mean_absolute_error")
            row["cv_MAE"] = -cv.mean()
        rows.append(row)
        preds[name], fitted[name] = p, model
        print(f"  {name:24s} MAE={row['MAE']:.3f}  RMSE={row['RMSE']:.3f}  R2={row['R2']:.3f}")

    results = pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
    results.to_csv(out / "metrics.csv", index=False)
    best = results.loc[0, "model"]
    print(f"Best model: {best}")

    # ---- plots -----------------------------------------------------------
    dates = df["date"].iloc[cut:].reset_index(drop=True)
    n = min(7 * 144, len(dates))
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(dates[-n:], yte.to_numpy()[-n:], label="actual", lw=1)
    ax.plot(dates[-n:], preds[best][-n:], label=f"predicted ({best})", lw=1)
    ax.set_title("Last week of the test period"); ax.set_ylabel("people"); ax.legend()
    fig.tight_layout(); fig.savefig(out / "pred_vs_actual.png", dpi=130); plt.close(fig)

    t = pd.DataFrame({"hour": Xte["hour"].to_numpy(), "weekend": Xte["is_weekend"].to_numpy(),
                      "actual": yte.to_numpy(), "pred": preds[best]})
    prof = t.groupby(["weekend", "hour"])[["actual", "pred"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, (flag, title) in zip(axes, [(0, "Weekday"), (1, "Weekend")]):
        if flag in prof.index.get_level_values(0):
            s = prof.loc[flag]
            ax.plot(s.index, s["actual"], label="actual"); ax.plot(s.index, s["pred"], label="predicted")
        ax.set_title(title); ax.set_xlabel("hour of day")
    axes[0].set_ylabel("avg people"); axes[0].legend()
    fig.tight_layout(); fig.savefig(out / "hourly_profile.png", dpi=130); plt.close(fig)

    sample = Xte.sample(min(5000, len(Xte)), random_state=args.seed)
    imp = permutation_importance(fitted[best], sample, yte.loc[sample.index], n_repeats=5,
                                 random_state=args.seed, scoring="neg_mean_absolute_error")
    imp = pd.Series(imp.importances_mean, index=X.columns).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    imp.plot.barh(ax=ax); ax.set_title("Permutation importance (increase in MAE)")
    fig.tight_layout(); fig.savefig(out / "feature_importance.png", dpi=130); plt.close(fig)

    # ---- save model bundle ----------------------------------------------
    thresholds = [float(v) for v in ytr.quantile([1 / 3, 2 / 3])]
    joblib.dump({"model": fitted[best], "name": best, "features": list(X.columns),
                 "thresholds": thresholds}, out / "best_model.joblib")
    (out / "summary.json").write_text(json.dumps(
        {"best_model": best, "n_rows": len(df), "thresholds": thresholds}, indent=2))
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", choices=["openml", "synthetic", "csv"], default="openml")
    ap.add_argument("--csv", help="path to your own CSV (same columns as the gym data)")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--days", type=int, default=365, help="length of synthetic data")
    ap.add_argument("--cv", action="store_true", help="also report 5-fold time-series CV MAE")
    ap.add_argument("--seed", type=int, default=42)
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
