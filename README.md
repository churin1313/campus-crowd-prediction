# Campus Crowd Prediction

Predict how busy a campus space is (gym, library, canteen) from the time of day, calendar and weather, using machine learning. The output is a head-count estimate plus a simple **Low / Medium / High** crowd level.

The project is built on the public **[Crowdedness at the Campus Gym](https://www.openml.org/d/43752)** dataset (OpenML #43752): people counts recorded every ~10 minutes for about a year. It stands in for library and canteen data, which usually follow the same rhythm (class schedules, meal peaks, exams, weekends, holidays). The same pipeline can be pointed at your own CSV or at simulated data.

## Dataset and features

| Column | Meaning |
|---|---|
| `number_people` | **Target**: people present at the time of the reading |
| `date`, `timestamp` | Reading time; seconds since midnight |
| `hour`, `day_of_week`, `month` | Calendar features |
| `is_weekend`, `is_holiday` | Binary flags |
| `temperature` | Outdoor temperature |
| `is_start_of_semester`, `is_during_semester` | Academic calendar flags |

Engineered features: fractional time of day plus sine/cosine encodings of time of day and day of week, so that 23:50 and 00:00 are "close" to the model.

## Models

| Model | Why |
|---|---|
| `baseline_hour_dow` | Historical mean per (weekday, hour), the bar every real model must beat |
| `ridge` | Linear reference |
| `random_forest` | Non-linear, robust |
| `hist_gradient_boosting` | Strong tabular model, fast |

**Evaluation is chronological**: the first 80% of the year trains, the last 20% tests, so the model is never scored on data from before its training period. Metrics: MAE, RMSE, R². Add `--cv` for time-series cross-validation.

## Quick start

```bash
git clone https://github.com/<your-username>/campus-crowd-prediction.git
cd campus-crowd-prediction
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .

# Train on the real OpenML data (downloads once, cached in data/)
python -m campus_crowd.train --data openml --cv

# No internet? Use the built-in simulator
python -m campus_crowd.train --data synthetic

# Predict a moment
python -m campus_crowd.predict --when "2026-02-03 17:30" --temperature 55
```

Outputs land in `outputs/`: `metrics.csv`, `pred_vs_actual.png`, `hourly_profile.png`, `feature_importance.png`, `best_model.joblib`, `summary.json`.

## Results

Run the training command and paste your `outputs/metrics.csv` here.

| Model | MAE | RMSE | R² |
|---|---|---|---|
| _fill in after running on the OpenML data_ | | | |

## Using it for a library or canteen

1. Collect or simulate a CSV with the same columns (`date`, `number_people`, `timestamp`, `hour`, `day_of_week`, `is_weekend`, `is_holiday`, `temperature`, `is_start_of_semester`, `is_during_semester`, `month`).
2. Run `python -m campus_crowd.train --data csv --csv my_library.csv`.
3. Venue-specific signals worth adding in `features.py`: exam-period flag, class-change times (canteen), meal-time windows, event days.

`campus_crowd.data.make_synthetic` is a template for simulating a venue (peaks at lunch and early evening, weekend and holiday dips, semester effects).

## Project structure

```
src/campus_crowd/
  data.py       OpenML loader, CSV loader, synthetic generator
  features.py   feature engineering
  models.py     baseline + sklearn models, crowd-level helper
  train.py      train / evaluate / plot / save
  predict.py    CLI for single predictions
tests/          pytest suite (runs offline on synthetic data)
```

Run the tests with `pytest -q`.

## Ideas for next steps

- Add lag features (counts 10 / 30 / 60 minutes ago) for short-term forecasting
- Hyperparameter search with `TimeSeriesSplit`
- Weather forecast and real timetable/exam data as inputs
- A small Streamlit dashboard for live crowd levels

## License

MIT
