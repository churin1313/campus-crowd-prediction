# Campus Crowd Prediction

Predict how busy a campus space is (gym, library, canteen) from the hour, day, holiday, temperature and semester dates.

Data: [Crowdedness at the Campus Gym](https://www.openml.org/d/43752) (OpenML #43752), people counts every ~10 minutes for a year. It stands in for library/canteen data.

## Run it

```bash
pip install -r requirements.txt
python train.py                          # downloads data, trains, saves model + plot
python predict.py "2026-02-03 17:30" 55  # date/time, temperature
```

## Files

| File | What it does |
|---|---|
| `data.py` | Downloads and loads the dataset, lists the feature columns |
| `train.py` | Trains RandomForest Model and a plot |
| `predict.py` | Loads the saved model and predicts one moment as Low / Medium / High |

## Features

`hour`, `day_of_week`, `is_weekend`, `is_holiday`, `temperature`, `is_start_of_semester`, `is_during_semester`, `month`

## Use your own data

Download the dataset from OpenML, then run `python train.py`.

## Predict user's input

Input a date/time in the commandline for the predict.py module and check crowd predictions.
