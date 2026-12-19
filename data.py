#download dataset from openml and place in an appropriate path before running this code!!

from scipy.io import arff
import pandas as pd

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
    arff_file = arff.loadarff("INSERT PATH HERE") #insert dataset path here
    df = pd.DataFrame(arff_file[0])

    df.columns = [c.strip().lower() for c in df.columns]
    df = df.dropna(subset=[TARGET])  # skip rows with no head-count
    df["date"] = pd.to_datetime(df["date"], utc=True)
    return df.sort_values("date").reset_index(drop=True)
