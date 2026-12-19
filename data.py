#download dataset from open and place in the appropriate path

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
    # load dataset from the specified path
    arff_file = arff.loadarff("data/crowd_dataset.arff")
    df = pd.DataFrame(arff_file[0])

    #preprocessingggg
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.dropna(subset=[TARGET])
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.sort_values("date").reset_index(drop=True)

    return df
