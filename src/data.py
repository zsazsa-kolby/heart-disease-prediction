from pathlib import Path

import pandas as pd
import requests

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"  # copy this from your notebook
COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
        "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"]
CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]

def download_data(path):
    path = Path(path)
    # 1. if the file already exists, stop here
    if path.exists():
        return path
    # 2. download the URL
    response = requests.get(URL)
    # 3. make sure the folder exists
    path.parent.mkdir(parents=True, exist_ok=True)
    # 4. write the downloaded content to path
    path.write_bytes(response.content)
    return path

def load_raw(path):
    # read the file at path into a DataFrame and return it
    return pd.read_csv(path, names=COLUMNS, na_values="?")

def clean(df):
    # 1. make a copy so the original DataFrame isn't changed
    df = df.copy()
    # 2. turn the 0-4 target into 0/1 (no disease / disease)
    df["target"] = df["target"].gt(0).astype(int)
    # 3. convert the category columns from decimals to whole numbers
    df[CATEGORICAL] = df[CATEGORICAL].astype("Int64")
    # 4. decide what to do with the missing values in ca and thal
    df = df.dropna()
    return df