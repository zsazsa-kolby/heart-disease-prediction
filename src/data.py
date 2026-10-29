from pathlib import Path

import requests

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"  # copy this from your notebook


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

