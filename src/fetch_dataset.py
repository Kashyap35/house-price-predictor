# src/fetch_dataset.py
import pandas as pd
from sklearn.datasets import fetch_california_housing
import os

def fetch_and_save_csv(path=None):
    data = fetch_california_housing(as_frame=True)
    df = data.frame
    if path is None:
        project_root = os.path.dirname(os.path.dirname(__file__))
        path = os.path.join(project_root, "data", "house.csv")
    df.to_csv(path, index=False)
    print(f"Saved dataset to {path}. Shape: {df.shape}")

if __name__ == "__main__":
    fetch_and_save_csv()
