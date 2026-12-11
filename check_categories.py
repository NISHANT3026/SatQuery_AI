import pandas as pd
import os

folders = [
    "agriculture",
    "forest",
    "mixed",
    "roads_infrastructure",
    "urban",
    "water"
]

for folder in folders:
    path = os.path.join("dataset", folder, "samples.csv")
    df = pd.read_csv(path)
    print(folder, ":", len(df))