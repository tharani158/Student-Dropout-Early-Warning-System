
import pandas as pd
from pathlib import Path

files = {
    "UCI": Path("data/raw/student_dropout_dataset_cleaned.csv"),
    "Kaggle": Path("data/raw/kaggle_synthetic.csv")
}

for name, path in files.items():
    print(f"\n========== {name} DATASET ==========")

    df = pd.read_csv(path)

    print("Shape:", df.shape)

    print("\nMissing values:")
    print(df.isnull().sum()[df.isnull().sum() > 0])

    print("\nTotal missing cells:", df.isnull().sum().sum())

    print("\nDuplicate rows:", df.duplicated().sum())

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nTarget distribution:")

    target = "Target" if name == "UCI" else "Dropout"

    print(df[target].value_counts(dropna=False))

    print("\nTarget data type:", df[target].dtype)
