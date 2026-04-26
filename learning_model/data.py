# data.py — load and preprocess the NLI dataset

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from config import DATASET_PATH, TEST_SIZE, RANDOM_STATE, ENCODER_PATH
import joblib
import os


VALID_LABELS = {"entailment", "contradiction", "neutral"}


def load_dataset(path: str = DATASET_PATH) -> pd.DataFrame:
    """Load CSV and validate required columns."""
    df = pd.read_csv(path)
    required = {"sentence1", "sentence2", "gold_label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing columns: {missing}")

    # Keep only known labels and drop nulls
    df = df.dropna(subset=["sentence1", "sentence2", "gold_label"])
    df = df[df["gold_label"].isin(VALID_LABELS)].reset_index(drop=True)

    print(f"[DATA] Loaded {len(df)} records.")
    print(f"[DATA] Label distribution:\n{df['gold_label'].value_counts().to_string()}\n")
    return df


def encode_labels(df: pd.DataFrame, save: bool = True):
    """Encode string labels to integers. Returns (y_encoded, label_encoder)."""
    le = LabelEncoder()
    y = le.fit_transform(df["gold_label"])
    if save:
        os.makedirs(os.path.dirname(ENCODER_PATH), exist_ok=True)
        joblib.dump(le, ENCODER_PATH)
    return y, le


def split_data(df: pd.DataFrame, y):
    """Split into train/test sets."""
    return train_test_split(
        df, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )
