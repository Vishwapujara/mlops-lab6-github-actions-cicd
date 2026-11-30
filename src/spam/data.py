"""Load and split the UCI Spambase data."""

import hashlib
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "is_spam"


def load(path):
    """Read the CSV and drop exact duplicate rows (391 in Spambase), so no email lands in both train and test."""
    df = pd.read_csv(path)
    return df.drop_duplicates().reset_index(drop=True)


def file_hash(path):
    """Short SHA-256 of the data file, recorded in the model card to tie a model to its data."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def split(df, test_size, calibration_size, seed):
    """Stratified train / calibration / test split."""
    rest, test = train_test_split(df, test_size=test_size, stratify=df[TARGET], random_state=seed)
    train, calib = train_test_split(rest, test_size=calibration_size, stratify=rest[TARGET], random_state=seed)
    return train, calib, test


def xy(df):
    return df.drop(columns=TARGET), df[TARGET].to_numpy()
