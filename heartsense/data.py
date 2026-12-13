"""Merged heart-disease table: duplicate handling, encoding, fold-safe scaling."""
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

TARGET = "target"
NUMERIC = ["age", "trestbps", "chol", "thalachh", "oldpeak"]
CATEGORICAL = ["cp", "restecg", "slope", "ca", "thal"]
BINARY = ["sex", "fbs", "exang"]


def load(path, dedupe=True):
    """Read the CSV. With dedupe=True every exact duplicate row is dropped, so a
    patient profile can never sit in both the training and the test fold."""
    df = pd.read_csv(path)
    info = {"rows": len(df), "unique_rows": len(df.drop_duplicates())}
    if dedupe:
        df = df.drop_duplicates().reset_index(drop=True)
    info["used_rows"] = len(df)
    return df, info


def encode(df):
    X = pd.get_dummies(df.drop(columns=[TARGET]), columns=[c for c in CATEGORICAL if c in df],
                       dtype=float)
    return X, df[TARGET].values.astype(int)


def folds(y, n_splits=5, n_repeats=2, seed=42):
    return RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                   random_state=seed).split(np.zeros(len(y)), y)


def scale(Xtr, Xte):
    cols = [c for c in NUMERIC if c in Xtr]
    s = StandardScaler().fit(Xtr[cols])
    Xtr, Xte = Xtr.copy(), Xte.copy()
    Xtr[cols], Xte[cols] = s.transform(Xtr[cols]), s.transform(Xte[cols])
    return Xtr.values.astype(np.float32), Xte.values.astype(np.float32)
