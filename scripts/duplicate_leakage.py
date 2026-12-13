#!/usr/bin/env python
"""Why de-duplicate? Same XGBoost, three protocols:

A  raw 1,888 rows, scale + SMOTE on everything, then a random 80/20 split
B  raw rows, random 80/20 split first, preprocessing on train only
C  unique rows only, 80/20 split, preprocessing on train only

Any gap between A/B and C comes from identical patient rows landing on both
sides of the split.

Example:
    python scripts/duplicate_leakage.py --data data/heart.csv
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from heartsense.data import encode, load, scale


def xgb(seed):
    return XGBClassifier(n_estimators=300, learning_rate=0.03, max_depth=6, subsample=0.9,
                         colsample_bytree=0.9, eval_metric="logloss", random_state=seed, n_jobs=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    raw, _ = load(args.data, dedupe=False)
    uniq, _ = load(args.data, dedupe=True)
    Xr, yr = encode(raw); Xu, yu = encode(uniq)
    rows = []
    for s in args.seeds:
        Xs, ys = SMOTE(random_state=s).fit_resample(StandardScaler().fit_transform(Xr), yr)
        a, b, c, d = train_test_split(Xs, ys, test_size=0.2, random_state=s)
        p = xgb(s).fit(a, c).predict_proba(b)[:, 1]
        rows.append(("A: raw rows, preprocess all, then split", s, len(d), accuracy_score(d, p > 0.5), roc_auc_score(d, p)))

        tr, te, ytr, yte = train_test_split(Xr, yr, test_size=0.2, stratify=yr, random_state=s)
        a, b = scale(tr, te)
        p = xgb(s).fit(a, ytr).predict_proba(b)[:, 1]
        seen = set(map(tuple, tr.values.round(6)))
        overlap = np.mean([tuple(r) in seen for r in te.values.round(6)])
        rows.append(("B: raw rows, split first", s, len(yte), accuracy_score(yte, p > 0.5), roc_auc_score(yte, p)))

        tr, te, ytr, yte = train_test_split(Xu, yu, test_size=0.2, stratify=yu, random_state=s)
        a, b = scale(tr, te)
        p = xgb(s).fit(a, ytr).predict_proba(b)[:, 1]
        rows.append(("C: unique rows, split first", s, len(yte), accuracy_score(yte, p > 0.5), roc_auc_score(yte, p)))
        print(f"seed {s}: {overlap:.1%} of raw test rows also appear in train", flush=True)

    df = pd.DataFrame(rows, columns=["protocol", "seed", "test_n", "accuracy", "roc_auc"])
    os.makedirs(args.out, exist_ok=True)
    df.to_csv(os.path.join(args.out, "duplicate_leakage.csv"), index=False)
    summ = df.groupby("protocol")[["test_n", "accuracy", "roc_auc"]].mean()
    print(summ.round(4).to_string())

    plt.figure(figsize=(8, 4))
    x = np.arange(len(summ)); w = 0.38
    for k, (key, col) in enumerate((("accuracy", "#2C3E6B"), ("roc_auc", "#B22234"))):
        plt.bar(x + (k - 0.5) * w, summ[key], w, color=col, label=key.replace("_", "-").upper())
        for i, v in enumerate(summ[key]):
            plt.text(x[i] + (k - 0.5) * w, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    plt.xticks(x, [i.split(": ")[1] for i in summ.index], fontsize=8)
    plt.ylim(0, 1.08); plt.legend(fontsize=8, loc="lower left")
    plt.title("Same XGBoost: effect of duplicate rows and preprocessing order", fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(args.out, "duplicate_leakage.png"), dpi=200)


if __name__ == "__main__":
    main()
