#!/usr/bin/env python
"""Repeated stratified 5-fold CV of HeartSense and the four baselines on the
de-duplicated table. Scaling and (optional) SMOTE are fitted per training fold.

Example:
    python scripts/benchmark.py --data data/heart.csv --repeats 2
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)

from heartsense.data import encode, folds, load, scale
from heartsense.models import ALL

COLORS = {"HeartSense": "#B22234", "XGBoost": "#E0A030", "NODE": "#2C3E6B", "TabNet": "#7A5195",
          "BiLSTM": "#4E9A6A", "SVM": "#8C8C8C"}


def metrics(y, p):
    yp = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yp, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, yp), "precision": precision_score(y, yp, zero_division=0),
            "recall": recall_score(y, yp), "f1": f1_score(y, yp), "specificity": tn / (tn + fp),
            "roc_auc": roc_auc_score(y, p)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--models", nargs="+", default=list(ALL), choices=list(ALL))
    ap.add_argument("--smote", action="store_true")
    ap.add_argument("--keep-duplicates", action="store_true",
                    help="evaluate on the raw table (duplicates can leak across folds)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df, info = load(args.data, dedupe=not args.keep_duplicates)
    X, y = encode(df)
    print(f"rows {info['rows']} | unique {info['unique_rows']} | used {info['used_rows']} "
          f"| positives {y.mean():.3f}")
    rows, oof = [], {m: np.zeros(len(y)) for m in args.models}
    for k, (tr, te) in enumerate(folds(y, n_repeats=args.repeats)):
        Xtr, Xte = scale(X.iloc[tr], X.iloc[te])
        for name in args.models:
            t0 = time.time()
            p = ALL[name]().fit(Xtr, y[tr], seed=k, smote=args.smote).predict_proba(Xte)
            if k < 5:
                oof[name][te] = p
            rows.append({"model": name, "fold": k, **metrics(y[te], p),
                         "seconds": round(time.time() - t0, 1)})
        print(f"fold {k + 1} done", flush=True)

    per = pd.DataFrame(rows)
    per.to_csv(os.path.join(args.out, "per_fold.csv"), index=False)
    keys = ["accuracy", "precision", "recall", "f1", "specificity", "roc_auc"]
    summ = per.groupby("model")[keys].agg(["mean", "std"]).sort_values(("roc_auc", "mean"), ascending=False)
    summ.to_csv(os.path.join(args.out, "summary.csv"))
    print(summ.xs("mean", axis=1, level=1).round(4).to_string())

    plt.figure(figsize=(6.5, 6))
    for name in summ.index:
        fpr, tpr, _ = roc_curve(y, oof[name])
        plt.plot(fpr, tpr, color=COLORS[name], lw=2,
                 label=f"{name} (AUC {summ.loc[name, ('roc_auc', 'mean')]:.3f} ± {summ.loc[name, ('roc_auc', 'std')]:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title(f"Out-of-fold ROC, {info['used_rows']} unique patients", fontsize=10)
    plt.legend(fontsize=8, loc="lower right"); plt.tight_layout()
    plt.savefig(os.path.join(args.out, "roc.png"), dpi=200); plt.close()

    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({**vars(args), **info}, f, indent=2)


if __name__ == "__main__":
    main()
