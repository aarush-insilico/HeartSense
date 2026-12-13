"""Smoke test on a synthetic heart table with deliberate duplicate rows.

Run:  python tests/test_pipeline.py
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")


def synthetic(n=260, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "age": rng.integers(29, 78, n), "sex": rng.integers(0, 2, n), "cp": rng.integers(0, 4, n),
        "trestbps": rng.integers(94, 200, n), "chol": rng.integers(126, 400, n),
        "fbs": rng.integers(0, 2, n), "restecg": rng.integers(0, 3, n),
        "thalachh": rng.integers(71, 202, n), "exang": rng.integers(0, 2, n),
        "oldpeak": rng.uniform(0, 5, n).round(1), "slope": rng.integers(0, 3, n),
        "ca": rng.integers(0, 4, n), "thal": rng.integers(0, 4, n)})
    logit = 0.8 * (df.cp > 0) - 0.9 * df.exang - 0.6 * df.oldpeak + 0.03 * (df.thalachh - 150)
    df["target"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return pd.concat([df, df.sample(frac=1.5, replace=True, random_state=1)], ignore_index=True)


def run(*cmd):
    env = dict(os.environ, OMP_NUM_THREADS="1")
    r = subprocess.run([sys.executable, *cmd], cwd=ROOT, capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    return r.stdout


def main():
    with tempfile.TemporaryDirectory() as d:
        csv = os.path.join(d, "heart.csv")
        synthetic().to_csv(csv, index=False)
        out = os.path.join(d, "res")
        run("scripts/benchmark.py", "--data", csv, "--out", out, "--repeats", "1")
        s = pd.read_csv(os.path.join(out, "per_fold.csv"))
        assert set(s.model) == {"HeartSense", "XGBoost", "NODE", "TabNet", "BiLSTM", "SVM"}
        assert s.groupby("model").roc_auc.mean().max() > 0.65
        run("scripts/duplicate_leakage.py", "--data", csv, "--out", out, "--seeds", "0")
        assert os.path.exists(os.path.join(out, "duplicate_leakage.png"))
    print("benchmark (6 models) + duplicate check ok")


if __name__ == "__main__":
    main()
