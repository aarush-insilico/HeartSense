<div align="center">

# HeartSense

### Machine-augmented intelligence for cardiovascular disease prediction from structured clinical data

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-BiLSTM%20%7C%20NODE-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-ensemble-E0A030)](https://xgboost.ai/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![CI](https://github.com/aarush-insilico/HeartSense/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)

BiLSTM with attention over clinical variables + XGBoost &nbsp;|&nbsp; benchmarked against NODE, TabNet, BiLSTM and SVM

<img src="assets/heartsense_method.png" width="85%" alt="HeartSense workflow"/>

</div>

---

## What it does

HeartSense predicts elevated cardiovascular-disease risk from 13 routine clinical variables: age, sex, chest-pain type, resting blood pressure, cholesterol, fasting blood sugar, resting ECG, maximum heart rate, exercise angina, ST depression, ST slope, number of major vessels and thalassemia. A bidirectional LSTM reads the variables as a sequence, an attention layer weights them, and its probability is blended with an XGBoost model (0.4 / 0.6).

## Models

| Model | What it is here |
|---|---|
| HeartSense | soft vote of BiLSTM-attention (0.4) and XGBoost (0.6) |
| XGBoost | 300 trees, depth 6, learning rate 0.03 |
| BiLSTM | each variable becomes one time step through a learned per-feature embedding; bidirectional LSTM (Eq. 1), additive attention pooling (Eq. 2) |
| NODE | 32 soft oblivious decision trees of depth 4, averaged |
| TabNet | n_d = n_a = 8, 3 steps |
| SVM | RBF kernel, C and gamma tuned by inner 4-fold CV |

Early stopping and tuning use an inner split of each training fold. The test fold is only used for the final score.

## Results

The source table (Kaggle "Heart Disease Prediction Dataset", 1,888 rows merged from five public cohorts) contains only 602 distinct patient rows; the other 1,286 rows are exact copies. In a random 80/20 split of the raw table about 84% of test rows also appear verbatim in the training set, so a model can score highly by recognising patients it has already seen. All numbers below are computed on the 602 unique rows with repeated stratified 5-fold CV (2 repeats, 10 folds), mean ± sd:

| Model | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| HeartSense | 0.802 ± 0.036 | 0.797 ± 0.049 | 0.799 ± 0.041 | 0.805 ± 0.062 | 0.797 ± 0.034 | 0.878 ± 0.026 |
| XGBoost | 0.794 ± 0.031 | 0.798 ± 0.048 | 0.776 ± 0.039 | 0.811 ± 0.061 | 0.785 ± 0.029 | 0.877 ± 0.025 |
| SVM | 0.786 ± 0.037 | 0.787 ± 0.058 | 0.774 ± 0.062 | 0.797 ± 0.079 | 0.778 ± 0.036 | 0.862 ± 0.035 |
| BiLSTM | 0.758 ± 0.064 | 0.779 ± 0.092 | 0.733 ± 0.158 | 0.782 ± 0.123 | 0.737 ± 0.105 | 0.848 ± 0.034 |
| NODE | 0.725 ± 0.103 | 0.706 ± 0.259 | 0.619 ± 0.292 | 0.824 ± 0.115 | 0.635 ± 0.275 | 0.847 ± 0.039 |
| TabNet | 0.777 ± 0.047 | 0.789 ± 0.060 | 0.745 ± 0.100 | 0.807 ± 0.071 | 0.761 ± 0.056 | 0.845 ± 0.054 |

HeartSense keeps the top spot, but its lead over plain XGBoost (0.878 vs 0.877 AUC) is far inside the fold-to-fold spread. With ~600 patients the deep models are unstable from fold to fold, NODE most of all.

<div align="center">
<img src="assets/roc_unique_patients.png" width="48%" alt="Out-of-fold ROC on unique patients"/>
<img src="assets/duplicate_leakage.png" width="48%" alt="Effect of duplicates"/>
</div>

### Relation to the published numbers

The paper reports 96.9% accuracy for HeartSense. Those runs scaled, SMOTE-balanced and autoencoded the full 1,888-row table before a random 80/20 split, so duplicated patients sat on both sides. `scripts/duplicate_leakage.py` isolates the effect with one fixed XGBoost over 5 seeds:

| Protocol | Test rows | Accuracy | ROC-AUC |
|---|---|---|---|
| raw rows, preprocess everything, then split | 391 | 0.963 | 0.995 |
| raw rows, split first | 378 | 0.963 | 0.995 |
| unique rows, split first | 121 | 0.800 | 0.886 |

Changing the preprocessing order alone barely matters here; the duplicates are what move the score. The unique-row numbers are the ones to compare against other work.

## Quick start

```bash
git clone https://github.com/aarush-insilico/HeartSense.git
cd HeartSense
pip install -r requirements.txt
```

Download the CSV from [Kaggle](https://www.kaggle.com/datasets/mfarhaannazirkhan/heart-dataset) into `data/heart.csv` (columns `age, sex, cp, trestbps, chol, fbs, restecg, thalachh, exang, oldpeak, slope, ca, thal, target`), then:

```bash
export OMP_NUM_THREADS=1                    # avoids thread over-subscription on small CPUs
python scripts/benchmark.py --data data/heart.csv --repeats 2
python scripts/duplicate_leakage.py --data data/heart.csv
python scripts/benchmark.py --data data/heart.csv --smote          # SMOTE inside training folds
```

The whole benchmark takes under 3 minutes on a laptop CPU. `python tests/test_pipeline.py` runs everything on a synthetic table.

## Repository layout

```
HeartSense/
├── heartsense/
│   ├── data.py        de-duplication, one-hot encoding, fold-safe scaling, repeated stratified CV
│   └── models.py      HeartSense, XGBoost, BiLSTM-attention, NODE, TabNet, SVM
├── scripts/
│   ├── benchmark.py          10-fold comparison, summary table, out-of-fold ROC
│   └── duplicate_leakage.py  raw vs unique-row evaluation
├── tests/test_pipeline.py
└── assets/
```

## Authors

Aarush Aggarwal and Piyush Taneja, Thapar Institute of Engineering & Technology, Patiala.

## License

MIT, see [LICENSE](LICENSE). The dataset belongs to its Kaggle uploader and the original cohort providers and is not redistributed here.
