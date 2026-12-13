"""HeartSense (BiLSTM + XGBoost) and the four baselines from the paper:
NODE, TabNet, BiLSTM and SVM. Every model has fit(X, y, seed) and
predict_proba(X) -> P(disease). Early stopping uses an inner validation split
of the training fold, never the test fold.
"""
import copy

import numpy as np
import torch
import torch.nn as nn
from imblearn.over_sampling import SMOTE
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.svm import SVC
from xgboost import XGBClassifier


def _smote(X, y, use, seed):
    return SMOTE(random_state=seed).fit_resample(X, y) if use else (X, y)


def _train_torch(net, X, y, seed, epochs=200, patience=20, lr=1e-3, batch=32, smote=False):
    torch.manual_seed(seed); np.random.seed(seed)
    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.15, stratify=y, random_state=seed)
    Xtr, ytr = _smote(Xtr, ytr, smote, seed)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    Xt, yt = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.float32)
    Xv = torch.tensor(Xva, dtype=torch.float32)
    best, wait, state = -1.0, 0, None
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), batch):
            b = perm[i:i + batch]
            opt.zero_grad(); loss_fn(net(Xt[b]), yt[b]).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            auc = roc_auc_score(yva, torch.sigmoid(net(Xv)).numpy())
        if auc > best:
            best, wait, state = auc, 0, copy.deepcopy(net.state_dict())
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(state)
    return net


# ── BiLSTM with attention over the clinical variables ───────────
class _BiLSTMNet(nn.Module):
    """Each clinical variable is one step of the sequence (Eq. 1). An additive
    attention layer pools the hidden states (Eq. 2) before the classifier."""

    def __init__(self, n_features, emb=16, hidden=32, dropout=0.3):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n_features, emb) * 0.1)
        self.b = nn.Parameter(torch.zeros(n_features, emb))
        self.lstm = nn.LSTM(emb, hidden, batch_first=True, bidirectional=True)
        self.att = nn.Linear(2 * hidden, 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, 32), nn.ReLU(),
                                  nn.Linear(32, 1))

    def embed(self, x):
        h, _ = self.lstm(x.unsqueeze(-1) * self.w + self.b)      # (B, F, 2H)
        a = torch.softmax(self.att(torch.tanh(h)), dim=1)        # (B, F, 1)
        return (a * h).sum(1), a.squeeze(-1)

    def forward(self, x):
        return self.head(self.embed(x)[0]).squeeze(-1)


class BiLSTM:
    name = "BiLSTM"

    def fit(self, X, y, seed=42, smote=False):
        self.net = _train_torch(_BiLSTMNet(X.shape[1]), X, y, seed, smote=smote)
        return self

    @torch.no_grad()
    def predict_proba(self, X):
        self.net.eval()
        return torch.sigmoid(self.net(torch.tensor(X, dtype=torch.float32))).numpy()

    @torch.no_grad()
    def attention(self, X):
        self.net.eval()
        return self.net.embed(torch.tensor(X, dtype=torch.float32))[1].numpy()


class XGBoost:
    name = "XGBoost"

    def fit(self, X, y, seed=42, smote=False):
        X, y = _smote(X, y, smote, seed)
        self.m = XGBClassifier(n_estimators=300, learning_rate=0.03, max_depth=6, subsample=0.9,
                               colsample_bytree=0.9, eval_metric="logloss", random_state=seed,
                               n_jobs=2).fit(X, y)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X)[:, 1]


class HeartSense:
    """Weighted soft-vote of the BiLSTM and XGBoost (0.4 / 0.6), the
    combination used for the reported HeartSense numbers."""
    name = "HeartSense"

    def __init__(self, w_lstm=0.4):
        self.w = w_lstm

    def fit(self, X, y, seed=42, smote=False):
        self.lstm = BiLSTM().fit(X, y, seed, smote)
        self.xgb = XGBoost().fit(X, y, seed, smote)
        return self

    def predict_proba(self, X):
        return self.w * self.lstm.predict_proba(X) + (1 - self.w) * self.xgb.predict_proba(X)


# ── NODE ────────────────────────────────────────────────────────
class _ODT(nn.Module):
    """Soft oblivious decision tree (entmax replaced by softmax/sigmoid for simplicity)."""

    def __init__(self, n_in, depth=4):
        super().__init__()
        self.depth = depth
        self.sel = nn.Parameter(torch.randn(depth, n_in) * 0.1)
        self.thr = nn.Parameter(torch.zeros(depth))
        self.log_temp = nn.Parameter(torch.zeros(depth))
        self.leaves = nn.Parameter(torch.randn(2 ** depth) * 0.1)
        codes = torch.tensor([[(i >> d) & 1 for d in range(depth)] for i in range(2 ** depth)],
                             dtype=torch.float32)
        self.register_buffer("codes", codes)

    def forward(self, x):
        f = x @ torch.softmax(self.sel, 1).T                            # (B, depth)
        p = torch.sigmoid((f - self.thr) * torch.exp(-self.log_temp))  # (B, depth)
        p = p.unsqueeze(1)                                              # (B, 1, depth)
        route = torch.prod(self.codes * p + (1 - self.codes) * (1 - p), dim=-1)  # (B, leaves)
        return route @ self.leaves


class _NODENet(nn.Module):
    def __init__(self, n_in, trees=32, depth=4):
        super().__init__()
        self.trees = nn.ModuleList([_ODT(n_in, depth) for _ in range(trees)])

    def forward(self, x):
        return torch.stack([t(x) for t in self.trees], 1).mean(1)


class NODE(BiLSTM):
    name = "NODE"

    def fit(self, X, y, seed=42, smote=False):
        self.net = _train_torch(_NODENet(X.shape[1]), X, y, seed, lr=3e-3, smote=smote)
        return self


class TabNet:
    name = "TabNet"

    def fit(self, X, y, seed=42, smote=False):
        from pytorch_tabnet.tab_model import TabNetClassifier
        Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.15, stratify=y, random_state=seed)
        Xtr, ytr = _smote(Xtr, ytr, smote, seed)
        self.m = TabNetClassifier(n_d=8, n_a=8, n_steps=3, seed=seed, verbose=0,
                                  optimizer_params=dict(lr=2e-2), device_name="cpu")
        self.m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric=["auc"], max_epochs=200,
                   patience=25, batch_size=64, virtual_batch_size=32)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X)[:, 1]


class SVM:
    name = "SVM"

    def fit(self, X, y, seed=42, smote=False):
        X, y = _smote(X, y, smote, seed)
        g = GridSearchCV(SVC(kernel="rbf", probability=True, random_state=seed),
                         {"C": [0.3, 1, 3, 10], "gamma": ["scale", 0.01, 0.1]},
                         cv=StratifiedKFold(4, shuffle=True, random_state=seed), scoring="roc_auc")
        self.m = g.fit(X, y).best_estimator_
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X)[:, 1]


ALL = {"HeartSense": HeartSense, "XGBoost": XGBoost, "NODE": NODE, "TabNet": TabNet,
       "BiLSTM": BiLSTM, "SVM": SVM}
