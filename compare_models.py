"""Compare model families for Phase 1 (will a requirement change / change frequently?).

Usage:  python compare_models.py <folder with train/validation/test.csv> [name=unseen_table.csv ...]
Needs:  pip install numpy pandas scipy scikit-learn lightgbm xgboost catboost

Same features for every model (6 first-week counts + 5,000 TF-IDF terms) unless the name says "counts".
Settings and the decision threshold are chosen on the validation rows only.
Writes model_families_comparison.csv in the current folder.
"""
import re, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier, early_stopping
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap, precision_recall_curve, roc_auc_score
from sklearn.preprocessing import MaxAbsScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
SEED = 42
NUM = ["edits_before_cutoff", "comments_before_cutoff", "field_changes_before_cutoff",
       "word_count", "links_before_cutoff", "dependents_before_cutoff"]
LGBM_TUNED = {1: dict(learning_rate=0.02, num_leaves=31, min_child_samples=50, colsample_bytree=0.5,
                      subsample=0.6, reg_lambda=1.0, scale_pos_weight=1.0),
              2: dict(learning_rate=0.02, num_leaves=7, min_child_samples=100, colsample_bytree=0.8,
                      subsample=1.0, reg_lambda=5.0, scale_pos_weight=3.0)}
read = lambda p: pd.read_csv(p, encoding="utf-8-sig")

folder = Path(sys.argv[1])
tr = read(folder / "train.csv").query("label_closed_before_next_split == 1").reset_index(drop=True)
va = read(folder / "validation.csv").query("label_closed_before_next_split == 1").reset_index(drop=True)
sets = {"test": read(folder / "test.csv")}
sets.update({a.split("=")[0]: read(a.split("=", 1)[1]) for a in sys.argv[2:]})

names = "|".join(re.escape(str(n)) for n in tr.project.unique())
clean = lambda d: d.text.fillna("").str.replace(rf"\b(?:apache|{names})\b", " ", flags=re.I, regex=True)
tfidf = TfidfVectorizer(max_features=5000, min_df=5, ngram_range=(1, 2), sublinear_tf=True,
                        stop_words="english").fit(clean(tr))
full = lambda d: hstack([csr_matrix(d[NUM].to_numpy(float)), tfidf.transform(clean(d))]).tocsr().astype(np.float32)
logc = lambda d: np.log1p(d[NUM].to_numpy(float))
scaler = MaxAbsScaler().fit(logc(tr))
counts = lambda d: scaler.transform(logc(d))
linear = lambda d: hstack([csr_matrix(counts(d)), tfidf.transform(clean(d))]).tocsr()
views = {k: {n: f(d) for n, d in dict(train=tr, validation=va, **sets).items()}
         for k, f in (("full", full), ("linear", linear), ("counts", counts))}

rng = np.random.default_rng(SEED)
pick = lambda grid: {k: v[rng.integers(len(v))] for k, v in grid.items()}


def logistic(view):
    def run(k, ytr, yva):
        for c in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3):
            for w in (None, "balanced"):
                m = LogisticRegression(C=c, class_weight=w, max_iter=3000, solver="liblinear")
                yield m.fit(views[view]["train"], ytr)
    return view, run


def forest(k, ytr, yva):
    for leaf in (5, 20, 50):
        for feats in ("sqrt", 0.05):
            for w in (None, "balanced_subsample"):
                m = RandomForestClassifier(n_estimators=300, min_samples_leaf=leaf, max_features=feats,
                                           class_weight=w, n_jobs=-1, random_state=SEED)
                yield m.fit(views["full"]["train"], ytr)


def xgboost(k, ytr, yva):
    for _ in range(10):
        s = pick(dict(learning_rate=[0.01, 0.02, 0.05], max_depth=[2, 3, 4, 6], min_child_weight=[1, 5, 20],
                      colsample_bytree=[0.2, 0.5, 0.8], subsample=[0.6, 0.8, 1.0], reg_lambda=[1, 5, 20],
                      scale_pos_weight=[1, 3, 10]))
        m = XGBClassifier(n_estimators=1500, eval_metric="aucpr", early_stopping_rounds=100,
                          tree_method="hist", random_state=SEED, n_jobs=-1, **s)
        yield m.fit(views["full"]["train"], ytr, eval_set=[(views["full"]["validation"], yva)], verbose=False)


def catboost(k, ytr, yva):
    for _ in range(6):
        s = pick(dict(learning_rate=[0.02, 0.05], depth=[3, 4, 6], l2_leaf_reg=[3, 10, 30],
                      scale_pos_weight=[1, 3, 10]))
        m = CatBoostClassifier(iterations=600, eval_metric="PRAUC", od_type="Iter", od_wait=50, rsm=0.2,
                               random_seed=SEED, verbose=False, thread_count=-1, **s)
        yield m.fit(views["full"]["train"], ytr, eval_set=(views["full"]["validation"], yva))


def lightgbm(k, ytr, yva):  # settings already tuned over 40 trials in tune_phase1.py
    m = LGBMClassifier(n_estimators=1500, subsample_freq=1, random_state=SEED, verbose=-1, **LGBM_TUNED[k])
    yield m.fit(views["full"]["train"], ytr, eval_set=[(views["full"]["validation"], yva)],
                eval_metric="average_precision",
                callbacks=[early_stopping(100, first_metric_only=True, verbose=False)])


MODELS = {"LightGBM (current)": ("full", lightgbm), "Past-edit count only": (None, None),
          "Logistic regression, counts": logistic("counts"),
          "Logistic regression, counts + text": logistic("linear"),
          "Random forest": ("full", forest), "XGBoost": ("full", xgboost), "CatBoost": ("full", catboost)}

rows = []
for k, label in ((1, "any change"), (2, "frequent change")):
    y = {n: (d.edits_after_cutoff >= k).astype(int).to_numpy() for n, d in dict(train=tr, validation=va, **sets).items()}
    boot = {n: [b for b in (np.random.default_rng(i).integers(0, len(y[n]), len(y[n])) for i in range(1000))
                if y[n][b].sum()] for n in sets}
    reference = {}
    for name, (view, run) in MODELS.items():
        start = time.time()
        if run is None:
            score = {n: d.edits_before_cutoff.to_numpy(float) for n, d in dict(validation=va, **sets).items()}
            tried = 0
        else:
            best, tried = None, 0
            for m in run(k, y["train"], y["validation"]):
                tried += 1
                v = ap(y["validation"], m.predict_proba(views[view]["validation"])[:, 1])
                if best is None or v > best[0]:
                    best = (v, m)
            score = {n: best[1].predict_proba(views[view][n])[:, 1] for n in ("validation", *sets)}
        pr, rc, th = precision_recall_curve(y["validation"], score["validation"])
        f1 = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12)
        tau = th[np.argmax(f1)]
        for n in sets:
            s, t = score[n], y[n]
            hit = s >= tau
            top = np.argsort(-s, kind="stable")[:int(0.05 * len(s))]
            if name.startswith("LightGBM"):
                reference[n] = s
                lo = hi = np.nan
            else:
                lo, hi = np.percentile([ap(t[b], s[b]) - ap(t[b], reference[n][b]) for b in boot[n]], [2.5, 97.5])
            rows.append(dict(data=n, target=label, model=name, settings_tried=tried,
                             validation_PR_AUC=ap(y["validation"], score["validation"]),
                             PR_AUC=ap(t, s), ROC_AUC=roc_auc_score(t, s), positives=t.sum(),
                             flagged=hit.sum(), found=t[hit].sum(),
                             precision=t[hit].mean() if hit.any() else 0.0, recall=t[hit].sum() / t.sum(),
                             found_in_top_5pct=t[top].sum(), PR_AUC_vs_LightGBM_low=lo, PR_AUC_vs_LightGBM_high=hi))
        pd.DataFrame(rows).to_csv("model_families_comparison.csv", index=False)
        print(f"{label:16s} {name:36s} settings {tried:2d}  val {rows[-1]['validation_PR_AUC']:.4f}  "
              f"test {[r for r in rows if r['model'] == name and r['target'] == label and r['data'] == 'test'][-1]['PR_AUC']:.4f}"
              f"  ({time.time() - start:.0f}s)", flush=True)
