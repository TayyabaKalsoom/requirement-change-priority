"""Ablation study and adapted earlier methods, on the paper's train/validation/test split.

Usage: python ablation.py <run folder> <improve_change_model.py> <phase2_tuned.py> <output folder>
Phase 1: same 40-setting search as the final models, chosen on validation only.
Phase 2: leave one project out, same forest and features as Table 4 of the paper.
"""
import importlib.util, io, re, sys, warnings, contextlib
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from scipy.sparse import csr_matrix, hstack
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (average_precision_score as ap, roc_auc_score, f1_score,
                             balanced_accuracy_score)
from sklearn.naive_bayes import CategoricalNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")
run, p2script, out = (Path(a).resolve() for a in sys.argv[1:4])
SEED = 42
import os; os.chdir(out)

def save(rows, name):
    pd.DataFrame(rows).to_csv(out / name, index=False)

# ---------------- Phase 2: reuse the paper's script up to its feature builder
src = p2script.read_text()
src = src.split("def make(name):")[0]
g = {"__name__": "p2"}
sys.argv = ["x", str(run)]
exec(compile(src, str(p2script), "exec"), g)
tb, y, level_true, project, types = g["table"], g["y"], g["level_true"], g["project"], g["types"]
NUMS, P1 = g["BASE"], g["PHASE1"]
projects = sorted(set(project))


def level_cuts(train, pred_train):
    shares = [np.mean(level_true[train] == 0), np.mean(level_true[train] <= 1)]
    return np.quantile(pred_train, shares)


def p2_matrix(train, held, use):
    cols = (NUMS if "counts" in use else []) + (P1 if "phase1" in use else [])
    dense = tb[cols].to_numpy(float)
    if "type" in use:
        dense = np.hstack([dense, types.to_numpy(float)])
    if "text" not in use:
        return dense[train].astype(np.float32), dense[held].astype(np.float32)
    v = TfidfVectorizer(max_features=3000, min_df=5, ngram_range=(1, 2), sublinear_tf=True,
                        stop_words="english").fit(tb.text[train])
    return tuple(np.hstack([dense[m], v.transform(tb.text[m]).toarray()]).astype(np.float32) for m in (train, held))


def metrics(held, score, level):
    tl = level_true[held]
    return dict(Spearman=spearmanr(y[held], score).statistic, MAE=np.mean(np.abs(y[held] - score)), level_accuracy=np.mean(tl == level),
                balanced_accuracy=balanced_accuracy_score(tl, level), macro_F1=f1_score(tl, level, average="macro"))


FULL = ["text", "counts", "type", "phase1"]
VARIANTS = {"all inputs (final)": FULL, "without text": ["counts", "type", "phase1"],
            "without early counts": ["text", "type", "phase1"], "without issue type": ["text", "counts", "phase1"],
            "without Phase 1 probabilities": ["text", "counts", "type"],
            "Random forest classifier on text, counts and type": None,
            "Linear SVM classifier on text": None}
rows2 = []
for label, use in VARIANTS.items():
    for pr in projects:
        train, held = project != pr, project == pr
        if use is not None:
            Xa, Xb = p2_matrix(train, held, use)
            m = RandomForestRegressor(n_estimators=200, min_samples_leaf=10, max_features="sqrt",
                                      n_jobs=-1, random_state=SEED).fit(Xa, y[train])
            score = m.predict(Xb)
            level = np.digitize(score, level_cuts(train, m.predict(Xa)))
        elif label.startswith("Random forest"):
            Xa, Xb = p2_matrix(train, held, ["text", "counts", "type"])
            m = RandomForestClassifier(n_estimators=200, min_samples_leaf=10, max_features="sqrt",
                                       n_jobs=-1, random_state=SEED).fit(Xa, level_true[train])
            prob = m.predict_proba(Xb)
            level, score = m.classes_[prob.argmax(1)], prob @ m.classes_
        else:
            v = TfidfVectorizer(max_features=3000, min_df=5, ngram_range=(1, 2), sublinear_tf=True,
                                stop_words="english").fit(tb.text[train])
            m = LinearSVC(C=0.1, max_iter=5000).fit(v.transform(tb.text[train]), level_true[train])
            dec = m.decision_function(v.transform(tb.text[held]))
            level = m.classes_[dec.argmax(1)]
            soft = np.exp(dec - dec.max(1, keepdims=True)); soft /= soft.sum(1, keepdims=True)
            score = soft @ m.classes_
        rows2.append(dict(variant=label, project=pr, **metrics(held, score, level)))
        save(rows2, "ablation_phase2_by_project.csv")
    mean = pd.DataFrame(rows2).query("variant == @label").drop(columns=["variant", "project"]).mean()
    print("phase2", label, mean.round(4).to_dict(), flush=True)
# always-Major reference on the same measures
ref = [metrics(project == pr, y[project == pr] * 0 + np.arange((project == pr).sum()) * 0 + 3, np.ones((project == pr).sum(), int))
       for pr in projects]
print("always Major", pd.DataFrame(ref).drop(columns="Spearman").mean().round(4).to_dict(), flush=True)
print("ALL DONE", flush=True)
