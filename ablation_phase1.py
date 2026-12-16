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
run, script, p2script, out = (Path(a).resolve() for a in sys.argv[1:5])
out.mkdir(parents=True, exist_ok=True)
(out / "preds").mkdir(exist_ok=True)
sys.argv = ["x", str(run)]
spec = importlib.util.spec_from_file_location("icm", script)
icm = importlib.util.module_from_spec(spec); spec.loader.exec_module(icm)
SEED = 42

t = icm.load_standard_table()
names = "|".join(re.escape(str(n)) for n in t.project.unique())
text = t.text.str.replace(rf"\b(?:apache|{names})\b", " ", flags=re.I, regex=True)
is_tr = ((t.split == "train") & t.closed).to_numpy()
is_va = ((t.split == "validation") & t.closed).to_numpy()
is_te = (t.split == "test").to_numpy()
tf = TfidfVectorizer(max_features=5000, min_df=5, ngram_range=(1, 2), sublinear_tf=True,
                     stop_words="english").fit(text[is_tr])
words = tf.transform(text)

COUNTS = icm.BASE
QUALITY = [c for c in icm.EXTRA if not c.startswith("project_")]
HISTORY = [c for c in icm.EXTRA if c.startswith("project_")]
GROUPS = {"text": "text", "counts": COUNTS, "quality": QUALITY, "history": HISTORY}


def lgbm_search(X, y):
    best = None
    for s in icm.settings():
        m = LGBMClassifier(n_estimators=1500, subsample_freq=1, random_state=SEED, verbose=-1, **s)
        m.fit(X[is_tr], y[is_tr], eval_set=[(X[is_va], y[is_va])], eval_metric="average_precision",
              callbacks=[early_stopping(100, first_metric_only=True, verbose=False)])
        v = ap(y[is_va], m.predict_proba(X[is_va])[:, 1])
        if best is None or v > best[0]:
            best = (v, m.predict_proba(X[is_te])[:, 1])
    return best


def matrix(d, groups):
    cols = [c for g in groups if g != "text" for c in GROUPS[g]]
    parts = ([csr_matrix(d[cols].to_numpy(float))] if cols else []) + ([words] if "text" in groups else [])
    return hstack(parts).tocsr().astype(np.float32)


ALL = ["text", "counts", "quality", "history"]
FREQ = ["text", "counts"]
PLAN = {
    1: {"all inputs (final)": ALL,
        "without text": ["counts", "quality", "history"],
        "without early counts": ["text", "quality", "history"],
        "without writing quality": ["text", "counts", "history"],
        "without project history": ["text", "counts", "quality"],
        "text only": ["text"], "early counts only": ["counts"],
        "writing quality only": ["quality"], "project history only": ["history"]},
    2: {"text and early counts (final)": FREQ,
        "without text": ["counts"], "without early counts": ["text"],
        "plus writing quality": ["text", "counts", "quality"],
        "plus project history": ["text", "counts", "history"],
        "plus both": ALL},
}


def save(rows, name):
    pd.DataFrame(rows).to_csv(out / name, index=False)


rows1, rows_prior = [], []
for k in (1, 2):
    d = t.copy()
    d["project_past_rate"], d["project_past_count"] = icm.past_rate(d, "edits_after_cutoff", k)
    y = (d.edits_after_cutoff >= k).astype(int).to_numpy()
    target = "any change" if k == 1 else "frequent change"
    for label, groups in PLAN[k].items():
        v, p = lgbm_search(matrix(d, groups), y)
        np.save(out / "preds" / f"p1_{k}_{label.replace(' ', '_')}.npy", p)
        order = np.argsort(-p, kind="stable")
        rows1.append(dict(target=target, variant=label, val_PR_AUC=v, PR_AUC=ap(y[is_te], p),
                          ROC_AUC=roc_auc_score(y[is_te], p), positives=int(y[is_te].sum()),
                          top20=y[is_te][order[:int(0.20 * len(p))]].sum() / y[is_te].sum()))
        save(rows1, "ablation_phase1.csv")
        print(target, label, round(rows1[-1]["PR_AUC"], 4), round(rows1[-1]["ROC_AUC"], 4), flush=True)

    # adapted earlier methods, settings chosen on validation
    num = COUNTS + QUALITY + HISTORY
    A = d[num].to_numpy(float)
    sc = StandardScaler().fit(A[is_tr]); S = sc.transform(A)
    cand = []
    for n in (5, 15, 25, 51, 101, 201, 401):
        m = KNeighborsClassifier(n_neighbors=n).fit(S[is_tr], y[is_tr])
        cand.append((ap(y[is_va], m.predict_proba(S[is_va])[:, 1]), n, m.predict_proba(S[is_te])[:, 1]))
    knn = max(cand, key=lambda c: c[0])
    cand = []
    for bins in (3, 5, 10):
        kb = KBinsDiscretizer(n_bins=bins, encode="ordinal", strategy="quantile").fit(A[is_tr])
        B = kb.transform(A).astype(int)
        m = CategoricalNB(min_categories=bins).fit(B[is_tr], y[is_tr])
        cand.append((ap(y[is_va], m.predict_proba(B[is_va])[:, 1]), bins, m.predict_proba(B[is_te])[:, 1]))
    nb = max(cand, key=lambda c: c[0])
    cand = []
    for C in (0.01, 0.1, 1.0):
        m = LinearSVC(C=C, max_iter=5000).fit(words[is_tr], y[is_tr])
        cand.append((ap(y[is_va], m.decision_function(words[is_va])), C, m.decision_function(words[is_te])))
    svm = max(cand, key=lambda c: c[0])
    for label, (v, setting, p) in (("k-nearest neighbours on project metrics", knn),
                                   ("Bayesian classifier on project metrics", nb),
                                   ("Linear SVM on text", svm)):
        np.save(out / "preds" / f"prior_{k}_{label.split()[0]}.npy", p)
        order = np.argsort(-p, kind="stable")
        rows_prior.append(dict(target=target, method=label, setting=setting, val_PR_AUC=v, PR_AUC=ap(y[is_te], p),
                               ROC_AUC=roc_auc_score(y[is_te], p),
                               top20=y[is_te][order[:int(0.20 * len(p))]].sum() / y[is_te].sum()))
        save(rows_prior, "prior_phase1.csv")
        print("prior", target, label, round(rows_prior[-1]["PR_AUC"], 4), flush=True)

# paired bootstrap: ablated variant minus the final model
rng = np.random.default_rng(SEED)
idx = [rng.integers(0, is_te.sum(), is_te.sum()) for _ in range(2000)]
boot = []
for k, target in ((1, "any change"), (2, "frequent change")):
    y = (t.edits_after_cutoff >= k).astype(int).to_numpy()[is_te]
    full = list(PLAN[k])[0]
    load = lambda label: np.load(out / "preds" / f"p1_{k}_{label.replace(' ', '_')}.npy")
    pf = load(full)
    base = np.array([ap(y[i], pf[i]) for i in idx])
    for label in list(PLAN[k])[1:]:
        p = load(label)
        diff = np.array([ap(y[i], p[i]) for i in idx]) - base
        boot.append(dict(target=target, variant=label, diff=ap(y, p) - ap(y, pf),
                         low=np.quantile(diff, .025), high=np.quantile(diff, .975)))
    save(boot, "ablation_phase1_ci.csv")
print("bootstrap done", flush=True)

# ---------------- Phase 2: reuse the paper's script up to its feature builder
src = p2script.read_text()
src = src.split("def make(name):")[0]
g = {"__name__": "p2"}
sys.argv = ["x", str(run)]
exec(compile(src, str(p2script), "exec"), g)
tb, y, level_true, project, types = g["table"], g["y"], g["level_true"], g["project"], g["types"]
NUMS, P1 = g["BASE"], g["PHASE1"]
projects = sorted(set(project))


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
    return dict(Spearman=spearmanr(y[held], score).statistic, level_accuracy=np.mean(tl == level),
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
            level = np.digitize(score, g["level_cuts"](train, m.predict(Xa)))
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
