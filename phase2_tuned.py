"""Phase 2 without expert raters: predict the priority recorded in Jira.

Usage:  python phase2_jira.py <folder with train/validation/test.csv>
Needs:  numpy pandas scipy scikit-learn lightgbm shap

This is NOT the four-factor model. No developer, user, technical or industry scores are
used. The label is the Jira priority the issue had at the cut-off (creation + 7 days):
Trivial 1, Minor 2, Major 3, Critical 4, Blocker 5. Levels: Low = Trivial/Minor,
Medium = Major, High = Critical/Blocker. Hyperparameters are fixed (not tuned).
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, shap
from lightgbm import early_stopping
from scipy.sparse import csr_matrix, hstack
from sklearn.metrics import average_precision_score
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (balanced_accuracy_score, f1_score, mean_absolute_error,
                             ndcg_score, r2_score)
from sklearn.model_selection import GroupKFold

SEED, TAU = 42, 0.0467  # TAU: change threshold chosen on validation in Phase 1
SCORE = {"Trivial": 1, "Minor": 2, "Major": 3, "Critical": 4, "Blocker": 5}
HIST = ["edits_before_cutoff", "comments_before_cutoff", "field_changes_before_cutoff"]
BASE = ["word_count", "edits_before_cutoff", "comments_before_cutoff",
        "links_before_cutoff", "dependents_before_cutoff"]
PHASE1 = ["change_probability", "frequent_probability"]

split_dir = Path(sys.argv[1])
table = pd.concat([pd.read_csv(split_dir / f"{s}.csv", encoding="utf-8-sig")
                   for s in ("train", "validation", "test")], ignore_index=True)
pool = table[(table.split == "train") & (table.label_closed_before_next_split == 1)]

# Phase 1 (tuned) probabilities, out-of-fold: the model never sees the requirement it scores
import re
NUM1 = ["edits_before_cutoff", "comments_before_cutoff", "field_changes_before_cutoff",
        "word_count", "links_before_cutoff", "dependents_before_cutoff"]
full = pd.concat([pd.read_csv(split_dir / f"{s}.csv", encoding="utf-8-sig") for s in ("train", "validation", "test")], ignore_index=True)
names_re = "|".join(re.escape(str(n)) for n in full.project.unique())
text1 = full.text.fillna("").str.replace(rf"\b(?:apache|{names_re})\b", " ", flags=re.I, regex=True)
closed = full.label_closed_before_next_split == 1
is_tr, is_va = (full.split == "train") & closed, (full.split == "validation") & closed
tf0 = TfidfVectorizer(max_features=5000, min_df=5, ngram_range=(1, 2), sublinear_tf=True, stop_words="english").fit(text1[is_tr])
def X1(tf, mask):
    return hstack([csr_matrix(full.loc[mask, NUM1].to_numpy(float)), tf.transform(text1[mask])]).tocsr().astype(np.float32)
TUNED = {"change_probability": (1, 0.061721144305796144, dict(learning_rate=0.02, num_leaves=31, min_child_samples=50, colsample_bytree=0.5, subsample=0.6, reg_lambda=1.0, scale_pos_weight=1.0)),
         "frequent_probability": (2, 0.1021948375896218, dict(learning_rate=0.02, num_leaves=7, min_child_samples=100, colsample_bytree=0.8, subsample=1.0, reg_lambda=5.0, scale_pos_weight=3.0))}
fold_of = np.random.default_rng(SEED).integers(0, 5, len(table))
assert (full.key.to_numpy() == table.key.to_numpy()).all()
for col, (k, tau, s) in TUNED.items():
    y1 = (full.edits_after_cutoff >= k).astype(int)
    # number of trees: early stopping on validation, as in the tuning step
    m = LGBMClassifier(n_estimators=1500, subsample_freq=1, random_state=SEED, verbose=-1, **s)
    m.fit(X1(tf0, is_tr), y1[is_tr], eval_set=[(X1(tf0, is_va), y1[is_va])], eval_metric="average_precision",
          callbacks=[early_stopping(100, first_metric_only=True, verbose=False)])
    trees = m.best_iteration_
    test_p = m.predict_proba(X1(tf0, full.split == "test"))[:, 1]
    print(col, "trees", trees, "test PR-AUC check", round(average_precision_score(y1[full.split == "test"], test_p), 4))
    p = np.zeros(len(table))
    for fold in range(5):
        held = fold_of == fold
        tr = is_tr.to_numpy() & ~held
        tf = TfidfVectorizer(max_features=5000, min_df=5, ngram_range=(1, 2), sublinear_tf=True, stop_words="english").fit(text1[tr])
        mm = LGBMClassifier(n_estimators=trees, subsample_freq=1, random_state=SEED, verbose=-1, **s).fit(X1(tf, tr), y1[tr])
        p[held] = mm.predict_proba(X1(tf, held))[:, 1]
    table[col] = p
table["change_type_forecast"] = np.where(table.change_probability < TUNED["change_probability"][1], "No change",
    np.where(table.frequent_probability >= TUNED["frequent_probability"][1], "Frequently Changed", "Non-Frequently Changed"))
print(table.change_type_forecast.value_counts())

n_all = len(table)
table = table[table.jira_priority_at_cutoff.isin(SCORE)].reset_index(drop=True)
y = table.jira_priority_at_cutoff.map(SCORE).to_numpy(float)
level_true = np.digitize(y, [2.5, 3.5])  # 0 Low, 1 Medium, 2 High
project = table.project.to_numpy()
types = pd.get_dummies(table.type, prefix="type")
projects = sorted(set(project))
test_project = np.random.default_rng(SEED).choice(projects)
dev, test = project != test_project, project == test_project
print(f"rows {len(table)} (dropped {n_all - len(table)} without a usable priority)")
print(f"test project (drawn at random): {test_project}; development {dev.sum()}, test {test.sum()}")


def matrices(train, other, with_phase1=True):
    """Features; the TF-IDF vocabulary comes from the training rows only."""
    cols = BASE + (PHASE1 if with_phase1 else [])
    dense = np.hstack([table[cols].to_numpy(float), types.to_numpy(float)])
    tf = TfidfVectorizer(max_features=3000, min_df=5, ngram_range=(1, 2),
                         sublinear_tf=True, stop_words="english").fit(table.text[train])
    out = [np.hstack([dense[m], tf.transform(table.text[m]).toarray()]).astype(np.float32)
           for m in (train, other)]
    names = cols + list(types.columns) + ["word: " + w for w in tf.get_feature_names_out()]
    return out[0], out[1], names


def make(name):
    return {"Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=10,
                                                   max_features="sqrt", n_jobs=-1, random_state=SEED),
            "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, learning_rate=0.05,
                                                           max_depth=3, subsample=0.8,
                                                           max_features="sqrt", random_state=SEED),
            "LightGBM": LGBMRegressor(n_estimators=300, learning_rate=0.02, num_leaves=15,
                                      min_child_samples=100, colsample_bytree=0.5,
                                      random_state=SEED, verbose=-1)}[name]


def level_cuts(train, pred_train):
    """Cut-offs that give training predictions the same level shares as training labels."""
    shares = [np.mean(level_true[train] == 0), np.mean(level_true[train] <= 1)]
    return np.quantile(pred_train, shares)


def evaluate(mask, pred, level_pred):
    truth, lv = y[mask], level_true[mask]
    constant = np.ptp(pred) == 0
    return {"Spearman": np.nan if constant else spearmanr(truth, pred).statistic,
            "R2": r2_score(truth, pred), "MAE": mean_absolute_error(truth, pred),
            "NDCG@10": np.nan if constant else ndcg_score([truth], [pred], k=10),
            "level_accuracy": np.mean(lv == level_pred),
            "balanced_accuracy": balanced_accuracy_score(lv, level_pred),
            "macro_F1": f1_score(lv, level_pred, average="macro")}


# choose the model on held-out DEVELOPMENT projects
cv = {name: [] for name in ("Random Forest", "Gradient Boosting", "LightGBM")}
for a, b in GroupKFold(4).split(table[dev], y[dev], project[dev]):
    idx = np.flatnonzero(dev)
    tr_m, va_m = np.zeros(len(table), bool), np.zeros(len(table), bool)
    tr_m[idx[a]], va_m[idx[b]] = True, True
    Xa, Xb, _ = matrices(tr_m, va_m)
    for name in cv:
        cv[name].append(spearmanr(y[va_m], make(name).fit(Xa, y[tr_m]).predict(Xb)).statistic)
for name, v in cv.items():
    print(f"DEVELOPMENT {name:18s} mean Spearman {np.mean(v):.3f}", flush=True)
best = max(cv, key=lambda k: np.mean(cv[k]))
pd.DataFrame([{"model": k, "mean_spearman": np.mean(v), **{f"fold{i+1}": x for i, x in enumerate(v)}} for k, v in cv.items()]).to_csv("phase2_model_selection.csv", index=False)


def run(train, held):
    """Predictions for the held-out rows: the model, its ablation and two baselines."""
    out, fitted = {}, None
    for label, flag in ((best, True), (best + " without Phase 1 outputs", False)):
        Xa, Xb, names = matrices(train, held, flag)
        m = make(best).fit(Xa, y[train])
        pred = m.predict(Xb)
        out[label] = (pred, np.digitize(pred, level_cuts(train, m.predict(Xa))))
        if flag:
            fitted = (m, Xb, names)
    out["baseline: always Major"] = (np.full(held.sum(), 3.0), np.ones(held.sum(), int))
    kind = pd.Series(y[train]).groupby(table.type[train].to_numpy()).mean()
    guess = table.type[held].map(kind).fillna(y[train].mean()).to_numpy()
    out["baseline: average of the issue type"] = (guess, np.ones(held.sum(), int))
    return out, fitted


rows, loo = [], {}
main_out, (model, Xtest, names) = run(dev, test)
for label, (pred, lv) in main_out.items():
    rows.append({"setting": f"test {test_project}", "method": label, **evaluate(test, pred, lv)})
for held_project in projects:
    held = project == held_project
    out = main_out if held_project == test_project else run(~held, held)[0]
    for label, (pred, lv) in out.items():
        loo.setdefault(label, []).append({"project": held_project, **evaluate(held, pred, lv)})
    print(f"left out {held_project}: done", flush=True)
for label, per in loo.items():
    mean = pd.DataFrame(per).drop(columns="project").mean().to_dict()
    rows.append({"setting": "leave one project out (average of 5)", "method": label, **mean})
res = pd.DataFrame(rows)
res.to_csv("phase2_jira_metrics.csv", index=False)
print(res.to_string(index=False))
print("per project, chosen model:")
print(pd.DataFrame(loo[best]).to_string(index=False))

# explanations for the test project
pred, lv = main_out[best]
pick = np.arange(len(pred))
if best == "Random Forest":
    # path-dependent TreeSHAP is numerically unstable on very deep trees, so use the
    # interventional form with 100 development rows as background
    Xdev = matrices(dev, test)[0]
    background = Xdev[np.random.default_rng(SEED).choice(len(Xdev), 100, replace=False)]
    explainer = shap.TreeExplainer(model, data=background, feature_perturbation="interventional")
else:
    explainer = shap.TreeExplainer(model)
sv = explainer.shap_values(Xtest)
gap = np.abs(np.ravel(explainer.expected_value)[0] + sv.sum(axis=1) - pred).max()
print(f"chosen model: {best}; SHAP on {len(pick)} test rows, additivity gap {gap:.2e}")
assert gap < 1e-4, "SHAP values do not add up to the model output"
imp = pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(sv).mean(axis=0)})
imp = imp.sort_values("mean_abs_shap", ascending=False).head(25)
imp.to_csv("phase2_jira_top_features.csv", index=False)
print(imp.head(10).to_string(index=False))

reasons = [""] * len(pred)
for row, i in enumerate(pick):
    top = np.argsort(-np.abs(sv[row]))[:3]
    reasons[i] = "; ".join(f"{names[j]} ({'raises' if sv[row, j] > 0 else 'lowers'})" for j in top)
t = table[test]
out = pd.DataFrame({"key": t.key.to_numpy(), "project": t.project.to_numpy(),
                    "priority_score": pred.round(3),
                    "predicted_level": np.array(["Low", "Medium", "High"])[lv],
                    "jira_priority": t.jira_priority_at_cutoff.to_numpy(),
                    "change_probability": t.change_probability.round(4).to_numpy(),
                    "change_type_forecast": t.change_type_forecast.to_numpy(),
                    "top_reasons": reasons})
out = out.sort_values("priority_score", ascending=False, kind="stable")
out.insert(0, "rank", range(1, len(out) + 1))
out.to_csv("phase2_jira_ranking.csv", index=False, encoding="utf-8-sig")