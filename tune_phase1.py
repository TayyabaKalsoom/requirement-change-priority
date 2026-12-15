"""Phase 1, tuned: change forecast with three change types.

Usage:  python tune_phase1.py <folder with train/validation/test.csv>
Types (edits in the 365 days after day 7): 0 = No change, 1 = Non-Frequently Changed,
FREQUENT_MIN or more = Frequently Changed.
Settings and thresholds are chosen on VALIDATION only.
"""
import re, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

warnings.filterwarnings("ignore", message=".*eval_set.*")
SEED, TRIALS, FREQUENT_MIN = 42, 40, 2
NUM = ["edits_before_cutoff", "comments_before_cutoff", "field_changes_before_cutoff",
       "word_count", "links_before_cutoff", "dependents_before_cutoff"]
# the fixed settings of the original Phase 1, tried first so tuning can be compared with them
CURRENT = dict(learning_rate=0.02, num_leaves=15, min_child_samples=100, colsample_bytree=0.5,
               subsample=1.0, reg_lambda=0.0, scale_pos_weight=1.0)

folder = Path(sys.argv[1])
data = {s: pd.read_csv(folder / f"{s}.csv", encoding="utf-8-sig")
        for s in ("train", "validation", "test")}
tr = data["train"].query("label_closed_before_next_split == 1").reset_index(drop=True)
va = data["validation"].query("label_closed_before_next_split == 1").reset_index(drop=True)
te = data["test"].reset_index(drop=True)

# remove project names so the model cannot learn that one project changes more than another
names = "|".join(re.escape(str(n)) for n in tr.project.unique())
for d in (tr, va, te):
    d["text"] = d.text.fillna("").str.replace(rf"\b(?:apache|{names})\b", " ", flags=re.I, regex=True)

tfidf = TfidfVectorizer(max_features=5000, min_df=5, ngram_range=(1, 2),
                        sublinear_tf=True, stop_words="english").fit(tr.text)


def features(d):
    return hstack([csr_matrix(d[NUM].to_numpy(float)), tfidf.transform(d.text)]).tocsr().astype(np.float32)


Xtr, Xva, Xte = features(tr), features(va), features(te)


def tune(ytr, yva):
    rng = np.random.default_rng(SEED)
    best, first = (-1, None, None), None
    for n in range(TRIALS):
        s = CURRENT if n == 0 else dict(
            learning_rate=float(rng.choice([0.01, 0.02, 0.05])),
            num_leaves=int(rng.choice([7, 15, 31, 63])),
            min_child_samples=int(rng.choice([20, 50, 100, 200])),
            colsample_bytree=float(rng.choice([0.2, 0.5, 0.8])),
            subsample=float(rng.choice([0.6, 0.8, 1.0])),
            reg_lambda=float(rng.choice([0, 1, 5, 20])),
            scale_pos_weight=float(rng.choice([1, 3, 10])))
        m = LGBMClassifier(n_estimators=1500, subsample_freq=1, random_state=SEED, verbose=-1, **s)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="average_precision",
              callbacks=[early_stopping(100, first_metric_only=True, verbose=False)])
        score = average_precision_score(yva, m.predict_proba(Xva)[:, 1])
        first = score if first is None else first
        if score > best[0]:
            best = (score, m, s)
        if (n + 1) % 10 == 0:
            print(f"  {n + 1}/{TRIALS} settings tried, best validation PR-AUC {best[0]:.4f}", flush=True)
    print(f"validation PR-AUC: current settings {first:.4f}, tuned {best[0]:.4f}")
    print("best settings:", best[2])
    return best[1]


res, rows, why = {}, [], {}
feature_names = NUM + ["word: " + w for w in tfidf.get_feature_names_out()]
for label, k in (("any change", 1), ("frequent change", FREQUENT_MIN)):
    ytr, yva, yte = [(d.edits_after_cutoff >= k).astype(int).to_numpy() for d in (tr, va, te)]
    print(f"\n== {label}: positives train {ytr.sum()}, validation {yva.sum()}, test {yte.sum()}")
    if min(yva.sum(), yte.sum()) < 30:
        print("WARNING: fewer than 30 positives in validation or test; these scores are unreliable.")
    model = tune(ytr, yva)
    pr, rc, th = precision_recall_curve(yva, model.predict_proba(Xva)[:, 1])
    f1 = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12)
    tau = float(th[np.argmax(f1)])
    prob = model.predict_proba(Xte)[:, 1]
    pred = (prob >= tau).astype(int)
    res[k] = (prob, pred)
    # explainable AI: exact TreeSHAP values from LightGBM (log-odds scale, last column is the base value)
    sv = model.predict(Xte, pred_contrib=True)
    sv = (sv.toarray() if hasattr(sv, "toarray") else sv)[:, :-1]
    file = "any_change" if k == 1 else "frequent_change"
    imp = pd.DataFrame({"feature": feature_names, "mean_abs_shap": np.abs(sv).mean(axis=0)})
    imp.sort_values("mean_abs_shap", ascending=False).head(25).to_csv(f"shap_{file}.csv", index=False)
    why[k] = ["; ".join(f"{feature_names[j]} ({'raises' if row[j] > 0 else 'lowers'})"
                        for j in np.argsort(-np.abs(row))[:3] if row[j] != 0) for row in sv]
    rows.append({"target": label, "threshold": tau, "share_positive": yte.mean(),
                 "PR_AUC": average_precision_score(yte, prob), "ROC_AUC": roc_auc_score(yte, prob),
                 "precision": precision_score(yte, pred, zero_division=0),
                 "recall": recall_score(yte, pred, zero_division=0),
                 "F1": f1_score(yte, pred, zero_division=0)})

metrics = pd.DataFrame(rows)
metrics.to_csv("phase1_tuned_metrics.csv", index=False)
print("\nTEST\n" + metrics.round(4).to_string(index=False))

(p_any, any_), (p_freq, freq) = res[1], res[FREQUENT_MIN]
kinds = ["No change", "Non-Frequently Changed", "Frequently Changed"]
out = te[["project", "key"]].copy()
out["change_probability"] = p_any.round(4)
out["frequent_probability"] = p_freq.round(4)
out["forecast_type"] = np.where(any_ == 0, kinds[0], np.where(freq == 1, kinds[2], kinds[1]))
out["actual_type"] = np.select([te.edits_after_cutoff >= FREQUENT_MIN, te.edits_after_cutoff >= 1],
                               [kinds[2], kinds[1]], kinds[0])
out["why_change"] = why[1]
out["why_frequent"] = why[FREQUENT_MIN]
out.to_csv("phase1_tuned_predictions.csv", index=False, encoding="utf-8-sig")
print("\nForecast (rows) against actual (columns):")
print(pd.crosstab(out.forecast_type, out.actual_type))
