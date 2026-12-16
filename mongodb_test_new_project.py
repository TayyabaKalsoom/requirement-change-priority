"""Test the framework on a NEW project it has never seen, and explain every forecast.

The models are trained only on the five projects. Nothing from the new project is used for training.
For each new requirement the script gives:
  - the forecast: No change / Non-Frequently Changed / Frequently Changed (Phase 1)
  - the priority level: Low / Medium / High (Phase 2)
  - why it is forecast to change, and why it gets this priority (SHAP)
and it scores the forecasts against what really happened.

Usage (put this file and improve_change_model.py in the same folder):
  python test_new_project.py <five-project folder> <new project folder> [--trials 40] [--explain 100]

  five-project folder = the folder with build_dataset.py, jira/ and train.csv, validation.csv, test.csv
  new project folder  = the folder download_jira.py wrote (issues.csv, changes.csv, comments.csv)

Needs: pip install lightgbm scikit-learn scipy pandas shap
"""
import argparse, re, subprocess, sys, tempfile, warnings
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ap_ = argparse.ArgumentParser()
ap_.add_argument("five_folder")
ap_.add_argument("new_folder")
ap_.add_argument("--trials", type=int, default=40, help="random settings tried per model (the paper used 40)")
ap_.add_argument("--explain", type=int, default=100, help="how many requirements get priority reasons")
ap_.add_argument("--boot", type=int, default=1000, help="bootstrap samples for the intervals")
ap_.add_argument("--out", default="new_project_results")
args = ap_.parse_args()
args.five_folder = str(Path(args.five_folder).resolve())  # absolute paths, because build_dataset.py runs in a temporary folder
args.new_folder = str(Path(args.new_folder).resolve())

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.argv = [sys.argv[0], args.five_folder]          # improve_change_model.py reads its folder from argv
import improve_change_model as icm                  # the final Phase 1 / Phase 2 code
from lightgbm import LGBMClassifier, early_stopping
from scipy.sparse import csr_matrix, hstack
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score as ap, precision_recall_curve, roc_auc_score

icm.TRIALS = args.trials
bd, SEED = icm.bd, icm.SEED
out = Path(args.out); out.mkdir(exist_ok=True)

# Edit this if your project names its priorities differently (the first word is used: "Major - P3" -> Major).
PRIORITY = dict(icm.PRIORITY)          # Trivial 1, Minor 2, Major 3, Critical 4, Blocker 5
PRIORITY.update({})                    # e.g. {"Normal": 3}


def pmap(s):
    m = re.match(r"\s*([A-Za-z]+)", str(s))
    return PRIORITY.get(m.group(1).capitalize(), np.nan) if m else np.nan


# ------------------------------------------------------------------ tables
def enrich(t, jdir):
    """Add the summary and the writing-quality inputs, computed from the raw Jira files."""
    changes = defaultdict(list)
    for c in bd.read(jdir, "changes"):
        c["t"] = bd.when(c["date"]); changes[c["key"]].append(c)
    wanted, extra = set(t.key), {}
    for i in bd.read(jdir, "issues"):
        if i["key"] in wanted:
            ch = sorted(changes[i["key"]], key=lambda c: c["t"])
            s, d = bd.text_at(i, ch, bd.when(i["created"]) + timedelta(days=7))
            extra[i["key"]] = dict(summary=s, **icm.text_quality(s, d, bd.clean(s + "\n" + d)))
    t = t.join(pd.DataFrame.from_dict(extra, orient="index"), on="key")
    t["cut"] = pd.to_datetime(t.cutoff); t["end"] = t.cut + pd.Timedelta(days=icm.WINDOW)
    return t


print("1. building the new project's table with build_dataset.py ...", flush=True)
work = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(Path(args.five_folder) / "build_dataset.py"), str(args.new_folder)],
               cwd=work, check=True, stdout=subprocess.DEVNULL)
N = enrich(pd.read_csv(work / "training_table.csv", encoding="utf-8-sig"), Path(args.new_folder))
F = icm.load_standard_table()
N["closed"] = True
NAME = ", ".join(sorted(N.project.unique()))
print(f"   five projects: {len(F)} requirements; new project {NAME}: {len(N)} requirements", flush=True)
if len(N) < 200:
    print("   WARNING: fewer than 200 requirements; the intervals will be very wide.")

names = "|".join(re.escape(str(n)) for n in list(F.project.unique()) + list(N.project.unique()))
strip = lambda s: s.str.replace(rf"\b(?:apache|{names})\b", " ", flags=re.I, regex=True)
F["clean"], N["clean"] = strip(F.text), strip(N.text)
is_tr = ((F.split == "train") & F.closed).to_numpy()
is_va = ((F.split == "validation") & F.closed).to_numpy()
fold = np.random.default_rng(SEED).integers(0, 5, len(F))
tfidf = lambda texts: TfidfVectorizer(max_features=5000, min_df=5, ngram_range=(1, 2), sublinear_tf=True,
                                      stop_words="english").fit(texts)


def X(d, v, num, mask=None):
    mask = np.ones(len(d), bool) if mask is None else mask
    return hstack([csr_matrix(d.loc[mask, num].to_numpy(float)), v.transform(d.clean[mask])]).tocsr().astype(np.float32)


def fmt(name, value):
    return f"{name}={value:g}" if not name.startswith("word: ") else name


# ------------------------------------------------------------------ Phase 1
def phase1(k, short, use_new):
    d5, dn = F.copy(), N.copy()
    for d in (d5, dn):
        d["project_past_rate"], d["project_past_count"] = icm.past_rate(d, "edits_after_cutoff", k)
    y5, yn = [(d.edits_after_cutoff >= k).astype(int).to_numpy() for d in (d5, dn)]
    num = icm.BASE + (icm.EXTRA if use_new else [])
    v = tfidf(d5.clean[is_tr])
    Xtr, Xva, Xn = X(d5, v, num, is_tr), X(d5, v, num, is_va), X(dn, v, num)
    best = None
    for n, s in enumerate(icm.settings(), 1):
        m = LGBMClassifier(n_estimators=1500, subsample_freq=1, random_state=SEED, verbose=-1, **s)
        m.fit(Xtr, y5[is_tr], eval_set=[(Xva, y5[is_va])], eval_metric="average_precision",
              callbacks=[early_stopping(100, first_metric_only=True, verbose=False)])
        sc = ap(y5[is_va], m.predict_proba(Xva)[:, 1])
        if best is None or sc > best[0]:
            best = (sc, m, s)
        print(f"   {short}: setting {n}/{args.trials} validation PR-AUC {sc:.4f}", end="\r", flush=True)
    print()
    pr, rc, th = precision_recall_curve(y5[is_va], best[1].predict_proba(Xva)[:, 1])
    tau = th[np.argmax(2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12))]
    p = best[1].predict_proba(Xn)[:, 1]
    # out-of-fold probabilities for the five projects (Phase 2 is trained on these), as in the paper
    oof = np.zeros(len(d5))
    for f in range(5):
        tr_f, held = is_tr & (fold != f), fold == f
        vf = tfidf(d5.clean[tr_f])
        mf = LGBMClassifier(n_estimators=best[1].best_iteration_, subsample_freq=1, random_state=SEED,
                            verbose=-1, **best[2]).fit(X(d5, vf, num, tr_f), y5[tr_f])
        oof[held] = mf.predict_proba(X(d5, vf, num, held))[:, 1]
    # reasons: the three inputs that moved each forecast most
    sv = best[1].predict(Xn, pred_contrib=True)
    sv = (sv.toarray() if hasattr(sv, "toarray") else sv)[:, :-1]
    feats = num + ["word: " + w for w in v.get_feature_names_out()]
    why = []
    for r, row in enumerate(sv):
        parts = []
        for j in np.argsort(-np.abs(row))[:3]:
            if row[j] != 0:
                val = Xn[r, j] if j < len(num) else 0
                parts.append(f"{fmt(feats[j], val)} ({'raises' if row[j] > 0 else 'lowers'})")
        why.append("; ".join(parts))
    return dict(y=yn, p=p, tau=tau, oof=oof, why=why, val=best[0])


print("2. Phase 1: training on the five projects (any change, then frequent change) ...", flush=True)
any_ = phase1(1, "any", True)                     # any change: with the further inputs
freq = phase1(2, "frequent", False)               # frequent change: without them, as in the paper


def boot(fn, *arrs, n=args.boot):
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(arrs[0]), len(arrs[0]))
        try:
            vals.append(fn(*[a[i] for a in arrs]))
        except ValueError:
            pass
    return np.percentile(vals, [2.5, 97.5])


def top(y, p, q):
    return y[np.argsort(-p, kind="stable")[:int(q * len(p))]].sum() / max(y.sum(), 1)


rows = []
for name, r in (("any change", any_), ("frequent change", freq)):
    y, p = r["y"], r["p"]
    if y.sum() < 5 or y.sum() == len(y):
        print(f"   {name}: too few positives to score"); continue
    hit = p >= r["tau"]
    ci = lambda fn: boot(fn, y, p)
    a1, a2, a3 = ci(ap), ci(roc_auc_score), ci(lambda y_, p_: top(y_, p_, 0.2))
    rows.append(dict(target=name, rows=len(y), positives=int(y.sum()), base_rate=y.mean(),
                     PR_AUC=ap(y, p), PR_AUC_low=a1[0], PR_AUC_high=a1[1], lift=ap(y, p) / y.mean(),
                     ROC_AUC=roc_auc_score(y, p), ROC_low=a2[0], ROC_high=a2[1],
                     share_found_top10pct=top(y, p, 0.1), share_found_top20pct=top(y, p, 0.2),
                     top20_low=a3[0], top20_high=a3[1], flagged=int(hit.sum()),
                     precision_at_threshold=y[hit].mean() if hit.any() else 0, recall_at_threshold=y[hit].sum() / y.sum()))
metrics = pd.DataFrame(rows)

# ------------------------------------------------------------------ Phase 2
print("3. Phase 2: priority (trained on the five projects' known priorities) ...", flush=True)
F["any_probability"], F["frequent_probability"] = any_["oof"], freq["oof"]
N["any_probability"], N["frequent_probability"] = any_["p"], freq["p"]
yP = F.jira_priority_at_cutoff.map(pmap).to_numpy(float)
yN = N.jira_priority_at_cutoff.map(pmap).to_numpy(float)
unmapped = N.loc[np.isnan(yN) & N.jira_priority_at_cutoff.notna(), "jira_priority_at_cutoff"].value_counts()
if len(unmapped):
    print("   priority names not understood (edit PRIORITY at the top of this file):", unmapped.to_dict())
known = ~np.isnan(yP)
cols = ["word_count", "edits_before_cutoff", "comments_before_cutoff", "links_before_cutoff",
        "dependents_before_cutoff", "any_probability", "frequent_probability"]
type_cols = sorted(pd.get_dummies(F.type, prefix="type").columns)
dense = lambda d: np.hstack([d[cols].to_numpy(float),
                             pd.get_dummies(d.type, prefix="type").reindex(columns=type_cols, fill_value=0).to_numpy(float)])
v2 = TfidfVectorizer(max_features=3000, min_df=5, ngram_range=(1, 2), sublinear_tf=True,
                     stop_words="english").fit(F.text[known])
X2 = lambda d: np.hstack([dense(d), v2.transform(d.text).toarray()]).astype(np.float32)
rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=10, max_features="sqrt", n_jobs=-1,
                           random_state=SEED).fit(X2(F[known]), yP[known])
tl = np.digitize(yP[known], [2.5, 3.5])
cuts = np.quantile(rf.predict(X2(F[known])), [np.mean(tl == 0), np.mean(tl <= 1)])
XN = X2(N)
score = rf.predict(XN)
level = np.digitize(score, cuts)
ok = ~np.isnan(yN)
pr_row = None
if ok.sum() >= 30:
    t_, s_ = yN[ok], score[ok]
    rho = lambda a, b: spearmanr(a, b).statistic
    mae_gain = lambda a, b: np.abs(a - 3).mean() - np.abs(a - b).mean()
    c1, c2 = boot(rho, t_, s_), boot(mae_gain, t_, s_)
    pr_row = dict(rows=int(ok.sum()), Spearman=rho(t_, s_), Spearman_low=c1[0], Spearman_high=c1[1],
                  MAE=np.abs(t_ - s_).mean(), always_Major_MAE=np.abs(t_ - 3).mean(),
                  MAE_gain_over_always_Major=mae_gain(t_, s_), gain_low=c2[0], gain_high=c2[1],
                  level_accuracy=np.mean(np.digitize(t_, [2.5, 3.5]) == level[ok]),
                  always_Medium_accuracy=np.mean(np.digitize(t_, [2.5, 3.5]) == 1))
    pd.DataFrame([pr_row]).to_csv(out / "priority_metrics.csv", index=False)
else:
    print("   fewer than 30 requirements with a readable priority: priority not scored")

# ------------------------------------------------------------------ one table of answers
LEVELS = icm.LEVELS
N["forecast_change"] = np.where(any_["p"] < any_["tau"], icm.LABELS[0],
                                np.where(freq["p"] >= freq["tau"], icm.LABELS[2], icm.LABELS[1]))
N["actual_change"] = icm.change_label(N.edits_after_cutoff.to_numpy())
N["rank_any"] = pd.Series(-any_["p"]).rank(method="first").astype(int)
N["change_probability"], N["frequent_probability"] = any_["p"].round(3), freq["p"].round(3)
N["priority_score"], N["predicted_priority"] = score.round(3), LEVELS[level]
N["actual_jira_priority"] = N.jira_priority_at_cutoff
N["why_change"], N["why_frequent"] = any_["why"], freq["why"]
N["why_priority"] = ""

print("4. explaining priority with SHAP ...", flush=True)
try:
    import shap
    order = np.lexsort((N.rank_any.to_numpy(), (N.forecast_change != icm.LABELS[2]).to_numpy()))
    pick = order[:args.explain]                      # frequent-change forecasts first, then the highest ranked
    sv = shap.TreeExplainer(rf).shap_values(XN[pick], check_additivity=False)
    feats = cols + type_cols + ["word: " + w for w in v2.get_feature_names_out()]
    for r, i in enumerate(pick):
        parts = []
        for j in np.argsort(-np.abs(sv[r]))[:3]:
            if sv[r][j] != 0:
                parts.append(f"{fmt(feats[j], XN[i, j])} ({'raises' if sv[r][j] > 0 else 'lowers'} priority)")
        N.iloc[i, N.columns.get_loc("why_priority")] = "; ".join(parts)
except ImportError:
    print("   shap is not installed (pip install shap): priority reasons skipped")

order_cols = ["project", "key", "summary", "actual_change", "forecast_change", "change_probability",
              "frequent_probability", "rank_any", "predicted_priority", "priority_score", "actual_jira_priority",
              "why_change", "why_frequent", "why_priority"]
res = N[order_cols].sort_values("rank_any")
res.to_csv(out / "new_project_requirements.csv", index=False, encoding="utf-8-sig")
metrics.to_csv(out / "change_metrics.csv", index=False)
# a sheet for one developer to judge the reasons (yes / no), as the explanation check
sample = res[res.why_priority != ""].sample(min(30, (res.why_priority != "").sum()), random_state=SEED)
sample = sample[["key", "summary", "forecast_change", "predicted_priority", "why_change", "why_priority"]].assign(
    reasons_make_sense_yes_or_no="", comment="")
sample.to_csv(out / "expert_check_sample.csv", index=False, encoding="utf-8-sig")

print("\n=== RESULT: new project", NAME, "===")
print(metrics.round(3).T.to_string(header=False) if len(metrics) else "no change metrics")
if pr_row:
    print("\npriority:", {k: round(v, 3) for k, v in pr_row.items()})
print(f"\nFiles in {out}/: new_project_requirements.csv, change_metrics.csv, priority_metrics.csv, expert_check_sample.csv")
