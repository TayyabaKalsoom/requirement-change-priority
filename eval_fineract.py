"""Score Apache Fineract (never used in training) with the Phase 1 and Phase 2 models.

Usage:  python eval_fineract.py <run folder> <fineract folder> <improve_change_model.py> <output folder>
Run after tune_phase2_cv_phase1.py, which must have written delivered.pkl and phase2_search.csv there.
"""
import importlib.util, sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer

run, fin, script, W = (Path(a).resolve() for a in sys.argv[1:5])
spec = importlib.util.spec_from_file_location("tp", Path(__file__).with_name("tune_phase2_cv_phase1.py"))
tp = importlib.util.module_from_spec(spec)
sys.argv = ["x", str(run), str(fin), str(script), str(W)]
spec.loader.exec_module(tp)
icm, t = tp.icm, tp.t

res = tp.delivered_models()
icm.folder = fin
f = icm.load_standard_table()
icm.folder = run

rows, prob = [], {}
for k, target, new_delivered in tp.TARGETS:
    d = f.copy()
    d["project_past_rate"], d["project_past_count"] = icm.past_rate(d, "edits_after_cutoff", k)
    y = (d.edits_after_cutoff >= k).astype(int).to_numpy()
    before = d.edits_before_cutoff.to_numpy(float)
    for new in (False, True):
        model, _, num, _ = res["models"][(k, new)]
        p = model.predict_proba(tp.matrix(d, tp.clean(d, ["FINERACT"]), res["tf"], num))[:, 1]
        rows.append(dict(target=target, inputs="new" if new else "old", delivered=new == new_delivered,
                         rows=len(d), changed=int(y.sum()), PR_AUC=tp.ap(y, p), ROC_AUC=tp.roc_auc_score(y, p),
                         share_found_top10=y[np.argsort(-p, kind="stable")[:len(p) // 10]].sum() / y.sum(),
                         baseline_PR_AUC=tp.ap(y, before), baseline_ROC_AUC=tp.roc_auc_score(y, before)))
    prob[k] = p
pd.DataFrame(rows).to_csv(W / "fineract_phase1.csv", index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False), flush=True)

# Phase 2: train on all five projects, predict Fineract
d = t.copy()
d["any_probability"], d["frequent_probability"] = res["oof"][1], res["oof"][2]
f["any_probability"], f["frequent_probability"] = prob[1], prob[2]
types = sorted(d.type.unique())
dense = lambda x: np.hstack([x[tp.NUMS].to_numpy(float),
                             np.column_stack([(x.type == k).to_numpy(float) for k in types])])
y = d.jira_priority_at_cutoff.map(icm.PRIORITY).to_numpy(float)
yf = f.jira_priority_at_cutoff.map(icm.PRIORITY).to_numpy(float)
known, kf = ~np.isnan(y), ~np.isnan(yf)
v = TfidfVectorizer(max_features=3000, min_df=5, ngram_range=(1, 2), sublinear_tf=True,
                    stop_words="english").fit(d.text[known])
X = lambda x, m: np.hstack([dense(x[m]), v.transform(x.text[m]).toarray()]).astype(np.float32)
Xtr, Xf = X(d, known), X(f, np.ones(len(f), bool))
search = pd.read_csv(W / "phase2_search.csv")
best = tp.CONFIGS[int(search.loc[search.mean_inner_Spearman.idxmax(), "config"])]
out = []
for name, cfg in (("default", tp.DEFAULT), ("tuned", best)):
    m = RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=tp.SEED, **cfg).fit(Xtr, y[known])
    level_true = np.digitize(y[known], [2.5, 3.5])
    cuts = np.quantile(m.predict(Xtr), [np.mean(level_true == 0), np.mean(level_true <= 1)])
    s = m.predict(Xf)
    tl, pl = np.digitize(yf[kf], [2.5, 3.5]), np.digitize(s[kf], cuts)
    out.append(dict(model=name, scope="unseen Fineract", **cfg, rows=int(kf.sum()),
                    Spearman=tp.spearmanr(yf[kf], s[kf]).statistic, MAE=np.abs(yf[kf] - s[kf]).mean(),
                    level_accuracy=np.mean(tl == pl), always_medium_accuracy=np.mean(tl == 1),
                    always_major_MAE=np.abs(yf[kf] - 3).mean()))
pd.DataFrame(out).to_csv(W / "fineract_phase2.csv", index=False)
print(pd.DataFrame(out).round(4).to_string(index=False))
print("ALL DONE")
