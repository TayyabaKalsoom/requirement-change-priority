"""Cross-validate Phase 1, rerun unseen OFBiz, and tune Phase 2.

Usage:  python tune_phase2_cv_phase1.py <run folder> <ofbiz folder> <improve_change_model.py> <output folder>
<run folder> holds build_dataset.py, jira/, train.csv, validation.csv, test.csv.

Phase 1 CV : time-ordered folds inside each project (6 blocks; test blocks 3 to 6, "folds 2-5").
             Training rows must have a closed label window; settings are chosen on the latest
             quarter of the training rows, never on the test block.
Phase 2    : nested leave-one-project-out. Settings for a held-out project are chosen using
             the other four projects only.
"""
import importlib.util, pickle, re, sys, time, warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from scipy.sparse import csr_matrix, hstack
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score as ap, roc_auc_score

warnings.filterwarnings("ignore")
run, ofb, script, W = (Path(a).resolve() for a in sys.argv[1:5])
W.mkdir(parents=True, exist_ok=True)
sys.argv = ["x", str(run)]
spec = importlib.util.spec_from_file_location("icm", script)
icm = importlib.util.module_from_spec(spec); spec.loader.exec_module(icm)
icm.TRIALS = 40
SEED = 42
t = icm.load_standard_table()
PROJECTS = sorted(t.project.unique())


def clean(d, extra_names=()):
    names = "|".join(re.escape(str(n)) for n in list(PROJECTS) + list(extra_names))
    return d.text.str.replace(rf"\b(?:apache|{names})\b", " ", flags=re.I, regex=True)


def vectorizer(texts):
    return TfidfVectorizer(max_features=5000, min_df=5, ngram_range=(1, 2), sublinear_tf=True,
                           stop_words="english").fit(texts)


def matrix(d, texts, tf, num):
    return hstack([csr_matrix(d[num].to_numpy(float)), tf.transform(texts)]).tocsr().astype(np.float32)


def search(Xtr, ytr, Xva, yva):
    best = None
    for s in icm.settings():
        m = LGBMClassifier(n_estimators=1500, subsample_freq=1, random_state=SEED, verbose=-1, **s)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="average_precision",
              callbacks=[early_stopping(100, first_metric_only=True, verbose=False)])
        v = ap(yva, m.predict_proba(Xva)[:, 1])
        if best is None or v > best[0]:
            best = (v, m, s)
    return best


TARGETS = ((1, "any change", True), (2, "frequent change", False))   # True = new inputs


# ------------------------------------------------------------------ Phase 1 cross-validation
def phase1_cv():
    out = W / "phase1_cv.csv"
    if out.exists():
        return
    d = t.sort_values(["project", "cut", "key"]).reset_index(drop=True)
    d["block"] = d.groupby("project").cumcount() * 6 // d.groupby("project").key.transform("size")

    def closed_before(rows, test):
        start = d[test].groupby("project").cut.min()
        return rows & (d.end <= d.project.map(start))

    rows = []
    for k, target, new in TARGETS:
        x = d.copy()
        x["project_past_rate"], x["project_past_count"] = icm.past_rate(x, "edits_after_cutoff", k)
        y = (x.edits_after_cutoff >= k).astype(int).to_numpy()
        num = icm.BASE + (icm.EXTRA if new else [])
        for fold, block in enumerate(range(2, 6), start=2):
            te = d.block == block
            pool = closed_before(d.block < block, te)
            pos = d[pool].groupby("project").cumcount(); size = d[pool].groupby("project").key.transform("size")
            va = pool.copy(); va[pool] = (pos >= (size * 0.75).astype(int)).to_numpy()
            tr = closed_before(pool & ~va, va)
            tf = vectorizer(clean(x[tr]))
            Xtr, Xva, Xte = (matrix(x[m], clean(x[m]), tf, num) for m in (tr, va, te))
            v, model, _ = search(Xtr, y[tr], Xva, y[va])
            p, yte = model.predict_proba(Xte)[:, 1], y[te]
            before = x.edits_before_cutoff.to_numpy(float)[te]
            order = np.argsort(-p, kind="stable")
            rows.append(dict(target=target, fold=fold, train_rows=int(tr.sum()), train_changed=int(y[tr].sum()),
                             test_rows=int(te.sum()), test_changed=int(yte.sum()), share_changed=yte.mean(),
                             PR_AUC=ap(yte, p), lift=ap(yte, p) / yte.mean(), ROC_AUC=roc_auc_score(yte, p),
                             share_found_top10=yte[order[:int(0.10 * len(p))]].sum() / yte.sum(),
                             baseline_PR_AUC=ap(yte, before), baseline_ROC_AUC=roc_auc_score(yte, before)))
            pd.DataFrame(rows).to_csv(W / "phase1_cv_partial.csv", index=False)
            print("CV", target, "fold", fold, round(rows[-1]["PR_AUC"], 4), round(rows[-1]["ROC_AUC"], 3), flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)


# ------------------------------------------------------------------ delivered Phase 1 models
def delivered_models():
    """Models chosen as in the final run, plus out-of-fold change probabilities for Phase 2."""
    cache = W / "delivered.pkl"
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    is_tr = ((t.split == "train") & t.closed).to_numpy()
    is_va = ((t.split == "validation") & t.closed).to_numpy()
    tf = vectorizer(clean(t[is_tr]))
    fold = np.random.default_rng(SEED).integers(0, 5, len(t))
    res = dict(tf=tf, models={}, oof={})
    for k, target, _ in TARGETS:
        d = t.copy()
        d["project_past_rate"], d["project_past_count"] = icm.past_rate(d, "edits_after_cutoff", k)
        y = (d.edits_after_cutoff >= k).astype(int).to_numpy()
        for new in (False, True):
            num = icm.BASE + (icm.EXTRA if new else [])
            v, model, s = search(matrix(d[is_tr], clean(d[is_tr]), tf, num), y[is_tr],
                                 matrix(d[is_va], clean(d[is_va]), tf, num), y[is_va])
            res["models"][(k, new)] = (model, s, num, v)
            print("delivered model", target, "new inputs" if new else "old inputs", "val", round(v, 4), flush=True)
        model, s, num, _ = res["models"][(k, True)]
        prob = np.zeros(len(t))
        for f in range(5):
            tr_f, held = is_tr & (fold != f), fold == f
            vf = vectorizer(clean(d[tr_f]))
            m = LGBMClassifier(n_estimators=model.best_iteration_, subsample_freq=1, random_state=SEED,
                               verbose=-1, **s).fit(matrix(d[tr_f], clean(d[tr_f]), vf, num), y[tr_f])
            prob[held] = m.predict_proba(matrix(d[held], clean(d[held]), vf, num))[:, 1]
        res["oof"][k] = prob
    pickle.dump(res, open(cache, "wb"))
    return res


def ofbiz_table():
    icm.folder = ofb
    o = icm.load_standard_table()
    icm.folder = run
    return o


def ofbiz_phase1(res, o):
    rows, prob = [], {}
    for k, target, new_delivered in TARGETS:
        d = o.copy()
        d["project_past_rate"], d["project_past_count"] = icm.past_rate(d, "edits_after_cutoff", k)
        y = (d.edits_after_cutoff >= k).astype(int).to_numpy()
        for new in (False, True):
            model, _, num, _ = res["models"][(k, new)]
            p = model.predict_proba(matrix(d, clean(d, ["OFBIZ"]), res["tf"], num))[:, 1]
            rows.append(dict(target=target, inputs="new" if new else "old", delivered=new == new_delivered,
                             rows=len(d), changed=int(y.sum()), PR_AUC=ap(y, p), ROC_AUC=roc_auc_score(y, p),
                             share_found_top10=y[np.argsort(-p, kind="stable")[:len(p) // 10]].sum() / y.sum()))
        prob[k] = p   # "with new inputs", the same choice the Phase 2 training column uses
    pd.DataFrame(rows).to_csv(W / "ofbiz_phase1.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False), flush=True)
    return prob


# ------------------------------------------------------------------ Phase 2
CONFIGS = [dict(min_samples_leaf=leaf, max_features=mf) for leaf in (5, 10, 30, 100) for mf in ("sqrt", 200)]
DEFAULT = dict(min_samples_leaf=10, max_features="sqrt")
NUMS = ["word_count", "edits_before_cutoff", "comments_before_cutoff", "links_before_cutoff",
        "dependents_before_cutoff", "any_probability", "frequent_probability"]


def phase2(res, o, ofb_prob):
    d = t.copy()
    d["any_probability"], d["frequent_probability"] = res["oof"][1], res["oof"][2]
    o = o.copy()
    o["any_probability"], o["frequent_probability"] = ofb_prob[1], ofb_prob[2]
    types = sorted(d.type.unique())

    def dense(x):
        return np.hstack([x[NUMS].to_numpy(float), np.column_stack([(x.type == k).to_numpy(float) for k in types])])

    D, Do = dense(d), dense(o)
    y = d.jira_priority_at_cutoff.map(icm.PRIORITY).to_numpy(float)
    yo = o.jira_priority_at_cutoff.map(icm.PRIORITY).to_numpy(float)
    known = ~np.isnan(y)
    proj = d.project.to_numpy()
    cache_file = W / "phase2_fits.pkl"
    cache = pickle.load(open(cache_file, "rb")) if cache_file.exists() else {}

    def fit(cfg, excluded, trees):
        """Train on every project not in `excluded`; return scores for all rows, OFBiz rows and level cuts."""
        key = (cfg["min_samples_leaf"], str(cfg["max_features"]), tuple(sorted(excluded)), trees)
        if key not in cache:
            start = time.time()
            tr = known & ~np.isin(proj, list(excluded))
            v = TfidfVectorizer(max_features=3000, min_df=5, ngram_range=(1, 2), sublinear_tf=True,
                                stop_words="english").fit(d.text[tr])
            X = lambda dn, tx: np.hstack([dn, v.transform(tx).toarray()]).astype(np.float32)
            Xtr = X(D[tr], d.text[tr])
            m = RandomForestRegressor(n_estimators=trees, n_jobs=-1, random_state=SEED, **cfg).fit(Xtr, y[tr])
            lv = np.digitize(y[tr], [2.5, 3.5])
            cuts = np.quantile(m.predict(Xtr), [np.mean(lv == 0), np.mean(lv <= 1)])
            del Xtr
            score = np.full(len(d), np.nan)
            held = np.isin(proj, list(excluded))
            if held.any():
                score[held] = m.predict(X(D[held], d.text[held]))
            score_o = m.predict(X(Do, o.text)) if not excluded else None
            cache[key] = (score, score_o, cuts)
            pickle.dump(cache, open(cache_file, "wb"))
            print("fit", key, round(time.time() - start), "s", flush=True)
        return cache[key]

    def rho(score, truth, mask):
        return spearmanr(truth[mask], score[mask]).statistic

    # inner search: one model per pair of held-out projects serves both nested folds
    inner = []
    for n, cfg in enumerate(CONFIGS):
        for a, b in combinations(PROJECTS, 2):
            score = fit(cfg, {a, b}, 60)[0]
            for outer, held in ((a, b), (b, a)):
                inner.append(dict(config=n, outer=outer, inner=held, Spearman=rho(score, y, known & (proj == held))))
        pd.DataFrame(inner).to_csv(W / "phase2_inner.csv", index=False)
    inner = pd.DataFrame(inner)
    table = inner.groupby(["outer", "config"]).Spearman.mean()
    chosen = {p: CONFIGS[int(table[p].idxmax())] for p in PROJECTS}
    overall = CONFIGS[int(inner.groupby("config").Spearman.mean().idxmax())]
    pd.DataFrame([dict(config=n, **c, mean_inner_Spearman=inner[inner.config == n].Spearman.mean())
                  for n, c in enumerate(CONFIGS)]).to_csv(W / "phase2_search.csv", index=False)

    def metrics(truth, score, level, mask):
        tl = np.digitize(truth[mask], [2.5, 3.5])
        return dict(rows=int(mask.sum()), Spearman=rho(score, truth, mask), MAE=np.abs(truth[mask] - score[mask]).mean(),
                    level_accuracy=np.mean(level[mask] == tl), always_medium_accuracy=np.mean(tl == 1),
                    always_major_MAE=np.abs(truth[mask] - 3).mean())

    rows = []
    for name, pick in (("default", {p: DEFAULT for p in PROJECTS}), ("tuned", chosen)):
        score, level = np.full(len(d), np.nan), np.full(len(d), -1)
        for p in PROJECTS:
            s, _, cuts = fit(pick[p], {p}, 200)
            m = proj == p
            score[m], level[m] = s[m], np.digitize(s[m], cuts)
            rows.append(dict(model=name, scope=p, **pick[p], **metrics(y, score, level, m & known)))
        per = pd.DataFrame(rows).query("model == @name and scope in @PROJECTS")
        rows.append(dict(model=name, scope="average of 5 projects",
                         **per[["rows", "Spearman", "MAE", "level_accuracy", "always_medium_accuracy",
                                "always_major_MAE"]].mean().to_dict()))
        rows.append(dict(model=name, scope="test split (pooled)",
                         **metrics(y, score, level, known & (d.split == "test").to_numpy())))
        pd.DataFrame(rows).to_csv(W / "phase2_results.csv", index=False)
    for name, cfg in (("default", DEFAULT), ("tuned", overall)):
        _, so, cuts = fit(cfg, set(), 200)
        rows.append(dict(model=name, scope="unseen OFBiz", **cfg,
                         **metrics(yo, so, np.digitize(so, cuts), ~np.isnan(yo))))
    pd.DataFrame(rows).to_csv(W / "phase2_results.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    phase1_cv()
    res = delivered_models()
    o = ofbiz_table()
    phase2(res, o, ofbiz_phase1(res, o))
    print("ALL DONE", flush=True)
