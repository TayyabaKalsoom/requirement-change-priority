"""Test ways to improve Phase 1: meaningful edits only, extra inputs, longer observation, ranking.

Usage:  python improve_change_model.py <folder with build_dataset.py and jira/>            (experiments)
        python improve_change_model.py <folder with build_dataset.py, jira/ and the
                                        train/validation/test.csv it made> --final   (complete run)
Writes improve_results.csv in the current folder. Finished variants are skipped on a re-run.

12 variants = observe 7 / 14 / 30 days  x  label (all edits / meaningful edits)  x  inputs (base / extra).
Every variant is trained and scored on the SAME requirements with the SAME train/validation/test split.
"""
import difflib, importlib.util, re, sys, warnings
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score as ap, roc_auc_score

warnings.filterwarnings("ignore")
SEED, TRIALS, WINDOW = 42, 12, 365
MIN_WORDS, MIN_SHARE = 5, 0.20   # an edit is "meaningful" if it touches >= 5 words or >= 20% of the text
DAYS = (7, 14, 30)

folder = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("bd", folder / "build_dataset.py")
bd = importlib.util.module_from_spec(spec); spec.loader.exec_module(bd)

BASE = ["edits_before_cutoff", "comments_before_cutoff", "field_changes_before_cutoff",
        "word_count", "links_before_cutoff", "dependents_before_cutoff"]
EXTRA = ["vague_words", "vague_per_100_words", "no_acceptance_wording", "reading_ease",
         "words_per_sentence", "chars_per_word", "questions", "has_code_block", "no_description",
         "project_past_rate", "project_past_count"]
VAGUE = re.compile(r"\b(should|could|may|might|maybe|perhaps|possibly|etc|some|several|various|appropriate|"
                   r"better|improve|easy|easier|simple|fast|faster|flexible|robust|tbd|todo|as needed|if possible)\b")
ACCEPT = re.compile(r"acceptance|criteria|expected (result|behaviou?r|output)|should be able to|given .+ when .+ then")


def syllables(w):
    n = len(re.findall(r"[aeiouy]+", w))
    return max(1, n - (1 if w.endswith("e") and n > 1 else 0))


def text_quality(summary, desc, text):
    words = re.findall(r"[a-z]+", text) or ["x"]
    sents = max(1, len([s for s in re.split(r"[.!?]+(?:\s|$)", text) if s.strip()]))
    vague = len(VAGUE.findall(text))
    return dict(vague_words=vague, vague_per_100_words=100 * vague / len(words),
                no_acceptance_wording=int(not ACCEPT.search(text)),
                reading_ease=206.835 - 1.015 * len(words) / sents - 84.6 * sum(map(syllables, words)) / len(words),
                words_per_sentence=len(words) / sents, chars_per_word=sum(map(len, words)) / len(words),
                questions=text.count("?"), has_code_block=int(bool(re.search(r"\{(code|noformat)", desc or ""))),
                no_description=int(not (desc or "").strip()))


def meaningful(old, new):
    a, b = old.split(), new.split()
    touched = sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in
                  difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if tag != "equal")
    return touched >= MIN_WORDS or touched >= MIN_SHARE * max(1, len(a))


def build_tables():
    j = folder / "jira"
    issues = bd.read(j, "issues")
    changes, comments = defaultdict(list), defaultdict(list)
    for c in bd.read(j, "changes"):
        c["t"] = bd.when(c["date"]); changes[c["key"]].append(c)
    for c in bd.read(j, "comments"):
        comments[c["key"]].append(bd.when(c["date"]))
    now = max([c["t"] for v in changes.values() for c in v] + [t for v in comments.values() for t in v]
              + [bd.when(i["created"]) for i in issues])
    rows, seen = {d: {} for d in DAYS}, {d: set() for d in DAYS}
    for i in issues:
        ch = sorted(changes[i["key"]], key=lambda c: c["t"])
        created = bd.when(i["created"])
        if created.year < 2000 or i.get("history_complete", "True") != "True":
            continue
        edits = []  # (time, is meaningful)
        for t in sorted({c["t"] for c in ch if c["field"] in ("summary", "description")}):
            old = bd.clean("\n".join(bd.text_at(i, ch, t - timedelta(microseconds=1))))
            new = bd.clean("\n".join(bd.text_at(i, ch, t)))
            if old != new:
                edits.append((t, meaningful(old, new)))
        for d in DAYS:
            cut = created + timedelta(days=d); end = cut + timedelta(days=WINDOW)
            if end > now:
                continue
            summary, desc = bd.text_at(i, ch, cut)
            text = bd.clean(summary + "\n" + desc)
            if len(text.split()) < 3 or (i["project"], text) in seen[d]:
                continue
            seen[d].add((i["project"], text))
            links = bd.links_at(ch, cut)
            after = [m for t, m in edits if cut < t <= end]
            rows[d][i["key"]] = dict(
                project=i["project"], key=i["key"], cut=cut, end=end, text=text, word_count=len(text.split()),
                edits_before_cutoff=sum(t <= cut for t, _ in edits),
                field_changes_before_cutoff=sum(c["t"] <= cut for c in ch),
                comments_before_cutoff=sum(t <= cut for t in comments[i["key"]]),
                links_before_cutoff=len(links),
                dependents_before_cutoff=sum(bool(re.search(r"\b(blocks|is depended upon by)\b", x)) for x in links),
                after_all=len(after), after_meaningful=sum(after), **text_quality(summary, desc, text))
    common = set.intersection(*(set(rows[d]) for d in DAYS))
    tables = {d: pd.DataFrame([rows[d][k] for k in sorted(common)]) for d in DAYS}
    # one split for all variants: by creation order inside each project, 60 / 20 / 20
    split = {}
    for _, g in tables[7].sort_values(["cut", "key"]).groupby("project"):
        a, b = int(len(g) * 0.6), int(len(g) * 0.8)
        for n, k in enumerate(g.key):
            split[k] = "train" if n < a else "validation" if n < b else "test"
    for d, t in tables.items():
        t["split"] = t.key.map(split)
        t["closed"] = True  # label window ends before the next split starts
        for _, g in t.groupby("project"):
            for name, nxt in (("train", "validation"), ("validation", "test")):
                start = g.loc[g.split == nxt, "cut"].min()
                t.loc[g.index[(g.split == name) & (g.end > start)], "closed"] = False
    edits_all = sum(tables[7].after_all); edits_big = sum(tables[7].after_meaningful)
    print(f"requirements used by every variant: {len(common)}; later edits after day 7: {edits_all}, "
          f"of which meaningful: {edits_big}", flush=True)
    return tables


def past_rate(t, col, k):
    """Share of the project's earlier requirements that changed, using only those whose window had closed."""
    rate, count = np.zeros(len(t)), np.zeros(len(t))
    for _, g in t.groupby("project"):
        closed = g.sort_values("end")
        ends = closed.end.to_numpy(); cum = np.r_[0, np.cumsum(closed[col].to_numpy() >= k)]
        n = np.searchsorted(ends, g.cut.to_numpy(), side="left")
        pos = t.index.get_indexer(g.index)
        count[pos] = n; rate[pos] = np.where(n > 0, cum[n] / np.maximum(n, 1), 0)
    return rate, count


def settings():
    yield dict(learning_rate=0.02, num_leaves=15, min_child_samples=100, colsample_bytree=0.5,
               subsample=1.0, reg_lambda=0.0, scale_pos_weight=1.0)
    rng = np.random.default_rng(SEED)
    for _ in range(TRIALS - 1):
        yield dict(learning_rate=float(rng.choice([0.01, 0.02, 0.05])), num_leaves=int(rng.choice([7, 15, 31, 63])),
                   min_child_samples=int(rng.choice([20, 50, 100, 200])),
                   colsample_bytree=float(rng.choice([0.2, 0.5, 0.8])), subsample=float(rng.choice([0.6, 0.8, 1.0])),
                   reg_lambda=float(rng.choice([0, 1, 5, 20])), scale_pos_weight=float(rng.choice([1, 3, 10])))


def main():
    out, preds = Path("improve_results.csv"), Path("improve_preds")
    preds.mkdir(exist_ok=True)
    done = pd.read_csv(out).to_dict("records") if out.exists() else []
    finished = {(r["days"], r["label"], r["inputs"], r["target"]) for r in done}
    tables = build_tables()
    for days in DAYS:
        for label, col in (("all edits", "after_all"), ("meaningful edits", "after_meaningful")):
            for inputs in ("base", "extra"):
                for k, target in ((1, "any change"), (2, "frequent change")):
                    if (days, label, inputs, target) in finished:
                        continue
                    t = tables[days].copy()
                    t["project_past_rate"], t["project_past_count"] = past_rate(t, col, k)
                    tr = t[(t.split == "train") & t.closed]; va = t[(t.split == "validation") & t.closed]
                    te = t[t.split == "test"]
                    names = "|".join(re.escape(str(n)) for n in t.project.unique())
                    clean = lambda d: d.text.str.replace(rf"\b(?:apache|{names})\b", " ", flags=re.I, regex=True)
                    tf = TfidfVectorizer(max_features=5000, min_df=5, ngram_range=(1, 2), sublinear_tf=True,
                                         stop_words="english").fit(clean(tr))
                    num = BASE + (EXTRA if inputs == "extra" else [])
                    feat = lambda d: hstack([csr_matrix(d[num].to_numpy(float)), tf.transform(clean(d))]).tocsr().astype(np.float32)
                    Xtr, Xva, Xte = feat(tr), feat(va), feat(te)
                    ytr, yva, yte = [(d[col] >= k).astype(int).to_numpy() for d in (tr, va, te)]
                    best = None
                    for s in settings():
                        m = LGBMClassifier(n_estimators=1500, subsample_freq=1, random_state=SEED, verbose=-1, **s)
                        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="average_precision",
                              callbacks=[early_stopping(100, first_metric_only=True, verbose=False)])
                        v = ap(yva, m.predict_proba(Xva)[:, 1])
                        if best is None or v > best[0]:
                            best = (v, m)
                    p = best[1].predict_proba(Xte)[:, 1]
                    np.save(preds / f"{days}_{label[0]}_{inputs}_{k}.npy", np.c_[yte, p])
                    order = np.argsort(-p, kind="stable")
                    top = {q: int(yte[order[:int(q / 100 * len(p))]].sum()) for q in (5, 10)}
                    done.append(dict(days=days, label=label, inputs=inputs, target=target,
                                     train_positives=ytr.sum(), val_positives=yva.sum(), test_rows=len(yte),
                                     test_positives=yte.sum(), base_rate=yte.mean(), validation_PR_AUC=best[0],
                                     validation_lift=best[0] / yva.mean(), PR_AUC=ap(yte, p), lift=ap(yte, p) / yte.mean(),
                                     ROC_AUC=roc_auc_score(yte, p), found_top5=top[5], found_top10=top[10],
                                     share_found_top5=top[5] / yte.sum(), share_found_top10=top[10] / yte.sum()))
                    pd.DataFrame(done).to_csv(out, index=False)
                    r = done[-1]
                    print(f"{days:2d}d {label:16s} {inputs:5s} {target:15s} val {r['validation_PR_AUC']:.4f} "
                          f"test {r['PR_AUC']:.4f} lift {r['lift']:.2f} top10 {r['share_found_top10']:.3f}", flush=True)
    print("ALL DONE", flush=True)


# ---------------------------------------------------------------- complete run (--final)
LABELS = ["No change", "Non-Frequently Changed", "Frequently Changed"]   # 0, 1, 2+ later edits
PRIORITY = {"Trivial": 1, "Minor": 2, "Major": 3, "Critical": 4, "Blocker": 5}
LEVELS = np.array(["Low", "Medium", "High"])


def change_label(edits_after):
    return np.select([edits_after >= 2, edits_after == 1], [LABELS[2], LABELS[1]], LABELS[0])


def load_standard_table():
    """The standard train/validation/test rows, plus the new inputs computed from the raw Jira files."""
    t = pd.concat([pd.read_csv(folder / f"{s}.csv", encoding="utf-8-sig") for s in ("train", "validation", "test")],
                  ignore_index=True)
    changes = defaultdict(list)
    for c in bd.read(folder / "jira", "changes"):
        c["t"] = bd.when(c["date"]); changes[c["key"]].append(c)
    wanted, extra = set(t.key), {}
    for i in bd.read(folder / "jira", "issues"):
        if i["key"] in wanted:
            ch = sorted(changes[i["key"]], key=lambda c: c["t"])
            cut = bd.when(i["created"]) + timedelta(days=7)
            summary, desc = bd.text_at(i, ch, cut)
            extra[i["key"]] = dict(summary=summary, **text_quality(summary, desc, bd.clean(summary + "\n" + desc)))
    t = t.join(pd.DataFrame.from_dict(extra, orient="index"), on="key")
    t["cut"] = pd.to_datetime(t.cutoff); t["end"] = t.cut + pd.Timedelta(days=WINDOW)
    t["closed"] = t.label_closed_before_next_split == 1
    return t


def final_run():
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import precision_recall_curve
    from scipy.stats import spearmanr
    t = load_standard_table()
    names = "|".join(re.escape(str(n)) for n in t.project.unique())
    text = t.text.str.replace(rf"\b(?:apache|{names})\b", " ", flags=re.I, regex=True)
    is_tr = ((t.split == "train") & t.closed).to_numpy()
    is_va = ((t.split == "validation") & t.closed).to_numpy()
    is_te = (t.split == "test").to_numpy()
    fit_tfidf = lambda mask: TfidfVectorizer(max_features=5000, min_df=5, ngram_range=(1, 2), sublinear_tf=True,
                                             stop_words="english").fit(text[mask])
    tf = fit_tfidf(is_tr)
    feat = lambda d, v, mask, num: hstack([csr_matrix(d.loc[mask, num].to_numpy(float)),
                                           v.transform(text[mask])]).tocsr().astype(np.float32)
    out = t.loc[is_te, ["project", "key", "summary"]].reset_index(drop=True)
    actual = t.loc[is_te, "edits_after_cutoff"].to_numpy()
    metrics, flags, oof = [], {}, {}
    fold = np.random.default_rng(SEED).integers(0, 5, len(t))
    for k, target, short in ((1, "any change", "any"), (2, "frequent change", "frequent")):
        d = t.copy()
        d["project_past_rate"], d["project_past_count"] = past_rate(d, "edits_after_cutoff", k)
        y = (d.edits_after_cutoff >= k).astype(int).to_numpy()
        for inputs in ("without new inputs", "with new inputs"):
            num = BASE + (EXTRA if inputs == "with new inputs" else [])
            Xtr, Xva, Xte = (feat(d, tf, m, num) for m in (is_tr, is_va, is_te))
            best = None
            for s in settings():
                m = LGBMClassifier(n_estimators=1500, subsample_freq=1, random_state=SEED, verbose=-1, **s)
                m.fit(Xtr, y[is_tr], eval_set=[(Xva, y[is_va])], eval_metric="average_precision",
                      callbacks=[early_stopping(100, first_metric_only=True, verbose=False)])
                v = ap(y[is_va], m.predict_proba(Xva)[:, 1])
                if best is None or v > best[0]:
                    best = (v, m, s)
            pr, rc, th = precision_recall_curve(y[is_va], best[1].predict_proba(Xva)[:, 1])
            tau = th[np.argmax(2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12))]
            p = best[1].predict_proba(Xte)[:, 1]
            hit, yte = p >= tau, y[is_te]
            order = np.argsort(-p, kind="stable")
            top5, top10 = (int(yte[order[:int(q * len(p))]].sum()) for q in (0.05, 0.10))
            metrics.append(dict(target=target, inputs=inputs, validation_PR_AUC=best[0], PR_AUC=ap(yte, p),
                                ROC_AUC=roc_auc_score(yte, p), positives=yte.sum(), flagged=hit.sum(),
                                found=yte[hit].sum(), precision=yte[hit].mean() if hit.any() else 0,
                                recall=yte[hit].sum() / yte.sum(), found_top5=top5, found_top10=top10))
            print(f"{target:16s} {inputs:20s} val {best[0]:.4f}  test {metrics[-1]['PR_AUC']:.4f}", flush=True)
            # forecasts, ranks and reasons: new inputs for "any change", old inputs for "frequent change"
            if inputs == ("with new inputs" if short == "any" else "without new inputs"):
                flags[short] = hit
                out[f"rank_{short}"] = pd.Series(-p).rank(method="first").astype(int)
                feature_names = num + ["word: " + w for w in tf.get_feature_names_out()]
                sv = best[1].predict(Xte, pred_contrib=True)
                sv = (sv.toarray() if hasattr(sv, "toarray") else sv)[:, :-1]
                pd.DataFrame({"feature": feature_names, "mean_abs_shap": np.abs(sv).mean(axis=0)}).sort_values(
                    "mean_abs_shap", ascending=False).head(25).to_csv(f"final_shap_{short}.csv", index=False)
                out[f"why_{short}"] = ["; ".join(f"{feature_names[j]} ({'raises' if r[j] > 0 else 'lowers'})"
                                                 for j in np.argsort(-np.abs(r))[:3] if r[j] != 0) for r in sv]
        # out-of-fold change probabilities for Phase 2
        prob = np.zeros(len(t))
        for f in range(5):
            tr_f, held = is_tr & (fold != f), fold == f
            v = fit_tfidf(tr_f)
            m = LGBMClassifier(n_estimators=best[1].best_iteration_, subsample_freq=1, random_state=SEED,
                               verbose=-1, **best[2]).fit(feat(d, v, tr_f, num), y[tr_f])
            prob[held] = m.predict_proba(feat(d, v, held, num))[:, 1]
        oof[f"{short}_probability"] = prob

    out["actual_change"] = change_label(actual)
    out["forecast_change"] = np.where(~flags["any"], LABELS[0], np.where(flags["frequent"], LABELS[2], LABELS[1]))
    pd.DataFrame(metrics).to_csv("final_phase1_metrics.csv", index=False)

    # Phase 2: Jira priority, always predicted by a model trained on the OTHER projects
    for c, v in oof.items():
        t[c] = v
    types = pd.get_dummies(t.type, prefix="type")
    y = t.jira_priority_at_cutoff.map(PRIORITY).to_numpy(float)
    known = ~np.isnan(y)
    cols = ["word_count", "edits_before_cutoff", "comments_before_cutoff", "links_before_cutoff",
            "dependents_before_cutoff", "any_probability", "frequent_probability"]
    dense = np.hstack([t[cols].to_numpy(float), types.to_numpy(float)])
    score, level = np.full(len(t), np.nan), np.full(len(t), -1)
    for project in sorted(t.project.unique()):
        tr, te = known & (t.project != project).to_numpy(), (t.project == project).to_numpy()
        v = TfidfVectorizer(max_features=3000, min_df=5, ngram_range=(1, 2), sublinear_tf=True,
                            stop_words="english").fit(t.text[tr])
        X = lambda mask: np.hstack([dense[mask], v.transform(t.text[mask]).toarray()]).astype(np.float32)
        m = RandomForestRegressor(n_estimators=200, min_samples_leaf=10, max_features="sqrt",
                                  n_jobs=-1, random_state=SEED).fit(X(tr), y[tr])
        truth_level = np.digitize(y[tr], [2.5, 3.5])
        cuts = np.quantile(m.predict(X(tr)), [np.mean(truth_level == 0), np.mean(truth_level <= 1)])
        score[te] = m.predict(X(te))
        level[te] = np.digitize(score[te], cuts)
        print("priority done for", project, flush=True)
    out["priority_score"] = score[is_te].round(3)
    out["predicted_priority"] = LEVELS[level[is_te]]
    jira = t.loc[is_te, "jira_priority_at_cutoff"].to_numpy()
    out["actual_jira_priority"] = jira
    ok = known[is_te]
    truth, pred = y[is_te][ok], score[is_te][ok]
    tl, pl = np.digitize(truth, [2.5, 3.5]), level[is_te][ok]
    pd.DataFrame([dict(rows=int(ok.sum()), level_accuracy=np.mean(tl == pl), always_medium_accuracy=np.mean(tl == 1),
                       MAE=np.abs(truth - pred).mean(), always_major_MAE=np.abs(truth - 3).mean(),
                       Spearman=spearmanr(truth, pred).statistic)]).to_csv("final_phase2_metrics.csv", index=False)
    order = ["project", "key", "summary", "actual_change", "forecast_change", "rank_any", "rank_frequent",
             "predicted_priority", "priority_score", "actual_jira_priority", "why_any", "why_frequent"]
    out[order].sort_values("rank_any").to_csv("final_requirements.csv", index=False, encoding="utf-8-sig")
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    if "--final" in sys.argv:
        TRIALS = 40
        final_run()
    else:
        main()
