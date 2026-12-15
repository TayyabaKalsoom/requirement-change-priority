"""DistilBERT and RoBERTa for Phase 1 (will a requirement change / change frequently?).

Run in Google Colab with a GPU: Runtime > Change runtime type > T4 GPU.
Upload train.csv, validation.csv and test.csv (made by build_dataset.py), then in a cell:

    !python train_transformers_colab.py

First check that it works with QUICK = True, then set QUICK = False for real results.
Writes transformer_results.csv and transformer_predictions.csv.
"""
import re

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup, set_seed)

QUICK = True            # True = small trial run (scores mean nothing); False = full run
MODELS = ["distilbert-base-uncased", "roberta-base"]
MAX_LEN, BATCH, EPOCHS, LR, SEED = 256, 32, 3, 2e-5, 42
NUM = ["edits_before_cutoff", "comments_before_cutoff", "field_changes_before_cutoff",
       "word_count", "links_before_cutoff", "dependents_before_cutoff"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cpu" and not QUICK:
    raise SystemExit("No GPU found. In Colab: Runtime > Change runtime type > T4 GPU.")

read = lambda f: pd.read_csv(f, encoding="utf-8-sig")
tr = read("train.csv").query("label_closed_before_next_split == 1").reset_index(drop=True)
va = read("validation.csv").query("label_closed_before_next_split == 1").reset_index(drop=True)
te = read("test.csv").reset_index(drop=True)

# remove project names, as in the LightGBM model, so the comparison is fair
names = "|".join(re.escape(str(n)) for n in tr.project.unique())
for d in (tr, va, te):
    d["text"] = d.text.fillna("").str.replace(rf"\b(?:apache|{names})\b", " ", flags=re.I, regex=True)
if QUICK:
    tr, va, te = (d.sample(min(n, len(d)), random_state=SEED).reset_index(drop=True)
                  for d, n in ((tr, 1000), (va, 500), (te, 500)))
    MODELS, EPOCHS = MODELS[:1], 1


def scores(model, loader):
    model.eval()
    out = []
    with torch.no_grad():
        for batch in loader:
            logits = model(**{k: v.to(DEVICE) for k, v in batch.items() if k != "labels"}).logits
            out.append((logits[:, 1] - logits[:, 0]).float().cpu().numpy())
    return np.concatenate(out)


def train_one(name, ytr, yva):
    set_seed(SEED)
    tok = AutoTokenizer.from_pretrained(name)

    def loader(d, y=None, shuffle=False):
        enc = tok(list(d.text), truncation=True, max_length=MAX_LEN)
        rows = [{k: v[i] for k, v in enc.items()} for i in range(len(d))]
        if y is not None:
            for r, label in zip(rows, y):
                r["labels"] = int(label)

        def collate(batch):
            padded = tok.pad([{k: v for k, v in b.items() if k != "labels"} for b in batch], return_tensors="pt")
            if "labels" in batch[0]:
                padded["labels"] = torch.tensor([b["labels"] for b in batch])
            return dict(padded)

        return DataLoader(rows, batch_size=BATCH, shuffle=shuffle, collate_fn=collate)

    train_dl, va_dl, te_dl = loader(tr, ytr, True), loader(va), loader(te)
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = len(train_dl) * EPOCHS
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")
    best = None
    for epoch in range(EPOCHS):
        model.train()
        for batch in train_dl:
            opt.zero_grad()
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                loss = model(**{k: v.to(DEVICE) for k, v in batch.items()}).loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
        s_va = scores(model, va_dl)
        v = average_precision_score(yva, s_va)
        print(f"  {name} epoch {epoch + 1}: validation PR-AUC {v:.4f}", flush=True)
        if best is None or v > best[0]:               # keep the best epoch, chosen on validation
            best = (v, s_va, scores(model, te_dl))
    return best


rows, preds = [], te[["project", "key"]].copy()
for k, target, short in ((1, "any change", "any"), (2, "frequent change", "frequent")):
    ytr, yva, yte = [(d.edits_after_cutoff >= k).astype(int).to_numpy() for d in (tr, va, te)]
    preds[f"actual_{short}"] = yte
    for name in MODELS:
        print(f"== {target}: {name}", flush=True)
        _, s_va, s_te = train_one(name, ytr, yva)
        # text + first-week counts: a small logistic regression fitted on validation rows
        stack = lambda s, d: np.c_[s, np.log1p(d[NUM].to_numpy(float))]
        scaler = StandardScaler().fit(stack(s_va, va))
        combo = LogisticRegression(C=0.1, max_iter=2000).fit(scaler.transform(stack(s_va, va)), yva)
        s_combo = combo.predict_proba(scaler.transform(stack(s_te, te)))[:, 1]
        for version, s in (("text only", s_te), ("text + counts", s_combo)):
            order = np.argsort(-s, kind="stable")
            top5, top10 = (int(yte[order[:int(q * len(s))]].sum()) for q in (0.05, 0.10))
            rows.append(dict(target=target, model=name, inputs=version, PR_AUC=average_precision_score(yte, s),
                             ROC_AUC=roc_auc_score(yte, s), positives=yte.sum(), found_top5=top5,
                             found_top10=top10))
            preds[f"{short}_{name.split('-')[0]}_{version.replace(' ', '_')}"] = s
        pd.DataFrame(rows).to_csv("transformer_results.csv", index=False)
        preds.to_csv("transformer_predictions.csv", index=False)

print(pd.DataFrame(rows).round(4).to_string(index=False))
print("\nYour LightGBM model on the full test set: any change PR-AUC 0.105, frequent change 0.061")
if QUICK:
    print("\nQUICK = True: this only shows that the code runs. Set QUICK = False for real results.")
