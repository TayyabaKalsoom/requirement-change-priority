"""Build the training table and the expert rating sheet from a jira_export folder.

Usage:  python build_dataset.py [jira_export]      (standard library only)

Rules
  - cut-off  = creation date + CUTOFF_DAYS; every feature uses only data up to it
  - changed  = cleaned summary+description edited after the cut-off, within WINDOW_DAYS
  - type     = Frequently if (edit events before cut-off + changed) >= 2
  - split    = by cut-off date inside each project: 60% train, 20% validation, 20% test
  - label_closed_before_next_split = 0 marks train/validation rows whose label window
    runs into the next split; filter on it for a strict time split
TF-IDF is not computed here: fit it on the train rows only, inside the training code.
"""
import csv, random, re, sys
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

CUTOFF_DAYS, WINDOW_DAYS = 7, 365
RATING_SAMPLE, SEED = 150, 42
csv.field_size_limit(10**9)


def read(folder, name):
    with open(folder / f"{name}.csv", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def when(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%S.%f%z")


def clean(s):
    s = re.sub(r"\{(code|noformat)[^}]*\}|\{quote\}|\{color[^}]*\}", " ", s or "")
    s = re.sub(r"https?://\S+", " ", s)
    s = re.sub(r"\b[A-Z][A-Z0-9]+-\d+\b", " ", s)
    s = re.sub(r"(?m)^\s*([*#\-]+|\d+\.)\s+", " ", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def value_at(current, changes, field, t):
    """Value of a field at time t: the 'from' of its first change after t."""
    for c in changes:
        if c["field"] == field and c["t"] > t:
            return c["from"]
    return current


def text_at(issue, changes, t):
    return (value_at(issue["summary"], changes, "summary", t),
            value_at(issue["description"], changes, "description", t))


def links_at(changes, t):
    live = set()
    for c in changes:
        if c["field"] == "Link" and c["t"] <= t:
            if c["to"]:
                live.add(c["to"])
            if c["from"]:
                live.discard(c["from"])
    return live


def safe_cell(s):  # stop Excel reading text as a formula; respect its cell limit
    return ("'" + s if s and s[0] in "=+-@" else s)[:32000]


def main():
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "jira_export")
    issues = read(folder, "issues")
    changes, comments = defaultdict(list), defaultdict(list)
    for c in read(folder, "changes"):
        c["t"] = when(c["date"])
        changes[c["key"]].append(c)
    for c in read(folder, "comments"):
        comments[c["key"]].append(when(c["date"]))

    # last activity in the data: a snapshot cannot show edits made after it was taken
    now = max([c["t"] for v in changes.values() for c in v]
              + [t for v in comments.values() for t in v]
              + [when(i["created"]) for i in issues])
    rows, seen, dropped = [], set(), defaultdict(int)
    for i in issues:
        ch = sorted(changes[i["key"]], key=lambda c: c["t"])
        created = when(i["created"])
        if created.year < 2000:  # broken dates in the source (years such as 0012)
            dropped["broken creation date"] += 1; continue
        cut = created + timedelta(days=CUTOFF_DAYS)
        end = cut + timedelta(days=WINDOW_DAYS)
        if i.get("history_complete", "True") != "True":
            dropped["history incomplete"] += 1; continue
        if end > now:
            dropped["too recent to label"] += 1; continue
        summary, desc = text_at(i, ch, cut)
        text = clean(summary + "\n" + desc)
        if len(text.split()) < 3:
            dropped["under 3 words"] += 1; continue
        if (i["project"], text) in seen:
            dropped["duplicate text"] += 1; continue
        seen.add((i["project"], text))

        before = after = 0
        times = sorted({c["t"] for c in ch if c["field"] in ("summary", "description")})
        for t in times:
            old = text_at(i, ch, t - timedelta(microseconds=1))
            new = text_at(i, ch, t)
            if clean("\n".join(old)) != clean("\n".join(new)):
                if t <= cut:
                    before += 1
                elif t <= end:
                    after += 1
        changed = int(after > 0)
        links = links_at(ch, cut)
        rows.append({
            "project": i["project"], "key": i["key"], "type": i["type"],
            "created": created.date().isoformat(), "cutoff": cut.date().isoformat(),
            "split": "", "label_closed_before_next_split": 1,
            "text": text, "word_count": len(text.split()),
            "edits_before_cutoff": before,
            "field_changes_before_cutoff": sum(c["t"] <= cut for c in ch),
            "comments_before_cutoff": sum(t <= cut for t in comments[i["key"]]),
            "links_before_cutoff": len(links),
            "dependents_before_cutoff": sum(
                bool(re.search(r"\b(blocks|is depended upon by)\b", x)) for x in links),
            "jira_priority_at_cutoff": value_at(i["priority_now"], ch, "priority", cut),
            "changed": changed,
            "edits_after_cutoff": after,
            "change_type": "Frequently" if before + changed >= 2 else "Non-Frequently",
            "_cut": cut, "_end": end, "_raw": (summary, desc),
        })

    by_project = defaultdict(list)
    for r in rows:
        by_project[r["project"]].append(r)
    for group in by_project.values():
        group.sort(key=lambda r: r["_cut"])
        a, b = int(len(group) * 0.6), int(len(group) * 0.8)
        for n, r in enumerate(group):
            r["split"] = "train" if n < a else "validation" if n < b else "test"
        for name, nxt in (("train", "validation"), ("validation", "test")):
            later = [r["_cut"] for r in group if r["split"] == nxt]
            for r in group:
                if r["split"] == name and later and r["_end"] > min(later):
                    r["label_closed_before_next_split"] = 0

    cols = [k for k in rows[0] if not k.startswith("_")]
    with open("training_table.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)

    # Rating sheet: equal share per project, no Jira priority and no labels shown
    rng, sample = random.Random(SEED), []
    share = RATING_SAMPLE // len(by_project)
    for p in sorted(by_project):
        sample += rng.sample(by_project[p], min(share, len(by_project[p])))
    rng.shuffle(sample)
    with open("rating_sheet.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "project", "title", "description", "rater_id",
                    "developer_1to5", "user_1to5", "technical_1to5",
                    "industry_1to5", "priority_1to5"])
        for r in sample:
            w.writerow([r["key"], r["project"], safe_cell(r["_raw"][0]),
                        safe_cell(r["_raw"][1])] + [""] * 6)

    for s in ("train", "validation", "test"):
        with open(f"{s}.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, cols, extrasaction="ignore")
            w.writeheader(); w.writerows(r for r in rows if r["split"] == s)
    print("issues read:", len(issues), "| rows kept:", len(rows), "| dropped:", dict(dropped))
    for s in ("train", "validation", "test"):
        part = [r for r in rows if r["split"] == s]
        print(f"{s:11s} rows {len(part):5d}  changed {sum(r['changed'] for r in part):4d}"
              f"  Frequently {sum(r['change_type'] == 'Frequently' for r in part):4d}"
              f"  label closed in time {sum(r['label_closed_before_next_split'] for r in part):5d}")
    print("rating sheet rows:", len(sample))


if __name__ == "__main__":
    main()