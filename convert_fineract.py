import pandas as pd, sys
sys.path.insert(0, "/root/claude-science-work/claude-042486f3/.cache/run")
import build_dataset as bd
from datetime import timedelta
i = pd.read_csv("source/issues.csv", keep_default_na=False)
out = pd.DataFrame(dict(project="FINERACT", key=i.key, type=i.issue_type, status=i.status, created=i.created,
    summary=i.latest_summary, description=i.latest_description, priority_at_creation="", priority_now=i.jira_priority, history_complete="True"))
out.to_csv("jira/issues.csv", index=False, encoding="utf-8")
c = pd.read_csv("source/changes.csv", keep_default_na=False).rename(columns={"changed_at": "date"})
c.to_csv("jira/changes.csv", index=False, encoding="utf-8")
pd.read_csv("source/comments.csv").to_csv("jira/comments.csv", index=False, encoding="utf-8")
# check: walking the history back from the latest text must give the original text
ch = {}
for r in c.to_dict("records"):
    r["t"] = bd.when(r["date"]); ch.setdefault(r["key"], []).append(r)
bad = [0, 0]
for a, b in zip(out.to_dict("records"), i.to_dict("records")):
    hist = sorted(ch.get(a["key"], []), key=lambda r: r["t"])
    s, d = bd.text_at(a, hist, bd.when(a["created"]) - timedelta(days=1))
    bad[0] += bd.clean(s) != bd.clean(b["original_summary"]); bad[1] += bd.clean(d) != bd.clean(b["original_description"])
print("issues", len(out), "| original summary mismatches", bad[0], "| original description mismatches", bad[1])
