"""Download a PUBLIC Jira project into issues.csv, changes.csv and comments.csv, the same format
as the five Apache projects, so that build_dataset.py can read it.

Run it on your own computer (no login needed for public projects; do not use anyone's password).

Examples
  python download_jira.py --base https://jira.mongodb.org --project SERVER --out mongodb_server
  python download_jira.py --base https://jira.mongodb.org --project SERVER --out mongodb_server --max 6000

Needs:  pip install requests
It can be stopped (Ctrl+C) and started again with the same command: it carries on where it stopped.
Be polite to the server: it waits between requests. Follow the site's terms of use.
"""
import argparse, csv, sys, time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

FIELDS = "summary,description,issuetype,status,created,priority,comment"


def stamp(s):
    """Jira time -> 2020-01-01T10:00:00.000+0000 (UTC), the format build_dataset.py expects."""
    s = (s or "").replace("Z", "+0000")
    if len(s) > 6 and s[-3] == ":":
        s = s[:-3] + s[-2:]
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f%z", "%Y-%m-%dT%H:%M:%S%z"):
        try:
            t = datetime.strptime(s, fmt).astimezone(timezone.utc)
            return t.strftime("%Y-%m-%dT%H:%M:%S.") + f"{t.microsecond // 1000:03d}+0000"
        except ValueError:
            pass
    raise ValueError(f"cannot read date {s!r}")


def parse(raw, project):
    """One Jira issue (with its changelog) -> an issue row, change rows, comment rows."""
    f = raw["fields"]
    cl = raw.get("changelog") or {}
    histories = cl.get("histories", [])
    complete = cl.get("total", len(histories)) <= len(histories)   # a cut-off history cannot be trusted
    issue = dict(project=project, key=raw["key"], type=(f.get("issuetype") or {}).get("name", ""),
                 status=(f.get("status") or {}).get("name", ""), created=stamp(f["created"]),
                 summary=f.get("summary") or "", description=f.get("description") or "",
                 priority_at_creation="", priority_now=(f.get("priority") or {}).get("name", ""),
                 history_complete=str(complete))
    changes = []
    for h in histories:
        when = stamp(h["created"])
        for it in h.get("items", []):
            changes.append(dict(key=raw["key"], date=when, field=it.get("field", ""),
                                **{"from": it.get("fromString") or "", "to": it.get("toString") or ""}))
    comments = [dict(key=raw["key"], date=stamp(c["created"])) for c in (f.get("comment") or {}).get("comments", [])]
    return issue, changes, comments


def get(session, url, params, wait):
    for attempt in range(8):
        r = session.get(url, params=params, timeout=90)
        if r.status_code == 200:
            time.sleep(wait)
            return r.json()
        if r.status_code in (429, 500, 502, 503, 504):
            pause = int(r.headers.get("Retry-After", 0)) or 15 * (attempt + 1)
            print(f"  server said {r.status_code}; waiting {pause} s", flush=True)
            time.sleep(pause)
            continue
        sys.exit(f"Stopped: {r.status_code} from {r.url}\n{r.text[:300]}")
    sys.exit("Stopped: the server kept refusing. Try again later.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="e.g. https://jira.mongodb.org")
    ap.add_argument("--project", required=True, help="project key, e.g. SERVER")
    ap.add_argument("--out", required=True, help="folder to write the three csv files into")
    ap.add_argument("--types", default="New Feature,Improvement", help="issue types (comma separated)")
    ap.add_argument("--since", default="2012-01-01", help="oldest creation date to download")
    ap.add_argument("--until", default=(datetime.now() - timedelta(days=400)).strftime("%Y-%m-%d"),
                    help="newest creation date (default: 400 days ago, so the 365-day outcome window has closed)")
    ap.add_argument("--max", type=int, default=0, help="stop after this many issues (0 = all)")
    ap.add_argument("--page", type=int, default=50)
    ap.add_argument("--wait", type=float, default=1.0, help="seconds to wait between requests")
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    paths = {n: out / f"{n}.csv" for n in ("issues", "changes", "comments")}
    cols = {"issues": ["project", "key", "type", "status", "created", "summary", "description",
                       "priority_at_creation", "priority_now", "history_complete"],
            "changes": ["key", "date", "field", "from", "to"], "comments": ["key", "date"]}

    have, last = set(), a.since
    if paths["issues"].exists():                       # carry on after a stop
        with open(paths["issues"], encoding="utf-8-sig", newline="") as f:
            csv.field_size_limit(10**9)
            rows = list(csv.DictReader(f))
        have = {r["key"] for r in rows}
        if rows:
            last = max(r["created"] for r in rows)[:10]
        print(f"found {len(have)} issues already downloaded; carrying on from {last}")
    for n, p in paths.items():
        if not p.exists():
            with open(p, "w", encoding="utf-8-sig", newline="") as f:
                csv.writer(f).writerow(cols[n])

    types = ",".join(f'"{t.strip()}"' for t in a.types.split(","))
    jql = (f'project = "{a.project}" AND issuetype in ({types}) AND created >= "{last}" '
           f'AND created <= "{a.until}" ORDER BY created ASC, key ASC')
    s = requests.Session()
    s.headers["User-Agent"] = "requirement-change-research (academic; contact: your e-mail here)"
    url = a.base.rstrip("/") + "/rest/api/2/search"
    start, new, total = 0, 0, None
    while True:
        data = get(s, url, dict(jql=jql, startAt=start, maxResults=a.page, fields=FIELDS, expand="changelog"), a.wait)
        total = data.get("total", total)
        batch = data.get("issues", [])
        if not batch:
            break
        buf = {"issues": [], "changes": [], "comments": []}
        for raw in batch:
            if raw["key"] in have:
                continue
            i, ch, co = parse(raw, a.project)
            buf["issues"].append(i); buf["changes"] += ch; buf["comments"] += co
            have.add(raw["key"]); new += 1
        for n in buf:
            with open(paths[n], "a", encoding="utf-8", newline="") as f:
                csv.DictWriter(f, cols[n]).writerows(buf[n])
        start += len(batch)
        print(f"{start} of {total} checked, {new} new issues saved", flush=True)
        if a.max and new >= a.max or start >= (total or 0):
            break
    print(f"Done. {len(have)} issues in {out}/")


if __name__ == "__main__":
    main()
