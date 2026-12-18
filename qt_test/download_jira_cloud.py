"""Download a PUBLIC Jira Cloud project (for example Qt) into issues.csv, changes.csv and comments.csv,
the same format as download_jira.py, so that test_new_project.py can read it.

Why a second script: Qt's Jira moved to Atlassian Cloud (qt-project.atlassian.net). Cloud pages results with a
"nextPageToken" on /rest/api/2/search/jql, and the old /rest/api/2/search used by download_jira.py is not used here.

Run it on your own computer (no login for public projects; never use anyone's password).

Example (Qt, the project chosen for the test):
  python download_jira_cloud.py --base https://qt-project.atlassian.net --project QTBUG --out qt_qtbug --max 200
  python download_jira_cloud.py --base https://qt-project.atlassian.net --project QTBUG --out qt_qtbug

Needs:  pip install requests
It can be stopped (Ctrl+C) and started again with the same command: it carries on where it stopped.
Be polite to the server: it waits between requests. Follow the site's terms of use.

Choices made here (write them in the paper; they were fixed before any scoring):
  * Requirement types: Suggestion (feature request) and User Story. Bug, Task, Epic, Sub-task, Technical task,
    Risk, Change Request, Initiative and Risk Assessment are not requirements.
  * Type names are mapped to the names the model knows: Suggestion -> Improvement, User Story -> Story.
  * Priority names are mapped on the 5-step scale the model was trained on (the order is kept):
    P0 -> Blocker, P1 -> Critical, P2 -> Major, P3 -> Minor, P4 and P5 -> Trivial.
    The same mapping is applied to the priority values inside the change history.
"""
import argparse, csv, re, sys, time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

FIELDS = "summary,description,issuetype,status,created,priority,comment"
PRIORITY_MAP = {"P0": "Blocker", "P1": "Critical", "P2": "Major", "P3": "Minor", "P4": "Trivial", "P5": "Trivial"}


def stamp(s):
    """Jira time -> 2020-01-01T10:00:00.000+0000 (UTC), the format the study's code expects."""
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


def priority_name(value, mapping):
    """'P3: Somewhat important' -> 'Minor'. A name that is not in the map is kept as it is (and reported)."""
    m = re.match(r"\s*(P\d)\b", value or "", flags=re.I)
    if m and m.group(1).upper() in mapping:
        return mapping[m.group(1).upper()]
    return value or ""


def parse(raw, project, type_map, pmap, unknown):
    """One Jira issue (with its changelog) -> an issue row, change rows, comment rows."""
    f = raw["fields"]
    cl = raw.get("changelog") or {}
    histories = cl.get("histories", [])
    complete = cl.get("total", len(histories)) <= len(histories)   # a cut-off history cannot be trusted
    raw_type = (f.get("issuetype") or {}).get("name", "")
    raw_prio = (f.get("priority") or {}).get("name", "")
    pnow = priority_name(raw_prio, pmap)
    if raw_prio and pnow == raw_prio:
        unknown[raw_prio] = unknown.get(raw_prio, 0) + 1
    issue = dict(project=project, key=raw["key"], type=type_map.get(raw_type, raw_type),
                 status=(f.get("status") or {}).get("name", ""), created=stamp(f["created"]),
                 summary=f.get("summary") or "", description=f.get("description") or "",
                 priority_at_creation="", priority_now=pnow, history_complete=str(complete))
    changes = []
    for h in histories:
        when = stamp(h["created"])
        for it in h.get("items", []):
            frm, to = it.get("fromString") or "", it.get("toString") or ""
            if (it.get("field") or "").lower() == "priority":
                frm, to = priority_name(frm, pmap), priority_name(to, pmap)
            changes.append(dict(key=raw["key"], date=when, field=it.get("field", ""), **{"from": frm, "to": to}))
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
    ap.add_argument("--base", required=True, help="e.g. https://qt-project.atlassian.net")
    ap.add_argument("--project", required=True, help="project key, e.g. QTBUG")
    ap.add_argument("--out", required=True, help="folder to write the three csv files into")
    ap.add_argument("--types", default="Suggestion,User Story", help="issue types (comma separated)")
    ap.add_argument("--type-map", default="Suggestion=Improvement,User Story=Story", help="Jira type=model type, comma separated")
    ap.add_argument("--since", default="2012-01-01", help="oldest creation date to download")
    ap.add_argument("--until", default=(datetime.now() - timedelta(days=400)).strftime("%Y-%m-%d"),
                    help="newest creation date (default: 400 days ago, so the 365-day outcome window has closed)")
    ap.add_argument("--max", type=int, default=0, help="stop after this many issues (0 = all)")
    ap.add_argument("--page", type=int, default=50)
    ap.add_argument("--wait", type=float, default=1.0, help="seconds to wait between requests")
    ap.add_argument("--contact", default="your e-mail here", help="your e-mail, put in the User-Agent so the site can reach you")
    a = ap.parse_args()
    type_map = dict(p.split("=", 1) for p in a.type_map.split(",") if "=" in p)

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
    s.headers["User-Agent"] = f"requirement-change-research (academic; contact: {a.contact})"
    url = a.base.rstrip("/") + "/rest/api/2/search/jql"
    token, new, checked, unknown = None, 0, 0, {}
    while True:
        params = dict(jql=jql, maxResults=a.page, fields=FIELDS, expand="changelog")
        if token:
            params["nextPageToken"] = token
        data = get(s, url, params, a.wait)
        batch = data.get("issues", [])
        if not batch:
            break
        buf = {"issues": [], "changes": [], "comments": []}
        for raw in batch:
            checked += 1
            if raw["key"] in have:
                continue
            i, ch, co = parse(raw, a.project, type_map, PRIORITY_MAP, unknown)
            buf["issues"].append(i); buf["changes"] += ch; buf["comments"] += co
            have.add(raw["key"]); new += 1
        for n in buf:
            with open(paths[n], "a", encoding="utf-8", newline="") as f:
                csv.DictWriter(f, cols[n]).writerows(buf[n])
        print(f"{checked} checked, {new} new issues saved", flush=True)
        token = data.get("nextPageToken")
        if (a.max and new >= a.max) or data.get("isLast", False) or not token:
            break
    print(f"Done. {len(have)} issues in {out}/")
    if unknown:
        print("Priority names NOT in the P0-P5 map (check them, then add to PRIORITY_MAP at the top):", unknown)


if __name__ == "__main__":
    main()
