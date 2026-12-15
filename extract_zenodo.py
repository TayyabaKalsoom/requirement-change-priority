"""Pull requirement issues out of the Zenodo Apache Jira files (record 14253918).

Run it in the folder that holds issues/events/comments .bson.gz (do not unzip).
Needs:  pip install pymongo
Usage:  python extract_zenodo.py                      (the five default projects)
        python extract_zenodo.py KAFKA HIVE HBASE     (your own list)

Writes jira_zenodo/issues.csv, changes.csv, comments.csv. No user names are saved.
"""
import csv, glob, gzip, os, sys
from collections import Counter, defaultdict
import bson

DEFAULT = ["KAFKA", "SPARK", "FLINK", "HADOOP", "CAMEL"]
TYPES = {"New Feature", "Improvement", "Wish", "Story"}
KEEP_TEXT = {"summary", "description", "priority", "Link"}  # others: date and field only
PEOPLE = {"assignee", "reporter", "creator", "Comment"}


def stamp(d):
    return d.strftime("%Y-%m-%dT%H:%M:%S.000+0000")


def docs(name):
    found = sorted(glob.glob(f"{name}.bson*gz"))
    if not found:
        sys.exit(f"{name}.bson.gz is not in this folder.")
    print("reading", found[0])
    with gzip.open(found[0], "rb") as f:
        for n, doc in enumerate(bson.decode_file_iter(f), 1):
            if n % 200000 == 0:
                print(f"  {n:,} records read")
            yield doc


def writer(name, cols):
    f = open(f"jira_zenodo/{name}.csv", "w", encoding="utf-8-sig", newline="")
    w = csv.writer(f)
    w.writerow(cols)
    return f, w


def main():
    projects = set(sys.argv[1:] or DEFAULT)
    for name in ("issues", "events", "comments"):
        if not glob.glob(f"{name}.bson*gz"):
            sys.exit(f"{name}.bson.gz is not in this folder.")
    os.makedirs("jira_zenodo", exist_ok=True)

    issues = {}  # issue id -> fields
    for d in docs("issues"):
        if d.get("projectname") not in projects:
            continue
        kind = (d.get("issuetype") or {}).get("name")
        if kind not in TYPES or not d.get("created"):
            continue
        issues[str(d["id"])] = {
            "project": d["projectname"], "key": d["key"], "type": kind,
            "status": (d.get("status") or {}).get("name", ""),
            "created": d["created"], "summary": d.get("summary") or "",
            "description": d.get("description") or "",
            "priority": (d.get("priority") or {}).get("name", ""),
        }
    if not issues:
        sys.exit("No matching issues. Check the project keys.")

    changes = defaultdict(list)
    for d in docs("events"):
        issue = str(d.get("issue"))
        if issue not in issues or not d.get("created"):
            continue
        for item in d.get("items") or []:
            field = item.get("field")
            if field in PEOPLE:
                continue
            text = field in KEEP_TEXT
            changes[issue].append((d["created"], field,
                                   (item.get("fromString") or "") if text else "",
                                   (item.get("toString") or "") if text else ""))

    f, w = writer("changes", ["key", "date", "field", "from", "to"])
    for issue, rows in changes.items():
        rows.sort(key=lambda r: r[0])
        for when, field, old, new in rows:
            w.writerow([issues[issue]["key"], stamp(when), field, old, new])
    f.close()

    f, w = writer("issues", ["project", "key", "type", "status", "created", "summary",
                             "description", "priority_at_creation", "priority_now",
                             "history_complete"])
    for issue, i in issues.items():
        first = next((r[2] for r in changes.get(issue, []) if r[1] == "priority"),
                     i["priority"])
        w.writerow([i["project"], i["key"], i["type"], i["status"], stamp(i["created"]),
                    i["summary"], i["description"], first, i["priority"], True])
    f.close()

    f, w = writer("comments", ["key", "date"])
    for d in docs("comments"):
        issue = str(d.get("issue"))
        if issue in issues and d.get("created"):
            w.writerow([issues[issue]["key"], stamp(d["created"])])
    f.close()

    print("requirement issues per project:",
          dict(Counter(i["project"] for i in issues.values())))
    print("Done.")


if __name__ == "__main__":
    main()
