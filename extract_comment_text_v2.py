"""Save the wording of the comments written in the first 7 days of each requirement.

Run it in the folder that holds issues.bson.gz and comments.bson.gz (do not unzip):
    python extract_comment_text.py
Needs:  pip install pymongo
Writes comments_text_7days.csv.gz (issue key and comment text only; no user names are saved).
"""
import csv, glob, gzip, re, sys
from collections import Counter
from datetime import datetime, timedelta

import bson

PROJECTS = {"KAFKA", "SPARK", "FLINK", "HADOOP", "CAMEL"}
TYPES = {"New Feature", "Improvement", "Wish", "Story"}
BOTS = re.compile(r"bot\b|\bbot|githubbot|hadoopqa|genericqa|hadoop qa|sparkqa|apachespark|apache spark|"
                  r"hudson|jenkins|jiraposter|qa robot|yetus", re.I)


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


def when(v):
    if isinstance(v, datetime):
        return v.replace(tzinfo=None)
    return datetime.strptime(str(v)[:19], "%Y-%m-%dT%H:%M:%S") if v else None


def main():
    issues = {}
    for d in docs("issues"):
        if d.get("projectname") in PROJECTS and (d.get("issuetype") or {}).get("name") in TYPES and d.get("created"):
            issues[str(d["id"])] = (d["key"], when(d["created"]))
    if not issues:
        sys.exit("No matching issues found.")

    count, kept, has_body = Counter(), 0, False
    with gzip.open("comments_text_7days.csv.gz", "wt", encoding="utf-8", newline="") as out:
        w = csv.writer(out)
        w.writerow(["key", "comment"])
        for d in docs("comments"):
            issue = issues.get(str(d.get("issue")))
            if not issue or not d.get("created"):
                continue
            key, created = issue
            end = created + timedelta(days=7)
            if when(d["created"]) > end:
                continue
            author = d.get("author") or ""
            if isinstance(author, dict):  # some exports store a record, others just the name
                author = f"{author.get('name', '')} {author.get('displayName', '')}"
            if BOTS.search(str(author)):
                count["bot comments skipped"] += 1; continue
            # a comment edited after day 7 may contain information from the future
            if d.get("updated") and when(d["updated"]) > end:
                count["edited after day 7, skipped"] += 1; continue
            if "body" not in d:
                count["no text"] += 1
                if not has_body and count["no text"] > 1000:
                    sys.exit(f"Comment text not found. Fields in a comment record: {sorted(d)}. Send me this line.")
                continue
            has_body = True
            body = re.sub(r"\[~[^\]]+\]", " ", d["body"] or "")  # remove @mentions of people
            w.writerow([key, body[:5000]]); kept += 1
    print(dict(count))
    if not kept:
        print("No comments saved. Send me a screenshot of this window.")
    print(f"comments saved: {kept:,}")
    print("Done. Upload comments_text_7days.csv.gz")


if __name__ == "__main__":
    main()
