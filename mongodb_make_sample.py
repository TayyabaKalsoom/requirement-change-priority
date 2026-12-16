"""Make a small MongoDB sample for the Streamlit tool.
Usage:  python make_sample.py <folder with issues.csv, changes.csv, comments.csv> <new folder> [N]
Example: python make_sample.py mongodb_server mongodb_sample 1500
"""
import sys, pandas as pd
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
n = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
dst.mkdir(exist_ok=True)

issues = pd.read_csv(src / "issues.csv", dtype=str, keep_default_na=False)
changes = pd.read_csv(src / "changes.csv", dtype=str, keep_default_na=False)
comments = pd.read_csv(src / "comments.csv", dtype=str, keep_default_na=False)

take = issues.sample(n=min(n, len(issues)), random_state=1)   # same random draw every time
keys = set(take["key"])
take.to_csv(dst / "issues.csv", index=False)
changes[changes["key"].isin(keys)].to_csv(dst / "changes.csv", index=False)
comments[comments["key"].isin(keys)].to_csv(dst / "comments.csv", index=False)
print(f"{len(take)} requirements saved in {dst}/")
