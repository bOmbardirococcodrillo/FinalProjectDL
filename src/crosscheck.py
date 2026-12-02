"""
crosscheck.py - the label cross-check (a second person re-checks 50 random images).

Step 1 - make the sheet (the checker should NOT see the original labels):
    python src\\crosscheck.py --make
  picks 50 random images, copies them to  data/crosscheck_images/  with anonymous names (c01.jpg ...),
  and writes  data/crosscheck.csv  with the columns:
      id, checker_label      <- the checker fills in checker_label (one of the 7 classes)
  The answer key (real labels) goes to  data/crosscheck_key.csv  - the checker must not open it.

Step 2 - the checker looks at each picture and types the class in checker_label.
  Allowed words: paper, plastic, metal, glass, electronics, organic, reject

Step 3 - count the changes:
    python src\\crosscheck.py --score
  prints how many labels the checker would change, and which ones (to look at and fix).
"""
import argparse
import os
import shutil
import sys

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--make", action="store_true")
ap.add_argument("--score", action="store_true")
ap.add_argument("--n", type=int, default=50)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--meta", default="data/metadata_all.csv", help="made by make_split.py")
ap.add_argument("--images", default="data/images")
ap.add_argument("--dir", default="data")
a = ap.parse_args()

sheet = os.path.join(a.dir, "crosscheck.csv")
key = os.path.join(a.dir, "crosscheck_key.csv")
pics = os.path.join(a.dir, "crosscheck_images")

if a.make:
    if not os.path.exists(a.meta):
        sys.exit(f"{a.meta} not found. Run make_split.py first (it creates metadata_all.csv).")
    m = pd.read_csv(a.meta)
    m = m[m["session"].astype(str).str.upper() != "STRESS"]
    s = m.sample(n=min(a.n, len(m)), random_state=a.seed).reset_index(drop=True)
    os.makedirs(pics, exist_ok=True)
    ids = []
    for i, r in s.iterrows():
        cid = f"c{i + 1:02d}"
        shutil.copy(os.path.join(a.images, r["class"], r["file"]), os.path.join(pics, cid + ".jpg"))
        ids.append(cid)
    pd.DataFrame({"id": ids, "checker_label": ""}).to_csv(sheet, index=False)
    pd.DataFrame({"id": ids, "file": s["file"], "original_label": s["class"], "collector": s["collector"]}).to_csv(key, index=False)
    print(f"Made {len(ids)} anonymous pictures in {pics}\nSheet for the checker: {sheet}\nAnswer key (keep away from the checker): {key}")
    print("Tip: do not commit crosscheck_images to git (they are copies).")
elif a.score:
    s = pd.read_csv(sheet).merge(pd.read_csv(key), on="id")
    s["checker_label"] = s["checker_label"].astype(str).str.strip().str.lower().replace("nan", "")
    todo = s[s["checker_label"] == ""]
    if len(todo):
        sys.exit(f"{len(todo)} rows still have no checker_label (first: {list(todo['id'][:5])}). Fill them in first.")
    diff = s[s["checker_label"] != s["original_label"]]
    print(f"Checked {len(s)} images. Labels the checker would change: {len(diff)} ({100 * len(diff) / len(s):.0f}%).")
    if len(diff):
        print("\nDisagreements (look at them, decide who is right, fix the folder/metadata if the original was wrong):")
        print(diff[["id", "file", "original_label", "checker_label"]].to_string(index=False))
    print("\nWrite this in the report: 'A second member re-checked 50 random images and changed N labels.'")
else:
    sys.exit("Use --make or --score (see the top of the file).")
