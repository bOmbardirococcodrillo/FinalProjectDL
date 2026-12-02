"""
make_split.py - merge metadata files and split the data by collector or session (never by random image).

Step 1 - look first (no choices yet):
    python src\\make_split.py
  prints how many photos each collector / session has per class, and checks the files exist.

Step 2 - choose the split:
    python src\\make_split.py --by collector --test Dmytro --val Mykhailo
  Everything else is train. Photos whose session is STRESS are kept apart (stress set).
  You can give several names:  --test Dmytro,Jonas

Writes (next to the metadata):
    data/metadata_all.csv   all metadata files merged, one row per image
    data/splits.csv         file, class, collector, session, split  (train / val / test / stress)
and prints the "images per class per split" table for the report.
"""
import argparse
import glob
import os
import sys

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--meta", default="data/metadata*.csv", help="glob of metadata files")
ap.add_argument("--images", default="data/images")
ap.add_argument("--mode", choices=["group", "blocks"], default="group",
                help="group = split by collector/session (needs --test/--val); blocks = contiguous blocks in shooting order inside each class")
ap.add_argument("--train-frac", type=float, default=0.6, help="blocks mode: share of each class used for train")
ap.add_argument("--val-frac", type=float, default=0.2, help="blocks mode: share for validation (test gets the rest)")
ap.add_argument("--buffer", type=int, default=3, help="blocks mode: photos dropped at each block border (marked 'buffer')")
ap.add_argument("--by", choices=["collector", "session"], default="collector")
ap.add_argument("--test", default="", help="comma-separated collector/session names for the test set")
ap.add_argument("--val", default="", help="comma-separated collector/session names for the validation set")
ap.add_argument("--min-per-class", type=int, default=20, help="warn if val/test has fewer photos than this in a class")
ap.add_argument("--out", default="data")
a = ap.parse_args()

files = [f for f in sorted(glob.glob(a.meta)) if not os.path.basename(f).startswith(("metadata_all", "splits"))]
if not files:
    sys.exit(f"No metadata files match {a.meta}")
parts = []
for f in files:
    d = pd.read_csv(f)
    d["meta_file"] = os.path.basename(f)
    parts.append(d)
m = pd.concat(parts, ignore_index=True)
print(f"Read {len(files)} metadata file(s): {', '.join(os.path.basename(f) for f in files)}  ->  {len(m)} rows")

dup = m["file"].duplicated(keep="first")
if dup.any():
    print(f"NOTE: {int(dup.sum())} duplicate file rows removed (kept the first).")
    m = m[~dup].copy()

# do the image files exist?
missing = [r.file for r in m.itertuples() if not os.path.exists(os.path.join(a.images, r._2, r.file))]
if missing:
    print(f"WARNING: {len(missing)} rows point to a missing image (deleted after the metadata was written?). Examples: {missing[:3]}")
    print("         Remove those rows from the metadata file before training.")
    m = m[~m["file"].isin(missing)].copy()

m["session"] = m["session"].astype(str)
os.makedirs(a.out, exist_ok=True)
m.to_csv(os.path.join(a.out, "metadata_all.csv"), index=False)

main = m[m["session"].str.upper() != "STRESS"]
print("\nPhotos per class and collector:")
print(pd.crosstab(main["class"], main["collector"], margins=True).to_string())
print("\nPhotos per class and session:")
print(pd.crosstab(main["class"], main["session"], margins=True).to_string())

if a.mode == "blocks":
    import re
    m["split"] = ""
    for c, g in m.groupby("class"):
        g = g.assign(_n=g["file"].str.extract(r"_(\d+)\.jpg$")[0].astype(int)).sort_values("_n")
        idx = list(g.index)
        n = len(idx)
        a1, a2 = int(round(n * a.train_frac)), int(round(n * (a.train_frac + a.val_frac)))
        lab = ["train"] * a1 + ["val"] * (a2 - a1) + ["test"] * (n - a2)
        orig = list(lab)
        for i in range(n):                       # photos next to a border become 'buffer'
            if orig[i] != orig[max(i - a.buffer, 0)] or orig[i] != orig[min(i + a.buffer, n - 1)]:
                lab[i] = "buffer"
        m.loc[idx, "split"] = lab
    m.loc[m["session"].str.upper() == "STRESS", "split"] = "stress"
    m[["file", "class", "collector", "session", "split"]].to_csv(os.path.join(a.out, "splits.csv"), index=False)
    tab = pd.crosstab(m["class"], m["split"]).reindex(columns=["train", "val", "test", "buffer", "stress"], fill_value=0)
    tab["total"] = tab.sum(axis=1)
    tab.loc["TOTAL"] = tab.sum()
    print("\nImages per class per split (blocks in shooting order; 'buffer' photos are not used):")
    print(tab.to_string())
    print("\n  Markdown version:")
    print("| class | " + " | ".join(tab.columns) + " |\n|" + "---|" * (len(tab.columns) + 1))
    for idx_, row in tab.iterrows():
        print(f"| {idx_} | " + " | ".join(str(int(v)) for v in row) + " |")
    print("\nWritten: " + os.path.join(a.out, "splits.csv"))
    print("LIMITATION to state in the report: split by blocks, not by collector. Neighbouring photos can still look alike, "
          "and in most classes one person took all photos, so the test score may be higher than on a new person's photos. "
          "The stress set (new photos, other places) is the honest check.")
    sys.exit(0)

test_names = [x.strip() for x in a.test.split(",") if x.strip()]
val_names = [x.strip() for x in a.val.split(",") if x.strip()]
if not test_names or not val_names:
    print("\nNo split written yet. Pick a test and a validation group, for example:")
    print("   python src\\make_split.py --by collector --test <name> --val <name>")
    print("A good choice: every class has photos from that group, and a group is not too small (see the table).")
    sys.exit(0)

key = a.by
allowed = set(m[key].astype(str))
for n in test_names + val_names:
    if n not in allowed:
        sys.exit(f"'{n}' is not a {key} in the metadata. Known: {sorted(allowed)}")
if set(test_names) & set(val_names):
    sys.exit("The same name is in both --test and --val.")


def assign(r):
    if str(r["session"]).upper() == "STRESS":
        return "stress"
    k = str(r[key])
    return "test" if k in test_names else "val" if k in val_names else "train"


m["split"] = m.apply(assign, axis=1)
m[["file", "class", "collector", "session", "split"]].to_csv(os.path.join(a.out, "splits.csv"), index=False)

tab = pd.crosstab(m["class"], m["split"]).reindex(columns=["train", "val", "test", "stress"], fill_value=0)
tab["total"] = tab.sum(axis=1)
tab.loc["TOTAL"] = tab.sum()
print("\nImages per class per split (put this in the report):")
print(tab.to_string())
print("\n  Markdown version:")
print("| class | " + " | ".join(tab.columns) + " |\n|" + "---|" * (len(tab.columns) + 1))
for idx, row in tab.iterrows():
    print(f"| {idx} | " + " | ".join(str(int(v)) for v in row) + " |")

bad = False
for sp in ["val", "test"]:
    for c in sorted(m["class"].unique()):
        n = int(tab.loc[c, sp]) if c in tab.index else 0
        if n < a.min_per_class:
            print(f"WARNING: class '{c}' has only {n} photos in {sp}. Choose a different {key} or share the classes better.")
            bad = True
share = tab.loc["test", "total"] if "test" in tab.index else None
print(f"\nSplit by {key}: test = {test_names}, val = {val_names}, rest = train.  Written: {os.path.join(a.out, 'splits.csv')}")
print("Class imbalance: compare the train column across classes; mention it and how you handle it (class weights).")
if not bad:
    print("Every class is present in val and test. Do not look at the test images until the final evaluation.")
