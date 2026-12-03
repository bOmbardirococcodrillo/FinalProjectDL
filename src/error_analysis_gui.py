"""
error_analysis_gui.py - go through EVERY wrong test photo and pick the cause with one key.

Run from the project root (after evaluate.py):
    python src\\error_analysis_gui.py

It opens figures/eval_wrong_<run>.csv, shows each wrong photo with "true -> predicted (confidence)",
and you press ONE key for the main cause:

    1 look-alike material      (e.g. metal looks like glass, plastic looks like glass)
    2 reject vs electronics    (non-waste object that looks like electronics, or the reverse)
    3 small / far item         (the object is tiny in the picture)
    4 glare / reflection       (shiny surface, light spots)
    5 bad light / blur         (dark, overexposed, blurry)
    6 cluttered background     (background or other things confuse the model)
    7 unclear object           (several objects, cut off, hard to say what it is)
    8 label noise              (the true label itself looks wrong or is an edge case)
    9 other

    Backspace = back one photo      Esc = save and quit      (answers are saved after every key)

When all photos are done (or any time with  python src\\error_analysis_gui.py --count ) it prints and saves the
counted causes: figures/error_causes.csv and figures/error_causes.md  -> use them in the report.
"""
import argparse
import glob
import os
import sys

import pandas as pd

CAUSES = ["look-alike material", "reject vs electronics", "small / far item", "glare / reflection",
          "bad light / blur", "cluttered background", "unclear object", "label noise", "other"]

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="", help="default: the only figures/eval_wrong_*.csv")
ap.add_argument("--images", default="data/images")
ap.add_argument("--out", default="figures")
ap.add_argument("--count", action="store_true", help="only count the causes, no window")
a = ap.parse_args()

path = a.csv
if not path:
    found = [p for p in glob.glob(os.path.join(a.out, "eval_wrong_*.csv"))]
    if len(found) != 1:
        sys.exit(f"Expected exactly one figures/eval_wrong_*.csv, found {len(found)}. Use --csv <file>.")
    path = found[0]
df = pd.read_csv(path, dtype=str).fillna("")
df["cause"] = df["cause"].str.strip()


def count():
    done = df[df.cause != ""]
    print(f"\n{len(done)} of {len(df)} wrong photos have a cause.")
    if done.empty:
        return
    c = done.cause.value_counts().rename_axis("cause").reset_index(name="count")
    c["share"] = (c["count"] / len(done)).round(2)
    c.to_csv(os.path.join(a.out, "error_causes.csv"), index=False)
    md = ["| cause | count | share |", "|---|---|---|"] + [f"| {r.cause} | {r['count']} | {r.share:.0%} |" for _, r in c.iterrows()]
    open(os.path.join(a.out, "error_causes.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))
    print("\nWhich confusion pairs have which cause (true -> predicted):")
    print(pd.crosstab(done["true"] + " -> " + done["predicted"], done["cause"]).to_string())
    print(f"\nsaved {a.out}/error_causes.csv and error_causes.md")


if a.count:
    count()
    sys.exit()

import tkinter as tk

from PIL import Image, ImageOps, ImageTk

pos = next((i for i, v in enumerate(df["cause"]) if v == ""), len(df))
root = tk.Tk()
root.title("Error analysis")
root.configure(bg="#111")
info = tk.Label(root, text="", fg="white", bg="#111", font=("Segoe UI", 14))
info.pack(pady=6)
canvas = tk.Label(root, bg="#111")
canvas.pack()
keys = "    ".join(f"{i + 1} {c}" for i, c in enumerate(CAUSES))
tk.Label(root, text=keys, fg="#9ca3af", bg="#111", font=("Segoe UI", 10), wraplength=1000).pack(pady=4)
tk.Label(root, text="Backspace = back     Esc = save and quit", fg="#9ca3af", bg="#111", font=("Segoe UI", 10)).pack()
state = {"pos": pos, "img": None}


def save():
    df.to_csv(path, index=False)


def show():
    i = state["pos"]
    if i >= len(df):
        save()
        info.config(text="All done! Close this window. The counts are printed in the terminal.")
        canvas.config(image="")
        return
    r = df.loc[i]
    try:
        im = ImageOps.exif_transpose(Image.open(os.path.join(a.images, r["true"], r["file"]))).convert("RGB")
        im.thumbnail((900, 620))
        state["img"] = ImageTk.PhotoImage(im)
        canvas.config(image=state["img"], text="")
    except Exception as e:
        canvas.config(image="", text=f"cannot open {r['file']}: {e}", fg="white")
    cur = f"   (current: {r['cause']})" if r["cause"] else ""
    info.config(text=f"{i + 1} / {len(df)}   true: {r['true']}   ->   predicted: {r['predicted']} (confidence {r['confidence']}){cur}")


def on_key(e):
    if e.keysym == "Escape":
        save()
        root.destroy()
        return
    if e.keysym == "BackSpace":
        state["pos"] = max(0, state["pos"] - 1)
        show()
        return
    if e.char and e.char in "123456789" and state["pos"] < len(df):
        df.loc[state["pos"], "cause"] = CAUSES[int(e.char) - 1]
        save()
        state["pos"] += 1
        show()


root.bind("<Key>", on_key)
show()
root.mainloop()
save()
count()
