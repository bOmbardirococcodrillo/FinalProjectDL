"""
crosscheck_gui.py - label the 50 cross-check pictures quickly with the keyboard.

Run (by the SECOND person, not the one who took the photos), from the project root:
    python src\\crosscheck_gui.py

It shows data/crosscheck_images/c01.jpg ... one by one. Press a key to give the class:
    1 paper   2 plastic   3 metal   4 glass   5 electronics   6 organic   7 reject
    Backspace = go back one picture      Esc = save and quit
Answers are saved into data/crosscheck.csv after every key press, so you can stop and continue later.
When all are done run:   python src\\crosscheck.py --score
"""
import os
import sys
import tkinter as tk

import pandas as pd
from PIL import Image, ImageOps, ImageTk

SHEET = "data/crosscheck.csv"
PICS = "data/crosscheck_images"
CLASSES = ["paper", "plastic", "metal", "glass", "electronics", "organic", "reject"]

if not os.path.exists(SHEET):
    sys.exit(f"{SHEET} not found. Run: python src\\crosscheck.py --make")
df = pd.read_csv(SHEET, dtype=str).fillna("")
df["checker_label"] = df["checker_label"].str.strip().str.lower()
pos = next((i for i, v in enumerate(df["checker_label"]) if v == ""), 0)

root = tk.Tk()
root.title("Label cross-check")
root.configure(bg="#111")
info = tk.Label(root, text="", fg="white", bg="#111", font=("Segoe UI", 14))
info.pack(pady=6)
canvas = tk.Label(root, bg="#111")
canvas.pack()
help_ = tk.Label(root, text="1 paper   2 plastic   3 metal   4 glass   5 electronics   6 organic   7 reject      "
                            "Backspace = back    Esc = quit", fg="#9ca3af", bg="#111", font=("Segoe UI", 11))
help_.pack(pady=6)
state = {"pos": pos, "img": None}


def save():
    df.to_csv(SHEET, index=False)


def show():
    i = state["pos"]
    if i >= len(df):
        save()
        info.config(text="All done! Close this window and run: python src\\crosscheck.py --score")
        canvas.config(image="")
        return
    im = ImageOps.exif_transpose(Image.open(os.path.join(PICS, df.loc[i, "id"] + ".jpg"))).convert("RGB")
    im.thumbnail((900, 650))
    state["img"] = ImageTk.PhotoImage(im)
    canvas.config(image=state["img"])
    cur = df.loc[i, "checker_label"]
    info.config(text=f"{i + 1} / {len(df)}   {df.loc[i, 'id']}" + (f"   (current: {cur})" if cur else ""))


def on_key(e):
    if e.keysym == "Escape":
        save()
        root.destroy()
        return
    if e.keysym == "BackSpace":
        state["pos"] = max(0, state["pos"] - 1)
        show()
        return
    if e.char in "1234567" and e.char != "" and state["pos"] < len(df):
        df.loc[state["pos"], "checker_label"] = CLASSES[int(e.char) - 1]
        save()
        state["pos"] += 1
        show()


root.bind("<Key>", on_key)
show()
root.mainloop()
