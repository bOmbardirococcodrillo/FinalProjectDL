"""
evaluate.py - test-set evaluation of the FINAL runs (the test photos were already used once, in the final runs).

    python src\\evaluate.py --runs "C:\\...\\results_final\\results\\runs_final"

It reads runs/*_final/{summary.json, test_preds.npz} (made by train_waste.py --eval-test) and writes into figures/:
    eval_per_class.csv / .md      precision, recall, F1 per class: mean +- std over the seeds
    eval_confusion_<run>.png      confusion matrix (counts and row-normalised) of the exported model
    eval_confusion_<run>.csv
    eval_top_confusions.csv       the most frequent confusions (true -> predicted) of the exported model
    eval_wrong_<run>.csv          EVERY wrong test prediction (for the error analysis; fill in the 'cause' column by hand)
    eval_wrong_<run>_page1.png    pictures of the wrong predictions (needs --images)
It does not change any model and never trains anything.
"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True, help="folder that contains the *_final run folders")
ap.add_argument("--pattern", default="*_final")
ap.add_argument("--splits", default="data/splits.csv")
ap.add_argument("--images", default="data/images", help="to draw the wrong predictions; use '' to skip")
ap.add_argument("--out", default="figures")
ap.add_argument("--export-run", default="", help="run used for the app; default = best validation macro-F1")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


def finish(fig, path):
    try:
        fig.tight_layout()
        fig.savefig(path, dpi=140)
        print("saved", path)
    except Exception as e:                      # e.g. matplotlib font cache problems: numbers are unaffected
        print(f"WARNING: could not draw {os.path.basename(path)} ({type(e).__name__}); the tables are unaffected.")
    plt.close(fig)


runs = sorted(glob.glob(os.path.join(a.runs, a.pattern)))
runs = [r for r in runs if os.path.exists(os.path.join(r, "test_preds.npz"))]
if not runs:
    raise SystemExit(f"No run with test_preds.npz found in {a.runs} (pattern {a.pattern}).")
info = {}
for r in runs:
    s = json.load(open(os.path.join(r, "summary.json")))
    d = np.load(os.path.join(r, "test_preds.npz"), allow_pickle=True)
    info[os.path.basename(r)] = {"summary": s, "prob": d["prob"], "y": d["y"], "files": d["files"]}
classes = json.load(open(os.path.join(runs[0], "summary.json")))["classes"]
K = len(classes)
names = list(info)
exp = a.export_run or max(names, key=lambda n: info[n]["summary"]["val_macro_f1"])
print(f"{len(names)} runs: {names}\nExported model (best validation macro-F1): {exp}\n")

# ---- overall
rows = []
for n in names:
    p = info[n]["prob"].argmax(1)
    y = info[n]["y"]
    rows.append({"run": n, "test_acc": accuracy_score(y, p), "test_macro_f1": f1_score(y, p, average="macro", labels=range(K), zero_division=0)})
ov = pd.DataFrame(rows)
print(ov.round(3).to_string(index=False))
print(f"mean +- std over seeds: test acc {ov.test_acc.mean():.3f} +- {ov.test_acc.std(ddof=1):.3f}, "
      f"macro-F1 {ov.test_macro_f1.mean():.3f} +- {ov.test_macro_f1.std(ddof=1):.3f}\n")

# ---- per-class precision / recall / F1, mean +- std over seeds
per = []
for n in names:
    p = info[n]["prob"].argmax(1)
    pr, rc, f1, sup = precision_recall_fscore_support(info[n]["y"], p, labels=range(K), zero_division=0)
    for k in range(K):
        per.append({"run": n, "class": classes[k], "precision": pr[k], "recall": rc[k], "f1": f1[k], "support": int(sup[k])})
per = pd.DataFrame(per)
g = per.groupby("class")
tab = pd.DataFrame({
    "precision": g.precision.mean(), "precision_std": g.precision.std(ddof=1),
    "recall": g.recall.mean(), "recall_std": g.recall.std(ddof=1),
    "f1": g.f1.mean(), "f1_std": g.f1.std(ddof=1), "support": g.support.first()}).reindex(classes)
tab.round(3).to_csv(os.path.join(a.out, "eval_per_class.csv"))
md = ["| class | precision | recall | F1 | support |", "|---|---|---|---|---|"]
for c, r in tab.iterrows():
    md.append(f"| {c} | {r.precision:.2f} ± {r.precision_std:.2f} | {r.recall:.2f} ± {r.recall_std:.2f} | {r.f1:.2f} ± {r.f1_std:.2f} | {int(r.support)} |")
open(os.path.join(a.out, "eval_per_class.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
print("Per-class results, mean ± std over the seeds:\n" + "\n".join(md) + "\n")

# ---- confusion matrix of the exported model
E = info[exp]
pe, ye = E["prob"].argmax(1), E["y"]
cm = confusion_matrix(ye, pe, labels=range(K))
pd.DataFrame(cm, index=[f"true_{c}" for c in classes], columns=[f"pred_{c}" for c in classes]).to_csv(os.path.join(a.out, f"eval_confusion_{exp}.csv"))
print(f"Confusion matrix of {exp} (rows = true, columns = predicted):")
print(pd.DataFrame(cm, index=classes, columns=classes).to_string() + "\n")
fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
for k, (m, title, fmt) in enumerate([(cm, "counts", "d"), (cm / cm.sum(1, keepdims=True).clip(1), "share of the true class", ".2f")]):
    im = ax[k].imshow(m, cmap="Blues")
    ax[k].set_xticks(range(K)); ax[k].set_yticks(range(K))
    ax[k].set_xticklabels(classes, rotation=45, ha="right"); ax[k].set_yticklabels(classes)
    ax[k].set_xlabel("predicted"); ax[k].set_ylabel("true"); ax[k].set_title(f"{exp}: {title}")
    for i in range(K):
        for j in range(K):
            ax[k].text(j, i, format(m[i, j], fmt), ha="center", va="center", color="white" if m[i, j] > m.max() / 2 else "black", fontsize=8)
finish(fig, os.path.join(a.out, f"eval_confusion_{exp}.png"))

# ---- most frequent confusions (exported model, and summed over all seeds)
def top_conf(c, n=5):
    out = [(classes[i], classes[j], int(c[i, j]), c[i, j] / max(c[i].sum(), 1)) for i in range(K) for j in range(K) if i != j and c[i, j] > 0]
    return sorted(out, key=lambda t: -t[2])[:n]


cm_all = sum(confusion_matrix(info[n]["y"], info[n]["prob"].argmax(1), labels=range(K)) for n in names)
tc = pd.DataFrame([{"model": exp, "true": t, "predicted": p, "count": c, "share_of_true_class": round(s, 3)} for t, p, c, s in top_conf(cm)] +
                  [{"model": f"sum of {len(names)} seeds", "true": t, "predicted": p, "count": c, "share_of_true_class": round(s, 3)} for t, p, c, s in top_conf(cm_all)])
tc.to_csv(os.path.join(a.out, "eval_top_confusions.csv"), index=False)
print("Most frequent confusions:\n" + tc.to_string(index=False) + "\n")

# ---- every wrong prediction of the exported model (for the error analysis)
conf = E["prob"].max(1)
wrong = np.where(pe != ye)[0]
w = pd.DataFrame({"file": E["files"][wrong], "true": [classes[i] for i in ye[wrong]], "predicted": [classes[i] for i in pe[wrong]],
                  "confidence": conf[wrong].round(3), "prob_of_true_class": E["prob"][wrong, ye[wrong]].round(3), "cause": ""})
w = w.sort_values("confidence", ascending=False)
w.to_csv(os.path.join(a.out, f"eval_wrong_{exp}.csv"), index=False)
print(f"{len(wrong)} wrong test predictions out of {len(ye)} ({100 * len(wrong) / len(ye):.0f}%). All listed in eval_wrong_{exp}.csv; "
      "fill in the 'cause' column (look-alike classes, small item, bad light, background, label noise ...) and count the causes.\n")

# ---- pictures of the wrong predictions
if a.images:
    sp = pd.read_csv(a.splits).set_index("file")
    per_page = 20
    for pg in range(0, len(w), per_page):
        chunk = w.iloc[pg:pg + per_page]
        fig, axs = plt.subplots(4, 5, figsize=(15, 13))
        for ax_ in axs.ravel():
            ax_.axis("off")
        for ax_, (_, r) in zip(axs.ravel(), chunk.iterrows()):
            try:
                ax_.imshow(Image.open(os.path.join(a.images, sp.loc[r.file, "class"], r.file)))
            except Exception:
                pass
            ax_.set_title(f"true {r['true']}\npred {r.predicted} ({r.confidence:.2f})", fontsize=8)
        finish(fig, os.path.join(a.out, f"eval_wrong_{exp}_page{pg // per_page + 1}.png"))
print("Done.")
