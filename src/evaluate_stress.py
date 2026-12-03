"""
evaluate_stress.py - score the STRESS photos (new, hard-condition photos taken after the dataset was frozen).

    python src\\evaluate_stress.py

Reads  data/stress/<class>/*.jpg   (class = folder name, same names as in data/images)
       mod/model.onnx and mod/labels.json (classes, image size, confidence_threshold)
       data/metadata_stress.csv    (optional: used for the breakdown by lighting / collector / location)
The model is only used to PREDICT. Nothing is trained or tuned on these photos, and the threshold is the one chosen on validation.

Writes into figures/:
    stress_summary.md            accuracy, macro-F1, per class, unsure rate at the threshold, comparison with the test set
    stress_predictions.csv       every photo: true, predicted, top-3, confidence, unsure?
    stress_confusion.png / .csv  confusion matrix
    stress_wrong_page1.png       the wrong photos as pictures
"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

ap = argparse.ArgumentParser()
ap.add_argument("--stress", default="data/stress")
ap.add_argument("--model", default="mod/model.onnx")
ap.add_argument("--labels", default="mod/labels.json")
ap.add_argument("--metadata", default="data/metadata_stress.csv")
ap.add_argument("--out", default="figures")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

meta = json.load(open(a.labels, encoding="utf-8"))
classes, S, thr = meta["classes"], int(meta["image_size"]), meta.get("confidence_threshold")
K = len(classes)
sess = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])
inp = sess.get_inputs()[0].name

rows = []
for c in classes:
    for f in sorted(glob.glob(os.path.join(a.stress, c, "*.*"))):
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            rows.append((c, f))
if not rows:
    raise SystemExit(f"No photos found in {a.stress}/<class>/. Expected e.g. {a.stress}/paper/xxx.jpg")


def load(p):
    im = ImageOps.exif_transpose(Image.open(p)).convert("RGB").resize((S, S), Image.BILINEAR)
    return (np.array(im).astype(np.float32) / 255.0).transpose(2, 0, 1)


X = np.stack([load(p) for _, p in rows])
prob = np.concatenate([sess.run(None, {inp: X[i:i + 16]})[0] for i in range(0, len(X), 16)])
y = np.array([classes.index(c) for c, _ in rows])
pred, conf = prob.argmax(1), prob.max(1)
top3 = np.argsort(-prob, 1)[:, :3]
unsure = conf < thr if thr is not None else np.zeros(len(y), bool)

df = pd.DataFrame({"file": [os.path.basename(p) for _, p in rows], "path": [p for _, p in rows], "true": [classes[i] for i in y],
                   "predicted": [classes[i] for i in pred], "confidence": conf.round(3),
                   "top3": [" / ".join(f"{classes[j]} {prob[i, j]:.2f}" for j in top3[i]) for i in range(len(y))],
                   "unsure": unsure, "correct": pred == y})
if os.path.exists(a.metadata):
    m = pd.read_csv(a.metadata)
    df = df.merge(m[["file"] + [c for c in ["collector", "device", "location", "lighting"] if c in m.columns]], on="file", how="left")
df.drop(columns="path").to_csv(os.path.join(a.out, "stress_predictions.csv"), index=False)

n = len(y)
acc = accuracy_score(y, pred)
mf1 = f1_score(y, pred, average="macro", labels=range(K), zero_division=0)
out = [f"# Stress set results\n", f"{n} photos, model {os.path.basename(a.model)}, threshold {thr}\n",
       f"- accuracy **{acc:.3f}**, macro-F1 **{mf1:.3f}** (test set of the same model: accuracy 0.562, macro-F1 0.553)"]
if n < 50:
    out.append(f"- WARNING: only {n} photos; the project asks for at least 50.")
if thr is not None:
    ans = ~unsure
    out.append(f"- with the threshold {thr}: {int(ans.sum())} of {n} photos answered (coverage {ans.mean():.2f}), "
               f"accuracy on the answered photos {(pred[ans] == y[ans]).mean() if ans.any() else float('nan'):.3f}, {int(unsure.sum())} photos get 'unsure'")
out.append(f"- wrong with confidence >= 0.9: {int(((pred != y) & (conf >= 0.9)).sum())} of {int((pred != y).sum())} wrong photos")
pr, rc, f1, sup = precision_recall_fscore_support(y, pred, labels=range(K), zero_division=0)
out += ["", "| class | precision | recall | F1 | photos |", "|---|---|---|---|---|"]
out += [f"| {classes[k]} | {pr[k]:.2f} | {rc[k]:.2f} | {f1[k]:.2f} | {int(sup[k])} |" for k in range(K)]
for col in ["lighting", "collector", "location"]:
    if col in df.columns and df[col].notna().any():
        g = df.groupby(col).agg(photos=("correct", "size"), accuracy=("correct", "mean")).round(3)
        out += ["", f"By {col}:", "", "| " + col + " | photos | accuracy |", "|---|---|---|"] + [f"| {i} | {int(r.photos)} | {r.accuracy:.2f} |" for i, r in g.iterrows()]
cm = confusion_matrix(y, pred, labels=range(K))
pd.DataFrame(cm, index=[f"true_{c}" for c in classes], columns=[f"pred_{c}" for c in classes]).to_csv(os.path.join(a.out, "stress_confusion.csv"))
conf_pairs = sorted([(classes[i], classes[j], int(cm[i, j])) for i in range(K) for j in range(K) if i != j and cm[i, j]], key=lambda t: -t[2])[:5]
out += ["", "Most frequent confusions (true -> predicted): " + ", ".join(f"{t}->{p} ({c})" for t, p, c in conf_pairs)]
open(os.path.join(a.out, "stress_summary.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))

fig, ax = plt.subplots(figsize=(6.5, 5.5))
ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(K)); ax.set_yticks(range(K))
ax.set_xticklabels(classes, rotation=45, ha="right"); ax.set_yticklabels(classes)
ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title("Stress set: confusion matrix")
for i in range(K):
    for j in range(K):
        ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
wrong = np.where(pred != y)[0][:20]
try:
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "stress_confusion.png"), dpi=140)
    plt.close(fig)
    if len(wrong):
        fig, axs = plt.subplots(4, 5, figsize=(15, 13))
        for ax_ in axs.ravel():
            ax_.axis("off")
        for ax_, i in zip(axs.ravel(), wrong):
            ax_.imshow(ImageOps.exif_transpose(Image.open(rows[i][1])))
            ax_.set_title(f"true {classes[y[i]]}\npred {classes[pred[i]]} ({conf[i]:.2f})", fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "stress_wrong_page1.png"), dpi=120)
        plt.close(fig)
    print(f"saved the figures and tables into {a.out}/")
except Exception as e:
    print(f"WARNING: could not draw a figure ({type(e).__name__}); the tables are unaffected.")
