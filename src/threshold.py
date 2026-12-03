"""
threshold.py - choose the confidence threshold ("unsure" answer) on the VALIDATION photos, then report it on test.

    python src\\threshold.py --run "C:\\...\\runs_final\\efficientnet_b0_finetune1_s0_final" --labels mod\\labels.json --write

Rule (decided on validation only):
    answer only if the top probability >= threshold, otherwise say "unsure".
    Pick the LOWEST threshold whose accuracy on the answered photos is >= --target
    while still answering at least --min-coverage of the photos.
    If no threshold reaches the target, take the best accuracy that still keeps the minimum coverage (and say so).

Writes into figures/: threshold_table_val.csv/.md, threshold_table_test.csv/.md, threshold_curve.png.
With --write it also puts the chosen number into labels.json ("confidence_threshold").
The test table is only REPORTED: the threshold is never tuned on test.
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, help="run folder with val_preds.npz (and test_preds.npz)")
ap.add_argument("--labels", default="mod/labels.json")
ap.add_argument("--target", type=float, default=0.75, help="wanted accuracy on the answered photos")
ap.add_argument("--min-coverage", type=float, default=0.30, help="at least this share of photos must still get an answer")
ap.add_argument("--out", default="figures")
ap.add_argument("--write", action="store_true", help="write the chosen threshold into labels.json")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

grid = np.round(np.arange(0.0, 0.96, 0.05), 2)


def table(path):
    d = np.load(path, allow_pickle=True)
    prob, y = d["prob"], d["y"]
    conf, pred = prob.max(1), prob.argmax(1)
    rows = []
    for t in grid:
        ans = conf >= t
        n = int(ans.sum())
        rows.append({"threshold": t, "answered": n, "unsure": len(y) - n, "coverage": n / len(y),
                     "accuracy_on_answered": float((pred[ans] == y[ans]).mean()) if n else float("nan")})
    return pd.DataFrame(rows), len(y)


def to_md(df):
    out = ["| threshold | answered | unsure | coverage | accuracy on answered |", "|---|---|---|---|---|"]
    for _, r in df.iterrows():
        acc = "-" if np.isnan(r.accuracy_on_answered) else f"{r.accuracy_on_answered:.3f}"
        out.append(f"| {r.threshold:.2f} | {int(r.answered)} | {int(r.unsure)} | {r.coverage:.2f} | {acc} |")
    return "\n".join(out) + "\n"


val, nv = table(os.path.join(a.run, "val_preds.npz"))
ok = val[(val.coverage >= a.min_coverage) & (val.accuracy_on_answered >= a.target)]
if len(ok):
    thr = float(ok.threshold.min())
    print(f"Chosen threshold {thr:.2f}: validation accuracy on answered photos >= {a.target:.2f} with coverage >= {a.min_coverage:.2f}.")
else:
    keep = val[val.coverage >= a.min_coverage]
    thr = float(keep.loc[keep.accuracy_on_answered.idxmax(), "threshold"])
    print(f"WARNING: no threshold reaches accuracy {a.target:.2f} with coverage >= {a.min_coverage:.2f}. "
          f"Took the best accuracy that keeps the coverage: {thr:.2f}. Say this in the report.")

val.round(3).to_csv(os.path.join(a.out, "threshold_table_val.csv"), index=False)
open(os.path.join(a.out, "threshold_table_val.md"), "w", encoding="utf-8").write(to_md(val))
print(f"\nVALIDATION ({nv} photos): coverage vs accuracy\n" + to_md(val))

tables = {"validation": val}
test_path = os.path.join(a.run, "test_preds.npz")
if os.path.exists(test_path):
    te, nt = table(test_path)
    te.round(3).to_csv(os.path.join(a.out, "threshold_table_test.csv"), index=False)
    open(os.path.join(a.out, "threshold_table_test.md"), "w", encoding="utf-8").write(to_md(te))
    r0, r1 = te[te.threshold == 0.0].iloc[0], te[np.isclose(te.threshold, thr)].iloc[0]
    print(f"TEST ({nt} photos), reported only (threshold NOT tuned on test): coverage vs accuracy\n" + to_md(te))
    print(f"On test: without a threshold accuracy {r0.accuracy_on_answered:.3f} (all photos answered); "
          f"with threshold {thr:.2f}: {r1.accuracy_on_answered:.3f} on the {int(r1.answered)} answered photos "
          f"(coverage {r1.coverage:.2f}, {int(r1.unsure)} photos get 'unsure').")
    tables["test"] = te

fig, ax = plt.subplots(figsize=(6.5, 4.5))
for name, df in tables.items():
    ax.plot(df.coverage, df.accuracy_on_answered, marker="o", ms=3, label=name)
ax.axvline(a.min_coverage, color="grey", ls=":", lw=1)
ax.axhline(a.target, color="grey", ls=":", lw=1)
ax.set_xlabel("coverage (share of photos that get an answer)")
ax.set_ylabel("accuracy on answered photos")
ax.set_title(f"Coverage vs accuracy (chosen threshold {thr:.2f}, from validation)")
ax.legend()
try:
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "threshold_curve.png"), dpi=140)
    print("saved", os.path.join(a.out, "threshold_curve.png"))
except Exception as e:
    print(f"WARNING: could not draw the figure ({type(e).__name__}); the tables are unaffected.")

if a.write:
    meta = json.load(open(a.labels, encoding="utf-8"))
    meta["confidence_threshold"] = thr
    json.dump(meta, open(a.labels, "w", encoding="utf-8"), indent=1)
    print(f"Wrote confidence_threshold = {thr:.2f} into {a.labels}")
