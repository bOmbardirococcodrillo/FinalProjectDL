"""
quantize.py - ONNX Runtime quantization + the size / CPU-latency / accuracy table.

    python src\\quantize.py

Reads  mod/model.onnx (float32), mod/labels.json, data/splits.csv, data/images.
Tries several int8 versions (static quantization with different calibration settings + dynamic quantization).
Calibration uses TRAIN photos only (never val/test): 105 for MinMax, 21 for Percentile/Entropy (they keep all activations in memory).
The static variant with the best VALIDATION macro-F1 is saved as mod/model_int8.onnx (chosen on validation, not on test).
Writes figures/quantization_table.csv / .md   columns: size (MB), median and 95th-percentile CPU latency for ONE image (ms),
    validation macro-F1, test accuracy, test macro-F1, share of test photos with the same answer as float32.
The test photos are only PREDICTED. Everything runs on the CPU.
If no int8 model keeps the accuracy, keep float32 for the app and report the table as it is.
"""
import argparse
import json
import os
import platform
import shutil
import tempfile
import time

import numpy as np
import onnxruntime as ort
import pandas as pd
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_dynamic,
                                      quantize_static)
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, f1_score

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="mod/model.onnx")
ap.add_argument("--labels", default="mod/labels.json")
ap.add_argument("--splits", default="data/splits.csv")
ap.add_argument("--images", default="data/images")
ap.add_argument("--out-model", default="mod/model_int8.onnx")
ap.add_argument("--out", default="figures")
ap.add_argument("--calib-per-class", type=int, default=15, help="train photos per class for MinMax calibration")
ap.add_argument("--calib-hist-per-class", type=int, default=3, help="same for Percentile/Entropy; they keep every activation in memory, so few photos")
ap.add_argument("--n-latency", type=int, default=100, help="single-image runs for the latency (at least 50)")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

meta = json.load(open(a.labels, encoding="utf-8"))
classes, S = meta["classes"], int(meta["image_size"])
K = len(classes)
sp = pd.read_csv(a.splits)


def load(row):
    im = ImageOps.exif_transpose(Image.open(os.path.join(a.images, row["class"], row["file"]))).convert("RGB").resize((S, S), Image.BILINEAR)
    return (np.array(im).astype(np.float32) / 255.0).transpose(2, 0, 1)


def load_split(name):
    d = sp[sp.split == name].reset_index(drop=True)
    return np.stack([load(r) for _, r in d.iterrows()]), np.array([classes.index(c) for c in d["class"]])


Xte, yte = load_split("test")
Xva, yva = load_split("val")
print(f"{len(yte)} test and {len(yva)} validation photos loaded, input {Xte.shape[1:]}")


class Calib(CalibrationDataReader):
    def __init__(self, name, per_class):
        tr = sp[sp.split == "train"]
        pick = pd.concat([g.sample(min(per_class, len(g)), random_state=a.seed) for _, g in tr.groupby("class")])
        self.it = iter([{name: load(r)[None]} for _, r in pick.iterrows()])

    def get_next(self):
        return next(self.it, None)


def predict(path, X):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    return np.concatenate([sess.run(None, {name: X[i:i + 16]})[0] for i in range(0, len(X), 16)])


def latency(path):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    for i in range(5):
        sess.run(None, {name: Xte[i % len(Xte)][None]})
    ts = []
    for i in range(max(a.n_latency, 50)):
        x = Xte[i % len(Xte)][None]
        t = time.perf_counter()
        sess.run(None, {name: x})
        ts.append((time.perf_counter() - t) * 1000)
    return float(np.median(ts)), float(np.percentile(ts, 95))


# ---- build the int8 models
tmp = tempfile.mkdtemp()
name = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"]).get_inputs()[0].name
src = a.model
try:                                             # recommended clean-up step before static quantization
    from onnxruntime.quantization.shape_inference import quant_pre_process
    src = os.path.join(tmp, "pre.onnx")
    quant_pre_process(a.model, src)
except Exception as e:
    print(f"(pre-processing skipped: {type(e).__name__}: {e})")
    src = a.model

static_cfg = {                                   # name -> (calibration method, operator types to quantize, calibration photos per class)
    "int8 static (MinMax, all ops)": (CalibrationMethod.MinMax, None, a.calib_per_class),
    "int8 static (Percentile, Conv only)": (CalibrationMethod.Percentile, ["Conv"], a.calib_hist_per_class),
    "int8 static (Entropy, Conv only)": (CalibrationMethod.Entropy, ["Conv"], a.calib_hist_per_class),
}
variants, kinds = {"float32": a.model}, {"float32": "float32"}
for k, (cm, ops, npc) in static_cfg.items():
    p = os.path.join(tmp, f"{len(variants)}.onnx")
    try:
        print(f"quantizing: {k} ...")
        quantize_static(src, p, Calib(name, npc), quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8,
                        weight_type=QuantType.QInt8, per_channel=True, calibrate_method=cm, op_types_to_quantize=ops)
        variants[k], kinds[k] = p, "static"
    except Exception as e:
        print(f"WARNING: {k} failed: {type(e).__name__}: {e}")
dyn = os.path.join(tmp, "dyn.onnx")
try:
    quantize_dynamic(a.model, dyn, weight_type=QuantType.QUInt8)
    predict(dyn, Xte[:2])                                  # does it load and run on this machine?
    variants["int8 dynamic"], kinds["int8 dynamic"] = dyn, "dynamic"
except Exception as e:
    print(f"(dynamic quantization not usable here, left out of the table: {type(e).__name__})")

# ---- measure
ref, rows = None, []
for k, p in variants.items():
    pred = predict(p, Xte).argmax(1)
    if ref is None:
        ref = pred
    pv = predict(p, Xva).argmax(1)
    med, p95 = latency(p)
    rows.append({"model": k, "size_MB": round(os.path.getsize(p) / 1e6, 1), "latency_median_ms": round(med, 1), "latency_p95_ms": round(p95, 1),
                 "val_macro_f1": round(f1_score(yva, pv, average="macro", labels=range(K), zero_division=0), 3),
                 "test_acc": round(accuracy_score(yte, pred), 3),
                 "test_macro_f1": round(f1_score(yte, pred, average="macro", labels=range(K), zero_division=0), 3),
                 "same_answer_as_float32": round(float((pred == ref).mean()), 3)})
    print("measured", k)
t = pd.DataFrame(rows)

st = t[[kinds[m] == "static" for m in t.model]]
if len(st):
    best = st.loc[st.val_macro_f1.idxmax(), "model"]
    os.makedirs(os.path.dirname(a.out_model) or ".", exist_ok=True)
    shutil.copy(variants[best], a.out_model)
    print(f"\nBest static int8 on VALIDATION: {best}  -> saved as {a.out_model}")

t.to_csv(os.path.join(a.out, "quantization_table.csv"), index=False)
md = ["| model | size (MB) | latency median (ms) | latency p95 (ms) | val macro-F1 | test acc | test macro-F1 | same answer as float32 |",
      "|---|---|---|---|---|---|---|---|"]
md += [f"| {r.model} | {r.size_MB} | {r.latency_median_ms} | {r.latency_p95_ms} | {r.val_macro_f1} | {r.test_acc} | {r.test_macro_f1} | {r.same_answer_as_float32} |"
       for r in t.itertuples()]
open(os.path.join(a.out, "quantization_table.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n" + "\n".join(md))
print(f"\nLatency: one image at a time, {max(a.n_latency, 50)} runs after warm-up, CPU only, ONNX Runtime {ort.__version__}, "
      f"{platform.processor() or platform.machine()}, {os.cpu_count()} logical cores.")
print(f"saved {a.out}/quantization_table.csv and .md")
