"""
export_onnx.py - turn a trained run into ONE small file for the app (model.onnx) + labels.json.

    python src/export_onnx.py --run runs/efficientnet_b0_finetune3_s0

The exported model takes a batch of RGB images, size x size, values 0..1, shape [N,3,S,S], and returns
class PROBABILITIES [N, n_classes] (normalisation and softmax are inside the model, so the app stays simple).

Writes into --out (default: export/):
    model.onnx      the model for the app
    labels.json     class names in output order, image size, and how to prepare an image
It also checks that the ONNX output matches the PyTorch output.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, help="run folder, e.g. runs/efficientnet_b0_finetune3_s0")
ap.add_argument("--out", default="export")
ap.add_argument("--opset", type=int, default=17)
a = ap.parse_args()

summ = json.load(open(os.path.join(a.run, "summary.json")))
args = summ["args"]
classes = summ["classes"]
size = int(args["size"])


class SmallCNN(nn.Module):
    def __init__(self, n_classes, drop):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, 24), block(24, 48), block(48, 96), block(96, 160))
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(160, n_classes)

    def forward(self, x):
        x = self.features(x).mean(dim=(2, 3))
        return self.fc(self.drop(x))


if args["model"] == "small_cnn":
    net = SmallCNN(len(classes), args["drop"])
else:
    import timm
    net = timm.create_model(args["model"], pretrained=False, num_classes=len(classes), drop_rate=args["drop"])
net.load_state_dict(torch.load(os.path.join(a.run, "best.pt"), map_location="cpu"))
net.eval()


class Wrapped(nn.Module):
    """0..1 RGB in -> probabilities out."""

    def __init__(self, m):
        super().__init__()
        self.m = m
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        return torch.softmax(self.m((x - self.mean) / self.std), dim=1)


model = Wrapped(net).eval()
os.makedirs(a.out, exist_ok=True)
path = os.path.join(a.out, "model.onnx")
dummy = torch.rand(1, 3, size, size)
kw = dict(input_names=["image"], output_names=["probs"], dynamic_axes={"image": {0: "batch"}, "probs": {0: "batch"}},
          opset_version=a.opset)
try:
    torch.onnx.export(model, dummy, path, dynamo=False, **kw)
except TypeError:                      # older torch has no 'dynamo' argument
    torch.onnx.export(model, dummy, path, **kw)

import onnxruntime as ort

sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
x = torch.rand(4, 3, size, size)
with torch.no_grad():
    ref = model(x).numpy()
got = sess.run(None, {"image": x.numpy()})[0]
diff = float(np.abs(ref - got).max())
print(f"ONNX vs PyTorch max difference: {diff:.2e}  ({'OK' if diff < 1e-3 else 'TOO BIG - do not use'})")
if diff >= 1e-3:
    sys.exit(1)

meta = {
    "classes": classes,
    "image_size": size,
    "input": "float32 [N,3,S,S], RGB, values 0..1 (divide the pixel values by 255). No mean/std needed: it is inside the model.",
    "resize": "squash the whole image to size x size (no cropping), bilinear; first apply the phone's EXIF rotation",
    "output": "float32 [N, n_classes] probabilities that sum to 1, same order as 'classes'",
    "confidence_threshold": None,
    "source_run": os.path.basename(os.path.normpath(a.run)),
    "val_macro_f1": summ.get("val_macro_f1"),
}
json.dump(meta, open(os.path.join(a.out, "labels.json"), "w"), indent=1)
print(f"Saved {path} ({os.path.getsize(path) / 1e6:.1f} MB) and labels.json")
print("Classes in output order:", classes)
