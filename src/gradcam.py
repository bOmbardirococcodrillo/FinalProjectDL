"""
gradcam.py - Grad-CAM pictures: where does the model look? 12 correct and 12 wrong TEST photos (at least 10 each are required).

    python src\\gradcam.py --run "C:\\...\\runs_final\\efficientnet_b0_finetune1_s0_final"

Needs in the run folder: best.pt, summary.json, test_preds.npz.  Photos are read from data/images/<class>/<file>.
It never trains anything. Output in figures/:
    gradcam_correct.png      12 correctly classified photos (spread over the classes)
    gradcam_wrong.png        12 wrongly classified photos (spread over the true classes)
    gradcam_samples.csv      which photos were used; fill the 'looked_at' column by hand (object / background / both / unclear)

Red = the places that pushed the model towards the PREDICTED class. The photo is shown as the model sees it
(whole image squashed to size x size). The photos are chosen with a fixed seed, not hand-picked.
"""
import argparse
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--images", default="data/images")
ap.add_argument("--out", default="figures")
ap.add_argument("--n", type=int, default=12, help="photos per group (correct / wrong), at least 10")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

summ = json.load(open(os.path.join(a.run, "summary.json")))
args, classes = summ["args"], summ["classes"]
S = int(args["size"])
if args["model"] == "small_cnn":
    raise SystemExit("gradcam.py is written for the timm (EfficientNet) model.")
net = timm.create_model(args["model"], pretrained=False, num_classes=len(classes), drop_rate=args["drop"])
net.load_state_dict(torch.load(os.path.join(a.run, "best.pt"), map_location="cpu"))
net.eval()

store = {}


def fwd_hook(m, i, o):
    store["act"] = o
    o.register_hook(lambda g: store.__setitem__("grad", g))


net.bn2.register_forward_hook(fwd_hook)      # last feature map, before pooling and the classifier

d = np.load(os.path.join(a.run, "test_preds.npz"), allow_pickle=True)
prob, y, files = d["prob"], d["y"], d["files"]
pred, conf = prob.argmax(1), prob.max(1)
rng = np.random.default_rng(a.seed)


def pick(idx, by, n):
    """take photos round-robin over the classes in `by`, random inside a class (fixed seed)"""
    groups = {}
    for i in rng.permutation(idx):
        groups.setdefault(by[i], []).append(i)
    out = []
    while len(out) < min(n, len(idx)):
        for k in sorted(groups):
            if groups[k] and len(out) < n:
                out.append(groups[k].pop())
    return out


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def cam_for(i):
    im = ImageOps.exif_transpose(Image.open(os.path.join(a.images, classes[y[i]], str(files[i])))).convert("RGB").resize((S, S), Image.BILINEAR)
    x = ((torch.from_numpy(np.array(im)).permute(2, 0, 1).float().unsqueeze(0) / 255.0) - MEAN) / STD
    net.zero_grad()
    with torch.enable_grad():
        logits = net(x)
        c = int(logits.argmax(1))
        logits[0, c].backward()
    w = store["grad"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * store["act"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(S, S), mode="bilinear", align_corners=False)[0, 0].detach().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return np.asarray(im), cam, c


rows = []
mismatch = 0
for name, idx in [("correct", np.where(pred == y)[0]), ("wrong", np.where(pred != y)[0])]:
    chosen = pick(idx, y, a.n)
    if len(chosen) < 10:
        print(f"WARNING: only {len(chosen)} {name} photos available (10 are required).")
    ncol = 4
    nrow = math.ceil(len(chosen) / ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(4 * ncol, 4.3 * nrow))
    for ax in np.atleast_1d(axs).ravel():
        ax.axis("off")
    for ax, i in zip(np.atleast_1d(axs).ravel(), chosen):
        im, cam, c = cam_for(i)
        mismatch += int(c != pred[i])
        ax.imshow(im)
        ax.imshow(cam, cmap="jet", alpha=0.45)
        ax.set_title(f"true {classes[y[i]]} -> pred {classes[c]} ({conf[i]:.2f})", fontsize=9)
        rows.append({"group": name, "file": str(files[i]), "true": classes[y[i]], "predicted": classes[c], "confidence": round(float(conf[i]), 3), "looked_at": ""})
    fig.suptitle(f"Grad-CAM, {name} test predictions (red = evidence for the predicted class)", fontsize=12)
    try:
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, f"gradcam_{name}.png"), dpi=120)
        print("saved", os.path.join(a.out, f"gradcam_{name}.png"))
    except Exception as e:
        print(f"WARNING: could not draw gradcam_{name}.png ({type(e).__name__})")
    plt.close(fig)

if mismatch:
    print(f"NOTE: for {mismatch} photos the model run here predicts another class than test_preds.npz (small numeric differences "
          "or the wrong --run folder). The pictures show the class predicted here.")
pd.DataFrame(rows).to_csv(os.path.join(a.out, "gradcam_samples.csv"), index=False)
print(f"saved {a.out}/gradcam_samples.csv  ({len(rows)} photos). Look at the pictures and fill 'looked_at' (object / background / both / unclear), then count.")
