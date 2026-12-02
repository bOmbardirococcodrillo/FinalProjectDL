"""
train_waste.py - baseline CNN from scratch + transfer learning (frozen / partial fine-tuning) for the waste classes.

Reads data/splits.csv (made by make_split.py) and the images in data/images/<class>/<file>.
Only 'train' and 'val' photos are used for training and every decision. The TEST photos are never touched
unless you add --eval-test (do that ONCE, at the very end, for the final model).

Examples (PowerShell, from the project root):
  # 1) baseline: small CNN trained from scratch
  python src\\train_waste.py --model small_cnn --seed 0
  # 2) transfer learning, backbone frozen (only the new classifier head is trained)
  python src\\train_waste.py --model efficientnet_b0 --mode frozen --seed 0
  # 3) transfer learning, partial fine-tuning: last 3 blocks unfrozen
  python src\\train_waste.py --model efficientnet_b0 --mode finetune --unfreeze 3 --seed 0
  # 3 seeds:
  foreach ($s in 0,1,2) { python src\\train_waste.py --model small_cnn --seed $s }

Ablation flags (change ONE thing at a time):
  --aug none|basic|strong     --drop 0.3   --wd 1e-4   --sched cosine|step|const
  --unfreeze N                --size 160|224   --class-weights

Every run is added to experiments/experiment_log.csv (configuration, seed, validation metrics, time).
Run files: runs/<name>/{best.pt, log.csv, val_preds.npz, summary.json}  (+ test_preds.npz with --eval-test)
"""
import argparse
import csv
import json
import math
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, f1_score

p = argparse.ArgumentParser()
p.add_argument("--splits", default="data/splits.csv")
p.add_argument("--images", default="data/images")
p.add_argument("--model", default="small_cnn", help="small_cnn or any timm model, e.g. efficientnet_b0, mobilenetv3_large_100, resnet18")
p.add_argument("--mode", default="scratch", choices=["scratch", "frozen", "finetune"],
               help="scratch = random weights (small_cnn); frozen = pretrained, train head only; finetune = pretrained, unfreeze last N blocks")
p.add_argument("--unfreeze", type=int, default=3, help="finetune: how many of the last blocks to unfreeze")
p.add_argument("--size", type=int, default=224)
p.add_argument("--epochs", type=int, default=20)
p.add_argument("--bs", type=int, default=32)
p.add_argument("--lr", type=float, default=1e-3, help="for finetune the backbone gets lr/10")
p.add_argument("--wd", type=float, default=1e-4)
p.add_argument("--drop", type=float, default=0.3)
p.add_argument("--aug", default="basic", choices=["none", "basic", "strong"])
p.add_argument("--sched", default="cosine", choices=["cosine", "step", "const"])
p.add_argument("--class-weights", action="store_true")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--tag", default="", help="added to the run name, e.g. _aug_none")
p.add_argument("--no-pretrained", action="store_true")
p.add_argument("--eval-test", action="store_true", help="ALSO evaluate the test set. Use once, for the final model only.")
p.add_argument("--bn-train", action="store_true",
               help="old behaviour: batch-norm of frozen layers keeps updating (usually worse). Default: frozen layers keep their BN statistics")
p.add_argument("--force", action="store_true")
p.add_argument("--cache", default="cache")
p.add_argument("--log", default="experiments/experiment_log.csv")
p.add_argument("--max-train", type=int, default=0, help="debug: use only N training images")
a = p.parse_args()

if a.model == "small_cnn":
    a.mode = "scratch"
elif a.mode == "scratch" and not a.no_pretrained:
    a.mode = "finetune"
name = f"{a.model}_{a.mode}" + (f"{a.unfreeze}" if a.mode == "finetune" else "") + f"_s{a.seed}{a.tag}"
run_dir = os.path.join("runs", name)
if os.path.exists(os.path.join(run_dir, "summary.json")) and not a.force and not a.eval_test:
    sys.exit(f"{name} is already finished (summary.json exists). Use --force to redo it.")
os.makedirs(run_dir, exist_ok=True)

random.seed(a.seed)
np.random.seed(a.seed)
torch.manual_seed(a.seed)
torch.cuda.manual_seed_all(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Run {name} on {dev}")

# ------------------------------------------------------------------ data
df = pd.read_csv(a.splits)
df = df[df["split"].isin(["train", "val", "test"])].reset_index(drop=True)
classes = sorted(df["class"].unique())
cidx = {c: i for i, c in enumerate(classes)}
df["y"] = df["class"].map(cidx)


def load_arrays(size):
    """All images resized to size x size (squashed), cached as one uint8 array. Index follows the df order."""
    os.makedirs(a.cache, exist_ok=True)
    key = os.path.join(a.cache, f"waste_{size}_{len(df)}.npy")
    names = os.path.join(a.cache, f"waste_{size}_{len(df)}.txt")
    want = "\n".join(df["file"])
    if os.path.exists(key) and os.path.exists(names) and open(names, encoding="utf-8").read() == want:
        return np.load(key)
    print(f"Reading and resizing {len(df)} images to {size}px (once, then cached)...")
    arr = np.zeros((len(df), size, size, 3), np.uint8)
    for i, r in enumerate(df.itertuples()):
        im = ImageOps.exif_transpose(Image.open(os.path.join(a.images, r._2, r.file))).convert("RGB")
        arr[i] = np.asarray(im.resize((size, size), Image.BILINEAR))
    np.save(key, arr)
    open(names, "w", encoding="utf-8").write(want)
    return arr


X = load_arrays(a.size)
y = df["y"].values
tr = np.where(df["split"] == "train")[0]
va = np.where(df["split"] == "val")[0]
te = np.where(df["split"] == "test")[0]
if a.max_train:
    tr = tr[: a.max_train]
print(f"train {len(tr)}  val {len(va)}  test {len(te)} (test is not used unless --eval-test)  classes: {classes}")

MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


def to_tensor(idx):
    x = torch.from_numpy(X[idx]).to(dev).permute(0, 3, 1, 2).float() / 255.0
    return x


def augment(x, level):
    """Simple GPU augmentation. basic = flips, small rotation/zoom/shift. strong = + colour jitter + blur-free noise."""
    if level == "none":
        return x
    b = x.shape[0]
    flip = (torch.rand(b, device=dev) < 0.5).float() * 2 - 1
    ang = (torch.rand(b, device=dev) * 2 - 1) * math.radians(15 if level == "basic" else 30)
    sc = 1 + (torch.rand(b, device=dev) * 2 - 1) * (0.10 if level == "basic" else 0.25)
    tx = (torch.rand(b, device=dev) * 2 - 1) * (0.05 if level == "basic" else 0.15)
    ty = (torch.rand(b, device=dev) * 2 - 1) * (0.05 if level == "basic" else 0.15)
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos * flip, -sin, tx], 1), torch.stack([sin * flip, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)
    if level == "strong":
        br = 1 + (torch.rand(b, 1, 1, 1, device=dev) * 2 - 1) * 0.35
        ct = 1 + (torch.rand(b, 1, 1, 1, device=dev) * 2 - 1) * 0.35
        m = x.mean(dim=(1, 2, 3), keepdim=True)
        x = ((x - m) * ct + m) * br
        x = x + torch.randn_like(x) * 0.02
        x = x.clamp(0, 1)
    return x


# ------------------------------------------------------------------ models
class SmallCNN(nn.Module):
    """4 conv blocks (conv-BN-ReLU x2, pool) + global average pooling + dropout + linear. About 0.3M parameters."""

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


def build():
    n = len(classes)
    if a.model == "small_cnn":
        return SmallCNN(n, a.drop)
    import timm
    m = timm.create_model(a.model, pretrained=not a.no_pretrained, num_classes=n, drop_rate=a.drop)
    if a.mode in ("frozen", "finetune"):
        for q in m.parameters():
            q.requires_grad = False
        head = m.get_classifier()
        for q in head.parameters():
            q.requires_grad = True
        if a.mode == "finetune":
            if not hasattr(m, "blocks"):
                sys.exit(f"{a.model} has no .blocks to unfreeze; use efficientnet_b0 or mobilenetv3_large_100.")
            for blk in list(m.blocks)[-a.unfreeze:]:
                for q in blk.parameters():
                    q.requires_grad = True
            for extra in ("conv_head", "bn2"):
                if hasattr(m, extra):
                    for q in getattr(m, extra).parameters():
                        q.requires_grad = True
    return m


model = build().to(dev)
n_total = sum(q.numel() for q in model.parameters())
n_train = sum(q.numel() for q in model.parameters() if q.requires_grad)
print(f"parameters: {n_total / 1e6:.2f}M total, {n_train / 1e6:.2f}M trainable")

head_ids = {id(q) for q in (model.fc.parameters() if a.model == "small_cnn" else model.get_classifier().parameters())}
body = [q for q in model.parameters() if q.requires_grad and id(q) not in head_ids]
head = [q for q in model.parameters() if q.requires_grad and id(q) in head_ids]
groups = [{"params": head, "lr": a.lr}]
if body:
    groups.append({"params": body, "lr": a.lr if a.mode == "scratch" else a.lr / 10})
opt = torch.optim.AdamW(groups, weight_decay=a.wd)
base_lrs = [g["lr"] for g in opt.param_groups]

weights = None
if a.class_weights:
    cnt = np.bincount(y[tr], minlength=len(classes)).astype(float)
    weights = torch.tensor(cnt.sum() / (len(classes) * cnt), dtype=torch.float32, device=dev)
    print("class weights:", np.round(weights.cpu().numpy(), 2))
loss_fn = nn.CrossEntropyLoss(weight=weights)
scaler = torch.amp.GradScaler(enabled=(dev == "cuda"))
steps_per_epoch = math.ceil(len(tr) / a.bs)


def set_lr(epoch, step):
    if a.sched == "const":
        f = 1.0
    elif a.sched == "step":
        f = 0.1 ** (epoch // max(1, a.epochs // 3))
    else:
        t = (epoch + step / steps_per_epoch) / a.epochs
        warm = min(1.0, (epoch + step / steps_per_epoch + 1e-9) / 1.0)      # 1 epoch warm-up
        f = 0.5 * (1 + math.cos(math.pi * t)) * warm
    for g, b in zip(opt.param_groups, base_lrs):
        g["lr"] = b * f


@torch.no_grad()
def predict(idx):
    model.eval()
    out = []
    for i in range(0, len(idx), 64):
        x = (to_tensor(idx[i:i + 64]) - MEAN) / STD
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(dev == "cuda")):
            out.append(F.softmax(model(x).float(), 1).cpu().numpy())
    return np.concatenate(out)


def metrics(idx, prob):
    pred = prob.argmax(1)
    return accuracy_score(y[idx], pred), f1_score(y[idx], pred, average="macro", labels=list(range(len(classes))), zero_division=0)


# ------------------------------------------------------------------ train
t0 = time.time()
best = {"f1": -1, "epoch": -1, "acc": 0}
log_rows = []
for ep in range(a.epochs):
    model.train()
    if a.mode in ("frozen", "finetune") and not a.bn_train:
        for mod in model.modules():            # frozen layers must not change their batch-norm statistics
            if isinstance(mod, nn.modules.batchnorm._BatchNorm) and not any(q.requires_grad for q in mod.parameters(recurse=False)):
                mod.eval()
    perm = np.random.permutation(tr)
    tl, nb = 0.0, 0
    for s in range(steps_per_epoch):
        bi = perm[s * a.bs:(s + 1) * a.bs]
        if len(bi) < 2:
            continue
        set_lr(ep, s)
        x = augment(to_tensor(bi), a.aug)
        x = (x - MEAN) / STD
        yb = torch.from_numpy(y[bi]).to(dev)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(dev == "cuda")):
            loss = loss_fn(model(x).float(), yb)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        tl += loss.item()
        nb += 1
    pv = predict(va)
    vacc, vf1 = metrics(va, pv)
    log_rows.append({"epoch": ep + 1, "train_loss": tl / max(nb, 1), "val_acc": vacc, "val_macro_f1": vf1})
    star = ""
    if vf1 > best["f1"]:
        best = {"f1": vf1, "epoch": ep + 1, "acc": vacc}
        torch.save(model.state_dict(), os.path.join(run_dir, "best.pt"))
        np.savez(os.path.join(run_dir, "val_preds.npz"), prob=pv, y=y[va], files=df["file"].values[va])
        star = "  <- best"
    print(f"epoch {ep + 1:2d}/{a.epochs}  loss {tl / max(nb, 1):.3f}  val acc {vacc:.3f}  val macro-F1 {vf1:.3f}{star}")
secs = time.time() - t0
pd.DataFrame(log_rows).to_csv(os.path.join(run_dir, "log.csv"), index=False)

summary = {"name": name, "args": vars(a), "classes": classes, "best_epoch": best["epoch"], "val_acc": best["acc"],
           "val_macro_f1": best["f1"], "train_seconds": round(secs), "params_total": n_total, "params_trainable": n_train}

if a.eval_test:
    model.load_state_dict(torch.load(os.path.join(run_dir, "best.pt"), map_location=dev))
    pt = predict(te)
    tacc, tf1 = metrics(te, pt)
    np.savez(os.path.join(run_dir, "test_preds.npz"), prob=pt, y=y[te], files=df["file"].values[te])
    summary.update({"test_acc": tacc, "test_macro_f1": tf1})
    print(f"\nTEST (used once): acc {tacc:.3f}  macro-F1 {tf1:.3f}")
json.dump(summary, open(os.path.join(run_dir, "summary.json"), "w"), indent=1)

os.makedirs(os.path.dirname(a.log), exist_ok=True)
new = not os.path.exists(a.log)
with open(a.log, "a", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    if new:
        w.writerow(["run", "model", "mode", "unfreeze", "aug", "drop", "wd", "lr", "sched", "class_weights", "size", "epochs",
                    "seed", "best_epoch", "val_acc", "val_macro_f1", "train_seconds", "params_trainable"])
    w.writerow([name, a.model, a.mode, a.unfreeze if a.mode == "finetune" else "", a.aug, a.drop, a.wd, a.lr, a.sched,
                a.class_weights, a.size, a.epochs, a.seed, best["epoch"], f"{best['acc']:.4f}", f"{best['f1']:.4f}", round(secs),
                n_train])
print(f"\nDone in {secs / 60:.1f} min. Best epoch {best['epoch']}: val acc {best['acc']:.3f}, val macro-F1 {best['f1']:.3f}")
print(f"Logged to {a.log}")
