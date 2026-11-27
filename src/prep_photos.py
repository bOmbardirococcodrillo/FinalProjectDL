"""
prep_photos.py - get a folder of phone photos ready for the shared drive.

For every photo in --src it:
  * converts to JPG (HEIC works too if pillow-heif is installed),
  * fixes the iPhone "rotated" tag so the picture is really upright,
  * removes ALL hidden data (GPS, date, phone model) - the saved JPG has no EXIF,
  * shrinks it so the longest side is at most --max-side pixels (default 2048),
  * renames it  TeamName_StudentName_Category_Number.jpg,
  * adds one row per photo to metadata.csv (for YOUR dataset, not for the shared drive),
  * warns about very blurry photos (it still copies them, you decide).

Your original photos are never changed. Results go to --out.

Example (Windows, PowerShell):
  python -m pip install pillow numpy pillow-heif
  python prep_photos.py --src "C:\\DLPRO\\waste\\raw_paper" --out "C:\\DLPRO\\waste\\ready" ^
      --team "TeamX" --name "Illia" --category Paper ^
      --device iPhone --location "dorm kitchen" --lighting daylight --session S1

Run it once per class / per session. Use --start 101 if you already used numbers 1..100.
"""
import argparse
import csv
import os
import re
import sys

import numpy as np
from PIL import Image, ImageOps

try:  # optional: lets Pillow open .heic files
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIC_OK = True
except Exception:
    HEIC_OK = False

EXT = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".bmp"}
COLUMNS = ["file", "class", "collector", "device", "location", "lighting", "session", "item_id", "source", "original_name", "sharpness"]


def sharpness(img):
    """Variance of a simple Laplacian on a small grey copy. Low = blurry."""
    g = np.asarray(ImageOps.grayscale(img).resize((512, 512)), dtype=np.float32)
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())


def clean(s):
    return re.sub(r"[^\w\- ]", "", s).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder with the original photos")
    ap.add_argument("--out", required=True, help="folder for the renamed copies (created if missing)")
    ap.add_argument("--team", required=True)
    ap.add_argument("--name", required=True, help="student name used in the file name")
    ap.add_argument("--category", required=True, help="Paper, Plastic, Metal, Glass, Electronics, Organic, Municipal, Reject")
    ap.add_argument("--start", type=int, default=1, help="first number (default 1)")
    ap.add_argument("--max-side", type=int, default=2048)
    ap.add_argument("--quality", type=int, default=92)
    ap.add_argument("--device", default="iPhone")
    ap.add_argument("--location", default="")
    ap.add_argument("--lighting", default="")
    ap.add_argument("--session", default="S1", help="one place + one day/time = one session")
    ap.add_argument("--source", default="own", help="own or shared")
    ap.add_argument("--blur-below", type=float, default=30.0, help="warn if sharpness is below this")
    ap.add_argument("--metadata", default=None, help="metadata.csv path (default: <out>/metadata.csv)")
    a = ap.parse_args()

    team, name, cat = clean(a.team), clean(a.name), clean(a.category)
    files = sorted(f for f in os.listdir(a.src) if os.path.splitext(f)[1].lower() in EXT)
    if not files:
        sys.exit(f"No photos found in {a.src}")
    heic = [f for f in files if f.lower().endswith((".heic", ".heif"))]
    if heic and not HEIC_OK:
        sys.exit(f"{len(heic)} HEIC photos found but pillow-heif is not installed.\n"
                 "Run:  python -m pip install pillow-heif   (or set iPhone Camera -> Formats -> Most Compatible)")

    os.makedirs(a.out, exist_ok=True)
    meta_path = a.metadata or os.path.join(a.out, "metadata.csv")
    new_file = not os.path.exists(meta_path)
    done, blurry, bad = 0, [], []
    n = a.start
    with open(meta_path, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new_file:
            w.writerow(COLUMNS)
        for f in files:
            out_name = f"{team}_{name}_{cat}_{n:03d}.jpg"
            out_path = os.path.join(a.out, out_name)
            if os.path.exists(out_path):
                sys.exit(f"{out_name} already exists in {a.out}. Use --start with a higher number.")
            try:
                with Image.open(os.path.join(a.src, f)) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB")   # upright + drops colour-mode surprises
                    im.thumbnail((a.max_side, a.max_side))
                    sh = sharpness(im)
                    im.save(out_path, "JPEG", quality=a.quality)       # no exif= argument -> no GPS, no date, no model
            except Exception as e:
                bad.append((f, type(e).__name__))
                continue
            if sh < a.blur_below:
                blurry.append((out_name, sh))
            w.writerow([out_name, cat.lower(), name, a.device, a.location, a.lighting, a.session, "", a.source, f, f"{sh:.0f}"])
            n += 1
            done += 1

    print(f"Done: {done} photos -> {a.out}")
    print(f"Names: {team}_{name}_{cat}_{a.start:03d}.jpg ... {team}_{name}_{cat}_{n - 1:03d}.jpg")
    print(f"Metadata rows added to: {meta_path}  (item_id left empty: fill it in if you shot the same item several times)")
    if blurry:
        print(f"\nPossibly blurry ({len(blurry)}), look at these and delete the bad ones (also delete the CSV row):")
        for nm, s in blurry:
            print(f"  {nm}  sharpness {s:.0f}")
    if bad:
        print(f"\nCould not read {len(bad)} file(s):")
        for f, e in bad:
            print(f"  {f}  ({e})")
    print("\nReminder: before uploading, look through the ready photos once more for faces and personal text (letters, labels).")


if __name__ == "__main__":
    main()
