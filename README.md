# Smart Waste-Sorting Assistant

Deep Learning (FMISB21502) final project, Vilnius Tech (VGTU).
A web app that takes a photo of one waste item and says which class it belongs to: top 3 classes with confidence, "unsure" when the model is not confident, and "not a recognised waste item" for things that are not waste.

**Team:** TeamX: Jonas, Mykhailo, Dmytro, Illia

> The app can be wrong. It is a course project, not an official sorting guide. Always follow your local bin rules.

---

## 1. Problem

- **Task:** image classification into 6 waste classes plus a reject class (7 outputs).
- **Classes:** electronics, glass, metal, organic, paper, plastic, reject ("other or not an item").
- **Not used:** the shared course dataset also has *Municipal* and *Uncertain_Review*. We dropped Municipal (no single look, no time to collect enough own photos). Uncertain_Review is a review pile, not a class.
- **Two ways to say "I don't know":** the reject class (for things that are not waste) and an "unsure" answer when the top probability is below a threshold chosen on the validation set.
- **Cost of a wrong answer:** the item may end up in the wrong bin. The app is a demonstration, so the on-screen disclaimer says it can be wrong.
- Class definitions and edge cases: [`docs/class_definitions.md`](docs/class_definitions.md).

## 2. Quick start (no training, CPU only)

The trained model is in the repository (`mod/model.onnx`). To run the app from a fresh clone:

```bash
git clone https://github.com/bOmbardirococcodrillo/FinalProjectDL.git
cd FinalProjectDL
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
python src/app.py
```

Then open the address printed in the terminal (Gradio normally uses http://127.0.0.1:7860) and upload a photo.

`requirements.txt` also installs PyTorch, which only training and Grad-CAM need. For the app alone, `pip install numpy pillow onnxruntime gradio` is enough.

Python 3.10 or newer. Tested with: TODO (add the version printed by `python --version` after the fresh-clone test).

## 3. Repository structure

```
.
├── README.md
├── requirements.txt
├── CONTRIBUTIONS.md          who did what
├── data/
│   ├── images/<class>/       all own photos for train / val / test (GPS removed)
│   ├── stress/<class>/       stress set: 56 new hard-condition photos (taken after tag dataset-v1)
│   ├── metadata*.csv         one row per photo: collector, device, location, lighting, session
│   ├── metadata_all.csv      all metadata merged
│   ├── splits.csv            file -> train / val / test / buffer
│   └── crosscheck*.csv       label cross-check of 50 random photos by a second person
├── src/
│   ├── prep_photos.py        convert, rotate, strip GPS, rename, write metadata
│   ├── make_split.py         split by contiguous blocks (or by collector / session)
│   ├── crosscheck.py, crosscheck_gui.py   label cross-check
│   ├── train_waste.py        small CNN and transfer learning (EfficientNet-B0)
│   ├── export_onnx.py        trained run -> model.onnx + labels.json
│   ├── evaluate.py           test metrics, confusion matrix, wrong predictions
│   ├── error_analysis_gui.py give each wrong photo a cause, then count
│   ├── threshold.py          "unsure" threshold from validation, coverage vs accuracy
│   ├── gradcam.py            Grad-CAM for 12 correct and 12 wrong test photos
│   ├── quantize.py           int8 versions, size / CPU latency / accuracy table
│   ├── evaluate_stress.py    scores the stress photos
│   └── app.py                Gradio app running model.onnx
├── mod/
│   ├── model.onnx            float32 model used by the app (16 MB)
│   ├── model_int8.onnx       int8 model (4.8 MB, not used in the app)
│   └── labels.json           class order, image size, confidence_threshold
├── experiments/
│   └── experiment_log.csv    every training run: settings, seed, validation metrics
├── figures/                  confusion matrices, tables, Grad-CAM, threshold curve, stress results
└── docs/
    ├── class_definitions.md
    ├── model_card.md
    └── report.pdf
```

## 4. Data

- All photos were taken by the team with phones. **No images from the web.** 1063 photos for the main dataset, at least 150 per class: electronics 158, glass 150, metal 150, organic 155, paper 150, plastic 150, reject 150.
- No faces or personal text in the photos. GPS data was removed (`prep_photos.py`). Original photos are not in the repository (`data/raw` is ignored).
- Shared photos from other teams (course shared folder) are not used and not committed. Own and shared photos are kept apart in `metadata.csv` (`source` column).
- **Label cross-check:** a second person labelled 50 random photos without seeing our labels: 4 disagreements, all edge cases. The original labels were kept.
- **Split:** each class was photographed by one person and there was no time to reshoot, so a split by collector was not possible. We split by **contiguous blocks in shooting order** (60/20/20 per class, 3-photo buffer between blocks): train 617, validation 170, test 192, buffer 84. Neighbouring photos can look alike, and the test score is probably too optimistic. The stress set is the more honest check.
- **Stress set:** 56 new photos (8 per class) in new places and hard conditions, taken after the dataset was frozen (git tag `dataset-v1`). Used only for scoring.
- **Shortcut check:** a model that sees only a 4 x 4 grid of average colours reaches validation macro-F1 0.264 (chance 0.143).
- Images per class per split: TODO (run the command below and paste the table here).

```bash
python -c "import pandas as pd; s=pd.read_csv('data/splits.csv'); t=pd.crosstab(s['class'],s['split']); print('| Class | '+' | '.join(t.columns)+' |'); print('|---|'+'---|'*len(t.columns)); [print(f'| {i} | '+' | '.join(str(v) for v in r)+' |') for i,r in t.iterrows()]"
```

The stress set has 8 photos per class.

## 5. How to reproduce

Fixed random seeds: **0, 1, 2**. Training was done on a free Kaggle GPU (T4); the commands are the same on any GPU. The training runs (`runs/`, with `best.pt` and prediction files) are not in the repository because of their size, so steps 5 to 8 need them; the results of those steps are in `figures/`. Steps 1, 2, 9 and 10 can be run from a clone.

```bash
# 1. prepare photos (once per class and session; --start keeps file names unique)
python src/prep_photos.py --src data/raw/paper --out data/images/paper --metadata data/metadata.csv --team "TeamX" --name "Jonas" --category Paper --device iPhone --location "..." --lighting daylight --session S1

# 2. split (contiguous blocks), then the label cross-check
python src/make_split.py --mode blocks
python src/crosscheck.py --make
python src/crosscheck_gui.py            # the SECOND person labels the 50 photos
python src/crosscheck.py --score

# 3. baseline and transfer learning, 3 seeds each (seed = 0, 1, 2)
python src/train_waste.py --model small_cnn --seed 0
python src/train_waste.py --model efficientnet_b0 --mode frozen --seed 0
python src/train_waste.py --model efficientnet_b0 --mode finetune --unfreeze 3 --seed 0

# 4. ablations (hypotheses are written in the report); exact settings of every run are in experiments/experiment_log.csv
python src/train_waste.py --model efficientnet_b0 --mode finetune --unfreeze 3 --aug none   --tag _aug_none      # augmentation
python src/train_waste.py --model efficientnet_b0 --mode finetune --unfreeze 3 --aug strong --tag _aug_strong
python src/train_waste.py --model efficientnet_b0 --mode finetune --unfreeze 1 --tag _u1                         # fine-tuning depth
python src/train_waste.py --model efficientnet_b0 --mode finetune --unfreeze 5 --tag _u5
python src/train_waste.py --model efficientnet_b0 --mode finetune --unfreeze 1 --size 320 --tag _sz320           # image size
python src/train_waste.py --model efficientnet_b0 --mode finetune --unfreeze 3 --size 384 --tag _sz384

# 5. final model: chosen on validation only; the test set is evaluated ONCE here (seeds 0, 1, 2)
python src/train_waste.py --model efficientnet_b0 --mode finetune --unfreeze 1 --size 320 --seed 0 --eval-test --tag _final

# 6. export to ONNX (seed with the best validation macro-F1: seed 0)
python src/export_onnx.py --run runs/efficientnet_b0_finetune1_s0_final --out mod

# 7. test results, error analysis, "unsure" threshold, Grad-CAM
python src/evaluate.py --runs runs
python src/error_analysis_gui.py
python src/threshold.py --run runs/efficientnet_b0_finetune1_s0_final --labels mod/labels.json --write
python src/gradcam.py --run runs/efficientnet_b0_finetune1_s0_final

# 8. quantization table (needs data/images and mod/model.onnx; can run from a clone)
python src/quantize.py

# 9. stress set (can run from a clone)
python src/evaluate_stress.py

# 10. the app (CPU only)
python src/app.py
```

## 6. Results

Seeds 0, 1, 2, mean ± std. The test set was used once, in the final runs.

| Set | Accuracy | Macro-F1 |
|---|---|---|
| **Test** (192 photos) | 0.554 ± 0.015 | **0.545 ± 0.017** |
| **Stress** (56 photos, exported model) | 0.500 | 0.460 |

Chance level: 0.143. With 56 photos the stress accuracy has an uncertainty of about ±13 points.

Baseline against transfer learning and the ablations (validation, mean ± std over 3 seeds): TODO (run the command below and paste the table here).

```bash
python -c "import pandas as pd; l=pd.read_csv('experiments/experiment_log.csv'); l=l[~l.run.str.contains('smoke')]; l['config']=l.run.str.replace(r'_s\d+','',regex=True); print(l.groupby('config')[['val_acc','val_macro_f1']].agg(['mean','std']).round(3).to_string())"
```

**Confidence threshold ("unsure"):** 0.90, chosen on validation (lowest threshold with accuracy ≥ 0.75 on answered photos and coverage ≥ 0.30).

| Set | Answered | Accuracy on answered |
|---|---|---|
| Validation | 46% | 0.756 |
| Test | 42% | 0.787 |
| Stress | 27% | 0.600 |

**Quantization (CPU, ONNX Runtime, one image at a time):**

| Model | Size (MB) | Median latency (ms) | Test acc | Test macro-F1 |
|---|---|---|---|---|
| ONNX float32 (used in the app) | 16.0 | 10.6 | 0.562 | 0.553 |
| ONNX int8 (Percentile, Conv only) | 4.8 | 17.9 | 0.557 | 0.554 |

The int8 model is smaller but slower, scores lower on validation (0.527 against 0.594) and changes 28% of the answers, so the app uses float32.

More: per-class table, confusion matrix, error analysis, Grad-CAM and the threshold curves are in [`docs/report.pdf`](docs/report.pdf) and `figures/`.

## 7. Documentation

- Model card: [`docs/model_card.md`](docs/model_card.md)
- Class definitions: [`docs/class_definitions.md`](docs/class_definitions.md)
- Report: [`docs/report.pdf`](docs/report.pdf)
- Experiment log: [`experiments/experiment_log.csv`](experiments/experiment_log.csv)
- Contributions: [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md)

## 8. Limitations

- One photographer per class, split by blocks in shooting order: the test score is probably too optimistic.
- Small validation and test sets (about 27 photos per class), so per-class numbers move a lot.
- Weak classes: metal (F1 0.36), plastic (0.34) and reject (0.31). Metal looks like glass, transparent plastic looks like glass, and reject has no common look.
- On the stress set, paper failed (0 of 8 correct), although it was the best class on test.
- The confidence is not a reliable chance of being right: 17 of the 84 wrong test photos have confidence 0.9 or more, and the threshold lets them pass.
- Not for real sorting decisions, hazardous waste (batteries, chemicals) or photos with several items.

Details: [`docs/model_card.md`](docs/model_card.md).

## 9. Use of AI assistants

We used an AI coding assistant (Claude, by Anthropic) during the project for help with: the first versions of the helper scripts (photo preparation, split, training, export, evaluation, Grad-CAM, quantization), Kaggle and Git instructions, and explanations of the results. The team took the photos, ran all training and evaluation, checked the outputs, labelled the error causes by hand, and is responsible for the code and results. Every team member can explain the code in this repository.
