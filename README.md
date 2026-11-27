# Smart Waste-Sorting Assistant

Deep Learning (FMISB21502) final project, Vilnius Tech.
A web app that takes a photo of a waste item and recommends the right bin. It answers "unsure" when it is not confident.

**Team:** [team name] — [member 1], [member 2], [member 3], [member 4]

> The app can be wrong. It is a study project, not an official sorting guide. Always follow your local bin rules.

---

## 1. Problem

- **Task:** image classification into 7 waste classes + 1 reject class.
- **Classes:** Paper, Plastic, Metal, Glass, Electronics (e-waste), Organic, Municipal (general waste), Reject ("other or not an item").
- **Who it is for:** [e.g. students in Vilnius who are unsure which bin to use].
- **Cost of a wrong answer:** [e.g. item ends up in the wrong bin; low harm, but a wrong answer on electronics or batteries is worse].
- Class definitions and edge cases: see [`docs/class_definitions.md`](docs/class_definitions.md).

## 2. Repository structure

```
.
├── README.md
├── requirements.txt
├── data/
│   ├── metadata.csv          one row per image (collector, device, location, lighting, class, session)
│   ├── splits.csv            which image is in train / val / test
│   └── images/               photos (not committed if too large, see section 3)
├── src/
│   ├── prep_photos.py        convert, rename, strip GPS, write metadata
│   ├── make_split.py         split by collector / session
│   ├── train.py              baseline CNN + transfer learning
│   ├── evaluate.py           metrics, confusion matrix, stress set
│   ├── gradcam.py
│   ├── export_onnx.py        ONNX export + quantization
│   └── app.py                Gradio / FastAPI app
├── experiments/
│   └── experiment_log.csv    every run: config, seed, validation metrics, time
├── docs/
│   ├── class_definitions.md
│   ├── model_card.md
│   └── report.pdf
└── CONTRIBUTIONS.md
```

(Update this tree to match what is really in the repo.)

## 3. Data

- All main-dataset photos were taken by the team. **No images were downloaded from the web.**
- Photos from the course shared folder (other teams) are marked `source = shared` in `metadata.csv` and are **not** committed to this repository (course use only, not for public redistribution).
- No faces or personal information appear in any photo. GPS data was removed (`prep_photos.py`).
- Label cross-check: a second member re-checked 50 random images and changed **[N]** labels.
- Images per class per split:

| Class | Train | Val | Test | Stress |
|---|---|---|---|---|
| Paper | | | | |
| Plastic | | | | |
| Metal | | | | |
| Glass | | | | |
| Electronics | | | | |
| Organic | | | | |
| Municipal | | | | |
| Reject | | | | |

- Split rule: by collector / session, never by random image. Test set = [which person or session]. Validation = [which sessions].
- Class imbalance and how it was handled: [fill in].

## 4. Setup

Python [3.x]. All commands run from the repository root.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

Fixed random seeds: `0, 1, 2`.

## 5. Reproduce

```bash
# 1. prepare photos (once per class and session)
python src/prep_photos.py --src <raw folder> --out data/images/paper --team <Team> --name <Name> --category Paper --session S1

# 2. split by collector / session
python src/make_split.py

# 3. train (baseline CNN, transfer learning), 3 seeds each
python src/train.py --model small_cnn --seed 0
python src/train.py --model <backbone> --frozen --seed 0
python src/train.py --model <backbone> --finetune --seed 0

# 4. evaluate on the held-out test set (run once, at the end)
python src/evaluate.py --run <run folder>

# 5. export to ONNX and quantize
python src/export_onnx.py --run <run folder>

# 6. run the app (CPU only)
python src/app.py
```

(Replace these with the real commands once the code exists.)

## 6. Results

| Model | Val acc | Val macro-F1 | Test acc | Test macro-F1 | Seeds |
|---|---|---|---|---|---|
| Small CNN (scratch) | | | | | 3 |
| Pretrained, frozen | | | | | 3 |
| Pretrained, fine-tuned | | | | | 3 |

Mean ± spread over 3 seeds. Ablations, confusion matrix, stress-set results, Grad-CAM, confidence threshold and error analysis: see [`docs/report.pdf`](docs/report.pdf).

Quantization comparison:

| Model | Size (MB) | CPU latency (ms, median of 50+) | Test acc | Test macro-F1 |
|---|---|---|---|---|
| ONNX float32 | | | | |
| ONNX quantized | | | | |

## 7. Documentation

- Model card: [`docs/model_card.md`](docs/model_card.md)
- Report: [`docs/report.pdf`](docs/report.pdf)
- Experiment log: [`experiments/experiment_log.csv`](experiments/experiment_log.csv)
- Contributions: [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md)

## 8. Limitations

[Known failure cases, what the app cannot do, what data is missing. Be honest.]

## 9. Use of AI assistants

[Required disclosure. State which AI coding assistant(s) were used, for what (for example: helper scripts, code review, explanations), and that the team understands and can explain all code.]
