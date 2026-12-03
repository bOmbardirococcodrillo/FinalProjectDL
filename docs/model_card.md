# Model card: Smart Waste-Sorting Assistant

Course project, Deep Learning (FMISB21502), VGTU. Authors: Jonas, Mykhailo, Dmytro, Illia.

## Model details

- **Task:** classify one photo into 7 outputs: electronics, glass, metal, organic, paper, plastic, reject (not a waste item). The class order in the model output is the order in `mod/labels.json`.
- **Architecture:** EfficientNet-B0 (timm, pretrained on ImageNet), fine-tuned. Only the last block and the classifier are trained (`--unfreeze 1`); the earlier layers stay frozen.
- **Input:** RGB photo, whole image squashed to 320 x 320 (no crop), values 0..1. Normalisation and softmax are inside the exported model.
- **Training settings:** AdamW, learning rate 0.001, weight decay 0.0001, dropout 0.3, cosine schedule with 1 warm-up epoch, 20 epochs, basic augmentation (flip, rotation, scale, shift), best epoch chosen by validation macro-F1. Seeds 0, 1 and 2.
- **Exported model:** `mod/model.onnx` (16.0 MB, ONNX Runtime, CPU), from the run `efficientnet_b0_finetune1_s0_final` (the seed with the best validation macro-F1). A smaller `mod/model_int8.onnx` (4.8 MB) exists but is not used in the app.
- **Version:** final, December 2026. Dataset tag `dataset-v1`.

## Intended use

A demonstration of a waste-sorting helper for a course. A person takes a photo of one item and gets the top 3 classes with their confidence, or "unsure", or "not a recognised waste item".

**Out of scope:** real sorting decisions, hazardous waste (batteries, chemicals, medicine), safety-relevant use, photos with several items, any use outside the conditions listed below.

## Data

- **1063 own photos**, taken by the four team members with phones, at least 150 per class: electronics 158, glass 150, metal 150, organic 155, paper 150, plastic 150, reject 150. No web images. No faces or personal text; GPS removed.
- **Metadata** for every photo: collector, device, location, lighting, session.
- **Split:** train 617, validation 170, test 192, buffer 84 (3 photos between blocks). Because each class was photographed by one person and there was no time to reshoot, the split is by **contiguous blocks in shooting order** (60/20/20), not by collector.
- **Label cross-check:** a second person labelled 50 random photos; 4 disagreements, all edge cases, labels kept.
- **Stress set:** 56 new photos (8 per class), taken after the dataset was frozen, in new places and hard conditions, by one person. Used only for scoring.
- **Shortcut check:** a model that sees only a 4 x 4 grid of average colours reaches validation macro-F1 0.264 (chance 0.143), so the background carries some signal.

## Performance

The test set was used once, in the final runs (3 seeds, mean ± std).

| Set | Accuracy | Macro-F1 |
|---|---|---|
| Validation (exported run) | - | 0.594 |
| **Test** (192 photos, 3 seeds) | 0.554 ± 0.015 | **0.545 ± 0.017** |
| Test, exported run (seed 0) | 0.562 | 0.553 |
| **Stress** (56 photos) | 0.500 | 0.460 |

Chance level is 0.143. With 56 photos the stress accuracy has an uncertainty of about ±13 points.

Per class on the test set (mean ± std over 3 seeds):

| Class | Precision | Recall | F1 | Photos |
|---|---|---|---|---|
| electronics | 0.51 ± 0.07 | 0.61 ± 0.11 | 0.55 ± 0.05 | 29 |
| glass | 0.54 ± 0.01 | 0.85 ± 0.16 | 0.66 ± 0.06 | 27 |
| metal | 0.49 ± 0.04 | 0.28 ± 0.02 | 0.36 ± 0.01 | 27 |
| organic | 0.90 ± 0.09 | 0.65 ± 0.11 | 0.76 ± 0.11 | 28 |
| paper | 0.86 ± 0.04 | 0.84 ± 0.09 | 0.85 ± 0.04 | 27 |
| plastic | 0.40 ± 0.04 | 0.30 ± 0.04 | 0.34 ± 0.04 | 27 |
| reject | 0.29 ± 0.06 | 0.33 ± 0.04 | 0.31 ± 0.05 | 27 |

Per class on the stress set: electronics F1 0.64, glass 0.71, metal 0.36, organic 0.57, **paper 0.00**, plastic 0.46, reject 0.47.

**Most frequent confusions on the test set:** reject → electronics (15), metal → glass (11), plastic → electronics (6).

## The "unsure" answer

The app answers only if the top probability is at least **0.90** (`confidence_threshold` in `mod/labels.json`). The threshold was chosen on the validation set only: the lowest value with at least 75% accuracy on the answered photos and at least 30% coverage.

| Set | Answered | Accuracy on answered |
|---|---|---|
| Validation | 46% | 0.756 |
| Test | 42% | 0.787 |
| Stress | 27% | 0.600 |

The other photos get "unsure". Confident mistakes still pass: 17 of the 84 wrong test photos have confidence 0.9 or more, and 6 of the 15 answered stress photos are wrong.

## Speed and size

| Model | Size | Median CPU time per image | Test macro-F1 |
|---|---|---|---|
| float32 (used) | 16.0 MB | 10.6 ms | 0.553 |
| int8, Percentile calibration, Conv layers only | 4.8 MB | 17.9 ms | 0.554 |

Measured on an AMD CPU with 12 logical cores, ONNX Runtime, one image at a time. The int8 model changes 28% of the answers compared with float32, scores lower on validation (0.527 against 0.594) and is slower, so the app uses float32.

## Known limits and failure modes

- **One photographer per class.** The test photos come from the same people and places as the training photos, so the test score is probably too optimistic. The stress set is the more honest estimate.
- **Small evaluation sets.** About 27 photos per class in validation and test, so per-class numbers move a lot.
- **Weak classes:** metal (F1 0.36), plastic (0.34) and reject (0.31). Metal and glass look alike (shiny, reflective), transparent plastic looks like glass, and the reject class has no common look, so reject photos are often called electronics or plastic.
- **Paper failed on the stress set** (0 of 8), although it was the best class on test. The model probably relies on how the training paper photos looked.
- **Error causes on the 84 wrong test photos:** look-alike classes 36%, hard or ambiguous photo (unclear object, bad light, glare) 45%, label noise 4%, other 15%.
- **Grad-CAM** on 12 correct and 12 wrong test photos shows the model mostly looking at the object (10 of 12 correct, 7 of 12 wrong); the background or both appear in 4 of 12 wrong photos against 1 of 12 correct. This is an indication, not a measurement.
- **Overconfidence:** the confidence is not a reliable chance of being right, especially when conditions change.
- Items that are small in the picture lose detail at 320 x 320.

## Ethics and privacy

All photos are our own. We removed GPS data and checked for faces and personal text. Shared photos from other teams, if used, are for the course only and are not redistributed. The photos in the repository are our own photos only.

## How to run

See the README for the exact commands and fixed seeds. In short: `src/train_waste.py` trains, `src/export_onnx.py` exports, `src/evaluate.py`, `src/threshold.py`, `src/gradcam.py`, `src/quantize.py` and `src/evaluate_stress.py` produce the results in `figures/`, and the web app in `src/app.py` runs `mod/model.onnx` on a laptop CPU.

## AI assistant disclosure

We used an AI coding assistant (Claude, by Anthropic) for help with scripts and explanations. The team ran all training, evaluation and photo collection and checked the results.
