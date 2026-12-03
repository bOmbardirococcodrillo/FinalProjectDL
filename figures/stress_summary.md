# Stress set results

56 photos, model model.onnx, threshold 0.9

- accuracy **0.500**, macro-F1 **0.460** (test set of the same model: accuracy 0.562, macro-F1 0.553)
- with the threshold 0.9: 15 of 56 photos answered (coverage 0.27), accuracy on the answered photos 0.600, 41 photos get 'unsure'
- wrong with confidence >= 0.9: 6 of 28 wrong photos

| class | precision | recall | F1 | photos |
|---|---|---|---|---|
| electronics | 0.50 | 0.88 | 0.64 | 8 |
| glass | 0.83 | 0.62 | 0.71 | 8 |
| metal | 0.67 | 0.25 | 0.36 | 8 |
| organic | 0.67 | 0.50 | 0.57 | 8 |
| paper | 0.00 | 0.00 | 0.00 | 8 |
| plastic | 0.33 | 0.75 | 0.46 | 8 |
| reject | 0.44 | 0.50 | 0.47 | 8 |

By lighting:

| lighting | photos | accuracy |
|---|---|---|
| mixed | 56 | 0.50 |

By collector:

| collector | photos | accuracy |
|---|---|---|
| Jonas | 56 | 0.50 |

By location:

| location | photos | accuracy |
|---|---|---|
| new places | 56 | 0.50 |

Most frequent confusions (true -> predicted): paper->plastic (5), metal->electronics (4), organic->plastic (3), reject->plastic (3), paper->reject (2)
