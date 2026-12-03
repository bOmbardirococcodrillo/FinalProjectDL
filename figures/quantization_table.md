| model | size (MB) | latency median (ms) | latency p95 (ms) | val macro-F1 | test acc | test macro-F1 | same answer as float32 |
|---|---|---|---|---|---|---|---|
| float32 | 16.0 | 10.6 | 13.1 | 0.594 | 0.562 | 0.553 | 1.0 |
| int8 static (MinMax, all ops) | 4.8 | 10.3 | 12.5 | 0.317 | 0.323 | 0.324 | 0.359 |
| int8 static (Percentile, Conv only) | 4.8 | 17.9 | 20.2 | 0.527 | 0.557 | 0.554 | 0.719 |
| int8 static (Entropy, Conv only) | 4.8 | 17.5 | 19.2 | 0.405 | 0.359 | 0.348 | 0.406 |
| int8 dynamic | 4.3 | 50.9 | 58.3 | 0.116 | 0.146 | 0.118 | 0.182 |
