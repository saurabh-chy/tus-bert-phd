# Step 5 pilot, version 1 (2026-12-22)

Run on the owner's laptop: NVIDIA GeForce RTX 4050 Laptop GPU (6 GB), PyTorch 2.14.1, CUDA 12.6. Sample: 50,000 training and 10,000 validation diaries of TUS 2024; 2 epochs at batch 256 (390 steps).

## Speed and memory (training, slot masking)

| Model | Batch | Peak GPU memory | Diaries per second | Minutes per full epoch (316,269 diaries) |
| --- | --- | --- | --- | --- |
| TUS-BERT (set-sequence) | 128 | 495 MB | 2,694 | 1.96 |
| TUS-BERT | 256 | 834 MB | 4,395 | 1.20 |
| TUS-BERT | 512 | 1,512 MB | 4,447 | 1.19 |
| Flat baseline | 128 | 1,049 MB | 1,566 | 3.37 |
| Flat baseline | 256 | 1,928 MB | 1,586 | 3.33 |
| Flat baseline | 512 | 3,703 MB | 1,604 | 3.29 |

TUS-BERT is about 2.8 times faster than the flat baseline (48 slot tokens versus about 54 activity tokens padded to 144) and needs less than half the memory. A 30-epoch run on the full training split takes about 36 minutes for TUS-BERT and about 1.7 hours for the flat baseline.

## Short runs (validation, identical whole-slot masks)

| Run | Micro-F1 | Macro-F1 | Concurrent-slot micro-F1 | Recall@k |
| --- | --- | --- | --- | --- |
| TUS-BERT, slot masking | 0.610 | 0.079 | 0.199 | 0.638 |
| TUS-BERT, activity masking | 0.567 | 0.065 | 0.046 | 0.578 |
| TUS-BERT, span masking | 0.528 | 0.053 | 0.088 | 0.557 |
| Flat, slot masking | 0.654 | 0.103 | 0.437 | 0.652 |

## Do not use these scores as evidence

1. **The flat baseline saw how many activities a hidden slot held**: one mask token per hidden activity, while TUS-BERT's mean pooling could not count them. This inflates the flat model's scores, most of all on concurrent slots. Fixed in version 2 (a hidden slot becomes a single mask token for every model).
2. **Training was far too short** (390 steps, about 26 seconds per TUS-BERT run); losses were still falling and half the steps were warm-up.
3. The output layer started at p = 0.5 for all 168 codes, which wasted the first ~150 steps. Fixed in version 2.

Data profile of the sample: 88.2% of slots hold one activity, 10.3% two, 1.5% three; 54 activity entries per diary on average (95th percentile 68).
