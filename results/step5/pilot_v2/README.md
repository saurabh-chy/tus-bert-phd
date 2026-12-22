# Step 5 pilot, version 2 (2026-12-22)

Run on the owner's laptop: NVIDIA GeForce RTX 4050 Laptop GPU (6 GB), PyTorch 2.14.1, CUDA 12.6. Training data: the whole TUS 2024 training split (316,269 diaries); validation: 20,000 diaries from the validation split. 5 epochs, batch 512, one seed (42). Every model is scored on the same fixed whole-slot masks (seed 2026); a hidden slot is a single mask token for every model (the version 1 count leak is fixed).

## Results after 5 epochs

| Run | Parameters | Micro-F1 | Macro-F1 | Concurrent-slot micro-F1 | Recall@k | Val loss per slot | Training time | Peak GPU memory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **TUS-BERT, slot masking** | 3.40 M | **0.774** | 0.449 | **0.620** | **0.783** | **1.339** | 6.4 min | 1.9 GB |
| TUS-BERT, span masking | 3.40 M | 0.758 | 0.374 | 0.558 | 0.771 | 1.426 | 6.4 min | 1.9 GB |
| TUS-BERT, activity masking | 3.40 M | 0.747 | 0.423 | 0.356 | 0.759 | 1.505 | 6.4 min | 1.9 GB |
| Flat baseline, slot masking | 3.27 M | 0.767 | **0.453** | 0.588 | 0.778 | 1.367 | 17.5 min | 4.1 GB |

Per-epoch scores are in `runs/*/result.json`; training losses every 50 steps in `runs/*/log.csv`. All runs were still improving at epoch 5.

## Speed and memory benchmark (slot masking)

| Model | Batch | Peak GPU memory | Minutes per full epoch |
| --- | --- | --- | --- |
| TUS-BERT | 128 / 256 / 512 | 0.85 / 1.19 / 1.86 GB | 2.14 / 1.18 / 1.20 |
| Flat baseline | 128 / 256 / 512 | 1.40 / 2.28 / 4.06 GB | 3.43 / 3.36 / 3.29 |

## What this supports, and what it does not

- **Preliminary support for H1.** With near-matched size (TUS-BERT has 4% more parameters), TUS-BERT matches the flat baseline overall (micro-F1 0.774 vs 0.767; macro-F1 0.449 vs 0.453) and is ahead on slots with concurrent activities (0.620 vs 0.588), using 2.7 times less training time and less than half the GPU memory. This is one seed and 5 epochs: the paired, multi-seed test in Study 1 decides H1.
- **Not evidence on H2.** Masking strategies are scored here by reconstructing hidden whole slots, which is the slot-masking training task itself, so slot masking is favoured by design. H2 is tested with frozen-embedding probes in Study 1.
- **Planning figures:** batch 256 or 512 for TUS-BERT (about 1.2 minutes per epoch); a 30-epoch run takes about 36 minutes for TUS-BERT and about 1.7 hours for the flat baseline.
