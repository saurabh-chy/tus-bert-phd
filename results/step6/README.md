# Study 1 (TUS 2019): interim results, 2026-12-23

**Status: 6 of 28 runs finished**: TUS-BERT and the flat baseline with slot masking, seeds 1–3. The run stopped during TUS-BERT seed 4 (epoch 11) and resumes from its checkpoint. Span masking, activity masking and the ablations have not run yet. All numbers below are interim and will be replaced when the study finishes.

Training on the 2019 training split (312,277 diaries), early stopping on 20,000 validation diaries, evaluation on the full 2019 test split (66,651 diaries) with identical hidden slots for every model. RTX 4050 laptop GPU.

## H1: TUS-BERT vs flat baseline (slot masking, seeds 1–3)

| Metric | TUS-BERT | Flat | Difference | 95% CI (household bootstrap) | Per-seed differences | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| Micro-F1, all hidden slots | 0.8140 | 0.8101 | +0.0039 | [+0.0036, +0.0042] | +0.0035, +0.0028, +0.0053 | Non-inferior (margin 0.01); ahead on every seed |
| Micro-F1, concurrent slots | 0.7399 | 0.7290 | +0.0109 | [+0.0100, +0.0118] | +0.0105, +0.0102, +0.0121 | Superior; ahead on every seed |

Macro-F1: TUS-BERT 0.714–0.716, flat 0.707–0.711. Training time per run: TUS-BERT 39–43 minutes, flat 102–108 minutes (2.6 times longer). Parameters: 3.40 M vs 3.27 M. Every run reached its best validation loss at epoch 29 or 30 of 30, so both models were still improving when training stopped.

## H2: probes (slot masking only so far)

| Label | Balanced accuracy | AUROC | Selectivity (vs shuffled-label control) |
| --- | --- | --- | --- |
| Employed vs not (age 15+, 49% employed) | 0.909 ± 0.001 | 0.961 ± 0.000 | 0.411 |
| Graduate or above (age 25+, 13% graduates) | 0.752 ± 0.002 | 0.830 ± 0.002 | 0.250 |

H2 compares slot, span and activity masking; span and activity runs are still to come. The employment probe may partly read the paid/unpaid attribute; the activity-code-only ablation will show how much.

## H3: perturbations (relative change of the day embedding)

| Model | Within-slot reordering | Day moved by 2–6 hours |
| --- | --- | --- |
| TUS-BERT | 0.0000 (exactly invariant) | 0.142 ± 0.014 |
| Flat | 0.024 ± 0.005 | 0.153 ± 0.009 |

Timing sensitivity, TUS-BERT minus flat: −0.0112 [−0.0122, −0.0102]; per seed −0.0105, −0.0061, −0.0171. **H3 as pre-registered ("at least as strongly") is not supported**: TUS-BERT responds to timing about 7% less than the flat model, on every seed. Both models respond strongly to timing (about 14–15% of the distance between two different people's days), and listing order alone moves the flat model's embedding by about one sixth as much as a 2–6 hour shift, while TUS-BERT is unaffected by design.

## Labels (2019 person file, LEVEL-02)

All 445,299 diaries matched the person file. Status codes seen: 11, 12, 21, 31, 41, 51, 81, 91–95, 97. Education codes seen: 1–8, 10, 11, 12 (no 9). See `label_summary.json`.
