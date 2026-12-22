# Decision log

Dated record of decisions and findings that the papers and thesis rely on. Newest last.

| Date | Decision or finding | Why it matters | Where |
| --- | --- | --- | --- |
| 2026-12-11 | Topic: self-supervised representation learning on India's Time Use Surveys 2019 and 2024; secondary data only | Free national data, feasible on a 6 GB laptop GPU | Proposal §1 |
| 2026-12-11 | Core design: activities within a half-hour slot encoded as an unordered set; 48 slots read in order by a lightweight transformer (TUS-BERT) | Main novelty; flattened models depend on arbitrary listing order | Proposal §6, Fig. 1–2 |
| 2026-12-11 | Three studies: representation (H1–H3), routine discovery (H4), 2019→2024 transfer (H5) | Thesis structure and papers 1–3 | Proposal §4 |
| 2026-12-11 | Synthetic diaries and prediction of sensitive attributes (e.g. gender) dropped from the core study | Scope and ethics | Proposal §10.4 |
| 2026-12-11 | Title: *Hierarchical Set-Sequence Transformers for Self-Supervised Learning of Concurrent Daily Activity Patterns in India* | CS-led wording; India kept, survey not named | Proposal title |
| 2026-12-11 | Day embedding = masked mean of the 48 final slot states; [CLS] token and attention pooling only as ablations | Architecture fully specified | Proposal §6.1 |
| 2026-12-12 | Profiling: records are 30-minute-step intervals that can span slots; 2019 in five level files, 2024 in one file with 83,262 blank roster rows | Data preparation rules | notes/data-notes.md |
| 2026-12-13 | The published jump in multitasking (20.1% → 33.4%) is a recording-format artefact; comparable record-level shares are 34.8% (2019) and 33.4% (2024) | Prevents a false finding in Study 3; data contribution of the thesis | Proposal §5.3, Table 6 |
| 2026-12-21 | Hypotheses reworded: H1 non-inferior overall and superior on concurrent slots; H3 tests timing sensitivity (not circular); H4 non-inferiority to optimal matching with a pre-set margin; H5 measures the transfer gap without assuming its direction | Every hypothesis gives a reportable result | Proposal §4.4, Table 9 |
| 2026-12-21 | Added a consistency check against official statistics (30/k rule, survey weights) | Links model quality to published figures | Proposal §6.3 |
| 2026-12-21 | Household-level splits, md5 hash with salt `tus-bert-v1`, 70/15/15. 2024 train = unlabelled adaptation pool; 2024 test = sealed test set for Study 3 | Leakage control; never change the salt | notes/data-notes.md |
| 2026-12-21 | 2019 concurrency flag sits on one row of a multi-activity slot, usually but not always the major row (186,736 exceptions); harmonised by taking the flag from any row of the slot | Missing flags fall from 354,104 to 1; no conflicts | code/step4_build_tensors.py (B_VERSION 2) |
| 2026-12-22 | Step 4 complete. 2019: 445,299 diaries, 9,436,777 records; 2024: 450,457 diaries, 10,128,216 records; 165 activity codes; no slot holds more than 3 activities | Final model input | results/step4/ |
| 2026-12-22 | 2019 multi-activity slots: 43% simultaneous, 57% sequential within the half hour. Slot-level concurrency 13.6% (2019) vs 11.8% (2024), unweighted | Possible Study 3 result; check with weights first | notes/data-notes.md |
| 2026-12-22 | GitHub repository created (private). Microdata and per-person outputs excluded by `.gitignore` (MoSPI terms) | Safe backup of code, documents and aggregate results | README.md |
| 2026-12-22 | Standing rule: every change (code, results, figures, documents, notes) is committed and pushed to GitHub in the same session; rule recorded in `CLAUDE.md` | Papers and thesis can rely on the repository being current | CLAUDE.md |
| 2026-12-22 | Step 5 pilot design: TUS-BERT = DeepSets masked-mean pooling within slot + 4-layer transformer (d=256, 4 heads, FFN 1024, about 3.4 M parameters); flat baseline = one token per activity with slot and listing-position embeddings (about 3.3 M parameters) | Matched sizes for H1; pilot on 50,000 training and 10,000 validation diaries of 2024 | code/step5_pilot.py |
| 2026-12-22 | Masking: activity 15% of entries; slot 15% of slots; span 3 spans of 1–4 slots; fully masked slots also hide the concurrency flag and activity count. Loss: multi-label BCE summed over codes, averaged over masked slots; codes still visible in a partly masked slot are not penalised. Evaluation on identical fixed whole-slot masks (seed 2026): micro/macro F1, F1 on concurrent slots, threshold-free recall@k | Same task for every model, as the proposal requires | code/step5_pilot.py |
| 2026-12-22 | Verified in code: TUS-BERT day embedding changes by exactly 0 when activities within a slot are reordered; flat baseline output changes (about 1.3) | Confirms the design property behind H3 | code/step5_pilot.py |
| 2026-12-22 | CPU check on 3,000 real 2024 diaries: TUS-BERT reaches micro-F1 0.60 and recall@k 0.63 after 300 steps of batch 64 | The model learns; pipeline works end to end. Not a result for the papers | — |
