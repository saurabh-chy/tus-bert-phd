# TUS data notes (from profiling, 2026-12-12)

All counts match the microdata.gov.in data dictionary. Raw data on local drive: `D:\My Activity Dataset for new PhD Lincoln\2019` and `\2024` (CSV, converted to Parquet with all columns as text). The drive letter changed from E: to D: (found 2026-12-21); scripts must set BASE accordingly.

## Structure
- **2019**: five level files. Household key `fsu + b1q4`; person `b3q1` (L02), `b5q1` (L04), `b6q1` (L05); activity `b6q3`. All keys unique (0 duplicates).
- **2024**: one wide person-activity file `tus106PER.csv` (41 cols). 83,262 rows have blank activity fields (roster persons without a diary). Key `FSU_Serial_No + Sample_HH_No + Activity_Member_Serial_No + Activity_Serial_No` has 31,957 duplicates, expected to vanish after dropping blank rows (to verify).
- Times are `HH:MM` strings in 30-minute steps; records are **intervals that can span several slots** (e.g. 08:30-13:00), starting 04:00.
- 2019: 445,299 persons with activity rows (L04 has 447,250; ~1,963 lack day/response info). Rows per person median 20, max 70; 165 activity codes. 2024: median 21, max 69; 166 codes.

## Key finding: multiple-activity share is not comparable as published in the proposal
- 2019 multiple/simultaneous flags (b6q6, b6q7) are filled on **one row** of a multi-activity slot. Usually it is the major row, but not always: 186,736 major rows have a blank flag and 186,736 non-major rows carry it (found 2026-12-21). The blank count (1,735,661) equals the non-major count only in total.
- 2024 flags are filled on **every row** in a multi-activity slot.
- The proposal's 20.1% (2019) vs 33.4% (2024) reproduces exactly, but 20.1% is the share among major rows only.
- Comparable measure (share of activity rows lying in a multi-activity slot): **2019 = 34.8%** (1,550,325 + 1,735,661 of 9,436,777) vs **2024 = 33.4%** (3,381,871 of 10,128,216 non-blank).
- Multi-activity slot-intervals per diary: about 3.5 in both rounds.
- Implication: the apparent jump is a recording-format artefact; harmonise concurrency at slot level by taking the simultaneity flag from **any** row of the slot (step 4 v2). Result on full data: 2019 has 1 multi-activity slot with no flag, 2024 none; no conflicting flags.
- Slot-level view (step 4 output): multi-activity slots 2019 = 2,908,978 (about 6.5 per diary, 13.6% of slots); 2024 = 2,549,181 (about 5.7 per diary, 11.8% of slots). Slot-level concurrency is slightly lower in 2024 even though the record-level share is similar; check whether this survives weighting before interpreting it.
- 2019 multi-activity slots: 1,243,318 (43%) flagged simultaneous, 1,665,659 not simultaneous, 1 missing.
- 2026-12-13: proposal revised accordingly (new Section 5.3 and Table 6; Tables 4–5 now show both rounds with 2019 variable codes).

## Code lists (from CODEs for Blocks of Sch 10.6, 2024; assumed same for 2019, to confirm against the 2019 README)
- Day of week: 1 Monday ... 7 Sunday. Type of day: 1 normal, 2 other. Diary response code: 1 cooperative, 2 non-cooperative.
- Location (b6q11 / Activity_Location): 1 within dwelling premises; 2 outside, fixed location; 3 outside, non-fixed location.
- Paid status (b6q12 / Unpaid_Paid_Status), 18 codes: 01-12 not for payment (01 self-care/development, 02 care for own household members, 03 other own-use services, 04 own-use goods, 05-08 voluntary work, 09-10 unpaid trainee, 11-12 other unpaid); 13-18 for payment (13-14 self-employment goods/services, 15-16 regular wage goods/services, 17-18 casual labour goods/services).
- Enterprise type: 1 proprietary, 2 partnership, 3 government/local body, 4 autonomous body, 5 public/private ltd, 6 co-operative, 7 trust/non-profit, 8 employer's household, 9 others.
- Gender 1 male, 2 female, 3 transgender. Education 01-12 (01 not literate ... 11 graduate, 12 postgraduate+). Principal activity status 11-97 (11/12 self-employed, 21 helper, 31 regular wage, 41/51 casual, 81 unemployed, 91 student, 92/93 domestic duties, 94 rentier/pensioner, 95 disabled, 97 others).
- Activity code: 3-digit ICATUS 2016; first digit = major division (1 employment ... 9 self-care).

## Official time-allocation rule (2019 report, all-activities method)
- A slot with k activities: its 30 minutes are split equally (30/k each). Validation target: PIB press release 29 Sep 2020, e.g. unpaid domestic services participation 26.1% male / 81.2% female, 97 / 299 minutes per participant.
- Step-3 notebook (TUS_step3_build_diaries.ipynb) builds diaries_<year>.parquet and slots_<year>.parquet (slot 0 = 04:00-04:30) in D:\...\analysis and runs this check with weight = MULT and MULT/NSC.

## Step 4: model-ready tensors
- `code/step4_build_tensors.py` (and `notebooks/TUS_step4_build_tensors.ipynb`) read the raw activity files directly (found by column names), write to D:\...\analysis\step4, and resume after a crash (markers in `_state`).
- Outputs per year: act/loc/paid/major (N, 48, 3), nact and sim (N, 48), persons_<year>.parquet, shared vocab.json, stats_<year>.json.
- Within a slot: major activity first, then activity serial; at most 3 kept (overflow counted; none overflowed in either round). Concurrency flag taken from any row of the slot (B_VERSION 2).
- Full run 2026-12-21/22 (about 9 minutes, rebuild of stages B–C about 1 minute): 2019 445,299 diaries, 9,436,777 records; 2024 450,457 diaries, 10,128,216 records; 165 activity codes (vocab 168 with PAD/MASK/UNK). flag_based_multi_share 0.3482 / 0.3339. One empty slot in one 2019 diary. Aggregate figures are in `results/step4/`.
- Splits: by household, md5 hash with salt "tus-bert-v1", 70/15/15 train/val/test. For Study 3, 2024 "train" serves as the unlabelled adaptation pool and 2024 "test" as the sealed test set.
