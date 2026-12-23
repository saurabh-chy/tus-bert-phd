# TUS-BERT: Set-Sequence Representation Learning for Time-Use Diaries (PhD)

PhD project of Saurabh Choudhary, Department of Computer Science and Engineering.

**Working title:** *Hierarchical Set-Sequence Transformers for Self-Supervised Learning of Concurrent Daily Activity Patterns in India*

The project learns representations of whole days from India's national Time Use Surveys (TUS 2019 and 2024, NSO/MoSPI). Each diary has 48 half-hour slots; the activities inside a slot are encoded as an unordered set and the slots are read in order by a lightweight transformer (TUS-BERT). Three studies test the representation, routine discovery, and transfer from 2019 to 2024.

## Repository layout

| Folder | Contents |
| --- | --- |
| `code/` | Pipeline scripts: `step4_build_tensors.py` (model-ready slot tensors), `step5_pilot.py` (TUS-BERT and flat baseline, masking, GPU pilot; also the model library), `step6_study1.py` (Study 1: H1–H3, ablations, household bootstrap); all resume after a crash |
| `notebooks/` | Jupyter versions of the pipeline steps |
| `docs/proposal/` | PhD research proposal (Word and Markdown exports; the live version is a Claude Doc) |
| `docs/figures/` | The proposal's four figures as PNG images |
| `docs/paper1/` | Paper 1 draft (TUS-BERT, for *Knowledge-Based Systems*) |
| `notes/` | Data notes from profiling, the publication plan, and a dated decision log |
| `results/` | Aggregate check figures only (counts and shares, no unit-level records) |

## Pipeline status

| Step | What it does | Status |
| --- | --- | --- |
| 1–3 | Download, convert to Parquet, build diaries and check against official 2019 figures | Done (Step 3 notebook kept on the laptop; add it to `notebooks/`) |
| 4 | Build slot tensors, shared activity vocabulary and household splits | Done, 2026-12-22 |
| 5 | Pilot on a 6 GB GPU: memory, speed, batch size, training runs | Done 2026-12-22 (RTX 4050): `results/step5/pilot_v2` (v1 kept for the record) |
| 6 | Study 1 on TUS 2019: 28 training runs (5 seeds; ablations 3 seeds), frozen probes, perturbation tests, household bootstrap (H1–H3) | Running: 6 of 28 runs done (2026-12-23); interim results in `results/step6` |

## Data: not in this repository

The TUS unit-level microdata is downloaded free from [microdata.gov.in](https://microdata.gov.in) under MoSPI's data-use terms and must not be redistributed. Neither the raw files nor anything derived per person (the `.npy` arrays, `persons_*.parquet`, `compact_*.parquet`) is committed; `.gitignore` blocks them. Keep the data folder (`D:\My Activity Dataset for new PhD Lincoln`) backed up separately, for example on an external drive.

To reproduce: download TUS 2019 and 2024 from the portal, place them under `<BASE>\2019` and `<BASE>\2024`, set `BASE` in the notebook (or `--base` for the script), and run Step 4.

## Requirements

Python 3, `pandas`, `numpy`, `pyarrow` (PyTorch from Step 5 on).
