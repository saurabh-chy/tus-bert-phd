# Working rules for this repository

This is Saurabh Choudhary's PhD repository (TUS-BERT, India Time Use Surveys 2019 and 2024). Papers and the thesis will be written from what is kept here.

## Always keep GitHub up to date

The owner's standing instruction (2026-12-22): **whenever anything changes, commit and push it to this repository in the same session.** That includes:

- code and notebooks, new or changed (every pipeline step);
- aggregate results, figures and tables produced by the code;
- the proposal and paper drafts: re-export the Claude Docs (Word and Markdown) after each significant change and replace the copies in `docs/`;
- figures redrawn in the Claude Docs: replace the PNGs in `docs/figures/`;
- `notes/data-notes.md`, `notes/publication-plan.md` and the dated `notes/decision-log.md` (add a row for every decision or finding);
- the pipeline status table in `README.md`.

Tell the owner in one line what was pushed.

## Never commit

TUS unit-level microdata or anything derived per person (`.csv`, `.parquet`, `.npy`, `.npz`, `analysis/`), model checkpoints, or logs. MoSPI's data-use terms forbid redistribution, and `.gitignore` blocks these. Only aggregate figures go in `results/`.

## Facts to keep consistent

- Data folder on the owner's laptop: `D:\My Activity Dataset for new PhD Lincoln` (was E: before 2026-12-21).
- Household splits: md5 with salt `tus-bert-v1`, 70/15/15; never change the salt.
- 2019 concurrency flag: take it from any row of a slot (see `notes/data-notes.md`).
- Live documents: proposal https://claude.ai/artifact/CseFzkPpbDjaXmGatvsNyu ; Paper 1 draft https://claude.ai/artifact/Y7CrPDfQ71duJb68tRR9yt
- Commit messages end with the session's attribution lines.
