"""
TUS Step 4: build model-ready slot tensors for TUS-BERT (TUS 2019 and 2024).

What it produces (in <base>/analysis/step4/):
  act_<year>.npy     (N, 48, 3) int16   activity-code index per slot (0 = empty)
  loc_<year>.npy     (N, 48, 3) int8    location code (0 = empty)
  paid_<year>.npy    (N, 48, 3) int8    paid/unpaid status code (0 = empty)
  major_<year>.npy   (N, 48, 3) int8    1 = major activity, 2 = not major, 0 = empty
  nact_<year>.npy    (N, 48)    int8    number of activities recorded in the slot
  sim_<year>.npy     (N, 48)    int8    harmonised concurrency: 0 single/none, 1 simultaneous,
                                        2 not simultaneous, 3 several activities but flag missing
  persons_<year>.parquet  one row per diary: keys, sector, sub-round, weights, split
  vocab.json         activity code -> index (shared by both years)
  stats_<year>.json  checks to compare with your data notes

Slot 0 = 04:00-04:30, slot 47 = 03:30-04:00. Within a slot the major activity is
stored first, then the others in activity-serial order (at most 3 kept).

RESUMING AFTER A CRASH: just run the same command again. Every finished piece is
saved with a marker in analysis/step4/_state and is skipped next time. To redo a
stage, delete its marker file (or delete the whole step4 folder to start over).

Usage (Windows Command Prompt):
  python step4_build_tensors.py
  python step4_build_tensors.py --base "E:\\My Activity Dataset for new PhD Lincoln"
Needs: pip install pandas numpy pyarrow
"""
import argparse
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

DEFAULT_BASE = r"D:\My Activity Dataset for new PhD Lincoln"
N_SLOTS, MAX_ACT = 48, 3
DAY_START_MIN = 240  # 04:00
PAD, MASK, UNK = 0, 1, 2  # reserved activity indices
BATCH_ROWS = 500_000
SPLIT_SALT = "tus-bert-v1"  # never change after the first run: it fixes the splits
B_VERSION = 2  # v2: concurrency flag taken from any row of a slot (2019 fix)

# Standard name -> column name in each round's activity file.
# If your files use different names, change them here.
COLS = {
    2019: dict(fsu="fsu", hh="b1q4", member="b6q1", act_serial="b6q3",
               t_from="b6q4", t_to="b6q5", multiple="b6q6", simult="b6q7",
               major="b6q9", code="b6q10", loc="b6q11", paid="b6q12",
               sector="sector", sub_round="subround", nsc="nsc", mult="mult"),
    2024: dict(fsu="FSU_Serial_No", hh="Sample_HH_No",
               member="Activity_Member_Serial_No", act_serial="Activity_Serial_No",
               t_from="Time_From", t_to="Time_To",
               multiple="Multiple_Activity_Flag", simult="Simultaneous_Activity_Flag",
               major="Major_Activity_Flag", code="Activity_Code_3Digit",
               loc="Activity_Location", paid="Unpaid_Paid_Status",
               sector="Sector", sub_round="Sub_Round", nsc="NSC", mult="MULT"),
}

log = logging.getLogger("step4")


# ---------------------------------------------------------------- checkpoint helpers
class State:
    def __init__(self, out: Path):
        self.dir = out / "_state"
        self.dir.mkdir(parents=True, exist_ok=True)

    def done(self, name):
        return (self.dir / f"{name}.done").exists()

    def mark(self, name, info=None):
        p = self.dir / f"{name}.done"
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(info or {}, indent=2))
        os.replace(tmp, p)

    def info(self, name):
        return json.loads((self.dir / f"{name}.done").read_text())


def atomic_parquet(df: pd.DataFrame, path: Path):
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), tmp)
    os.replace(tmp, path)


def atomic_npz(path: Path, **arrays):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def atomic_json(path: Path, obj):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


# ---------------------------------------------------------------- finding the source files
def find_source(base: Path, year: int):
    """Find the file in <base>/<year> (any subfolder) that has all needed columns."""
    needed = set(COLS[year].values())
    root = base / str(year)
    if not root.exists():
        sys.exit(f"Folder not found: {root}")
    found, seen = [], []
    for p in root.rglob("*.parquet"):
        try:
            names = set(pq.read_schema(p).names)
        except Exception:
            continue
        seen.append((p, names))
        if needed <= names:
            found.append((p, "parquet"))
    if not found:
        for p in root.rglob("*.csv"):
            with open(p, "r", encoding="utf-8-sig", errors="replace") as f:
                names = {h.strip().strip('"') for h in f.readline().strip().split(",")}
            seen.append((p, names))
            if needed <= names:
                found.append((p, "csv"))
    if not found:
        msg = [f"No file in {root} has all the columns needed for {year}:",
               f"  needed: {sorted(needed)}"]
        for p, names in seen:
            msg.append(f"  {p.name}: missing {sorted(needed - names)}")
        msg.append("Edit the COLS table at the top of this script to match your column names.")
        sys.exit("\n".join(msg))
    path, kind = max(found, key=lambda t: t[0].stat().st_size)
    return path, kind


def iter_batches(path: Path, kind: str, cols):
    if kind == "parquet":
        yield from pq.ParquetFile(path).iter_batches(batch_size=BATCH_ROWS, columns=cols)
    else:
        conv = pacsv.ConvertOptions(include_columns=cols,
                                    column_types={c: pa.string() for c in cols})
        reader = pacsv.open_csv(path, read_options=pacsv.ReadOptions(block_size=64 << 20),
                                convert_options=conv)
        for b in reader:
            yield b


# ---------------------------------------------------------------- stage A: compact integers
def num(s: pd.Series):
    return pd.to_numeric(s.astype("string").str.strip().replace("", pd.NA), errors="coerce")


def minutes_from_0400(s: pd.Series):
    s = s.astype("string").str.strip()
    has_colon = s.str.contains(":", na=False)
    parts = s.str.split(":", n=1)
    hh = pd.to_numeric(parts.str[0], errors="coerce")
    mm = pd.to_numeric(parts.str[1], errors="coerce")
    v = pd.to_numeric(s.where(~has_colon), errors="coerce")  # e.g. "0830" or "830"
    hh = hh.where(has_colon, v // 100)
    mm = mm.where(has_colon, v % 100)
    return ((hh * 60 + mm) - DAY_START_MIN) % 1440


def compact(raw: pd.DataFrame, c: dict) -> pd.DataFrame:
    fsu, hh, mem = num(raw[c["fsu"]]), num(raw[c["hh"]]), num(raw[c["member"]])
    code = num(raw[c["code"]])
    start = minutes_from_0400(raw[c["t_from"]])
    end = minutes_from_0400(raw[c["t_to"]])
    end = end.where(end > start, end + 1440)        # 04:00 at the end of the day, or wrap
    end = end.clip(upper=1440)
    df = pd.DataFrame({
        "fsu": fsu, "hh": hh, "member": mem,
        "act_serial": num(raw[c["act_serial"]]),
        "start": start, "end": end,
        "multiple": num(raw[c["multiple"]]), "simult": num(raw[c["simult"]]),
        "major": num(raw[c["major"]]), "code": code,
        "loc": num(raw[c["loc"]]), "paid": num(raw[c["paid"]]),
        "sector": num(raw[c["sector"]]), "sub_round": num(raw[c["sub_round"]]),
        "nsc": num(raw[c["nsc"]]), "mult": num(raw[c["mult"]]),
    })
    keep = df["code"].notna() & df["fsu"].notna() & df["hh"].notna() & df["member"].notna()
    keep &= df["start"].notna() & df["end"].notna()
    df = df[keep].copy()
    if len(df):
        if (df["hh"] >= 1000).any() or (df["member"] >= 1000).any():
            sys.exit("Household or member serial >= 1000: widen the key in compact().")
    df["fsu"] = df["fsu"].astype("int64")
    df["hh_key"] = (df["fsu"] * 1000 + df["hh"]).astype("int64")
    df["person"] = (df["hh_key"] * 1000 + df["member"]).astype("int64")
    for col in ["multiple", "simult", "major", "loc", "paid", "sector", "sub_round"]:
        df[col] = df[col].fillna(0).astype("int8")
    for col in ["act_serial", "start", "end", "code"]:
        df[col] = df[col].fillna(0).astype("int16")
    df["nsc"] = df["nsc"].astype("float32")
    df["mult"] = df["mult"].astype("float64")
    return df.drop(columns=["hh", "member"]), int((~keep).sum())


def stage_a(base, out, parts, state, year):
    name = f"A_{year}"
    if state.done(name):
        log.info(f"[{year}] stage A already done, skipping")
        return
    path, kind = find_source(base, year)
    log.info(f"[{year}] reading {path} ({kind})")
    cols = list(COLS[year].values())
    n_batches, dropped = 0, 0
    for i, batch in enumerate(iter_batches(path, kind, cols)):
        n_batches = i + 1
        part = parts / f"A_{year}_{i:05d}.parquet"
        if part.exists():
            continue
        df, n_drop = compact(batch.to_pandas(), COLS[year])
        dropped += n_drop
        atomic_parquet(df, part)
        log.info(f"[{year}] stage A batch {i} saved ({len(df):,} rows, {n_drop:,} blank rows dropped)")
    state.mark(name, {"source": str(path), "kind": kind, "batches": n_batches})


def stage_a2(out, parts, state, year):
    """Combine batches, remove duplicates, sort by person and activity order."""
    name = f"A2_{year}"
    target = out / f"compact_{year}.parquet"
    if state.done(name):
        log.info(f"[{year}] stage A2 already done, skipping")
        return
    n = state.info(f"A_{year}")["batches"]
    df = pd.concat([pd.read_parquet(parts / f"A_{year}_{i:05d}.parquet") for i in range(n)],
                   ignore_index=True)
    before = len(df)
    df = df.drop_duplicates(subset=["person", "act_serial", "start", "end", "code"])
    dup_exact = before - len(df)
    dup_key = int(df.duplicated(subset=["person", "act_serial"]).sum())
    df = df.sort_values(["person", "act_serial", "start"], kind="mergesort")
    atomic_parquet(df, target)
    # flag-based comparable concurrency share (see data notes)
    if year == 2019:
        flagged = int((df["multiple"] == 1).sum() + (df["major"] == 2).sum())
    else:
        flagged = int((df["multiple"] == 1).sum())
    info = {"records": int(len(df)), "persons": int(df["person"].nunique()),
            "exact_duplicates_removed": int(dup_exact),
            "remaining_person_serial_duplicates": dup_key,
            "flag_based_multi_share": round(flagged / max(len(df), 1), 4),
            "distinct_codes": int(df["code"].nunique())}
    state.mark(name, info)
    log.info(f"[{year}] stage A2 done: {info}")


# ---------------------------------------------------------------- vocabulary
def stage_vocab(out, state, years):
    path = out / "vocab.json"
    if state.done("vocab") and path.exists():
        return json.loads(path.read_text())
    codes = set()
    for y in years:
        codes |= set(pd.read_parquet(out / f"compact_{y}.parquet", columns=["code"])["code"].unique().tolist())
    codes = sorted(int(c) for c in codes if c > 0)
    vocab = {"_PAD": PAD, "_MASK": MASK, "_UNK": UNK}
    vocab.update({str(c): i + 3 for i, c in enumerate(codes)})
    atomic_json(path, vocab)
    state.mark("vocab", {"size": len(vocab)})
    log.info(f"vocabulary: {len(vocab)} entries ({len(codes)} activity codes)")
    return vocab


# ---------------------------------------------------------------- stage B: slot tensors per chunk
def build_chunk(df: pd.DataFrame, lut: np.ndarray):
    pid, pidx = np.unique(df["person"].to_numpy(), return_inverse=True)
    P, R = len(pid), len(df)
    start = df["start"].to_numpy().astype(np.int32)
    end = df["end"].to_numpy().astype(np.int32)
    s = np.clip(start // 30, 0, N_SLOTS - 1)
    e = np.clip(-(-end // 30), 1, N_SLOTS)          # ceiling
    n = np.maximum(e - s, 1)
    rep = np.repeat(np.arange(R), n)
    offs = np.arange(len(rep)) - np.repeat(np.cumsum(n) - n, n)
    slot = s[rep] + offs
    major = df["major"].to_numpy()
    order = np.lexsort((df["act_serial"].to_numpy()[rep],
                        np.where(major[rep] == 1, 0, 1), slot, pidx[rep]))
    rep, slot = rep[order], slot[order]
    p = pidx[rep]
    grp = p * N_SLOTS + slot
    new = np.r_[True, grp[1:] != grp[:-1]]
    gstart = np.maximum.accumulate(np.where(new, np.arange(len(grp)), 0))
    rank = np.arange(len(grp)) - gstart
    count = np.bincount(grp, minlength=P * N_SLOTS)

    keep = rank < MAX_ACT
    shape = (P, N_SLOTS, MAX_ACT)
    act = np.zeros(shape, np.int16)
    loc = np.zeros(shape, np.int8)
    paid = np.zeros(shape, np.int8)
    maj = np.zeros(shape, np.int8)
    idx = (p[keep], slot[keep], rank[keep])
    r = rep[keep]
    act[idx] = lut[df["code"].to_numpy()[r]]
    loc[idx] = df["loc"].to_numpy()[r]
    paid[idx] = df["paid"].to_numpy()[r]
    maj[idx] = major[r]

    # harmonised concurrency: in 2019 the flag sits on ONE row of a multi-activity slot
    # (usually, but not always, the major row); in 2024 on every row. Take it from any row.
    raw = df["simult"].to_numpy()[rep]
    yes = np.bincount(grp, weights=(raw == 1), minlength=P * N_SLOTS) > 0
    no = np.bincount(grp, weights=(raw == 2), minlength=P * N_SLOTS) > 0
    multi = count > 1
    sim_flat = np.zeros(P * N_SLOTS, np.int8)
    sim_flat[multi] = np.where(yes[multi], 1, np.where(no[multi], 2, 3))
    conflicts = int((multi & yes & no).sum())

    # records that lie in at least one multi-activity slot
    in_multi = np.zeros(R, bool)
    np.logical_or.at(in_multi, rep, count[grp] > 1)

    first = np.r_[0, np.flatnonzero(np.diff(pidx)) + 1]
    meta = df.iloc[first][["person", "hh_key", "fsu", "sector", "sub_round", "nsc", "mult"]]
    stats = {"records": int(R), "slots_over_3": int((count > MAX_ACT).sum()),
             "empty_slots": int((count == 0).sum()), "records_in_multi_slot": int(in_multi.sum()),
             "multi_slots": int(multi.sum()),
             "multi_slots_flag_missing": int((sim_flat == 3).sum()),
             "multi_slots_flag_conflict": conflicts}
    return dict(person=pid, act=act, loc=loc, paid=paid, major=maj,
                nact=np.minimum(count, 127).reshape(P, N_SLOTS).astype(np.int8),
                sim=sim_flat.reshape(P, N_SLOTS),
                meta=meta.to_records(index=False), stats=json.dumps(stats))


def stage_b(out, parts, state, year, vocab, chunk_persons):
    name = f"B_{year}"
    if state.done(name) and state.info(name).get("version") == B_VERSION:
        log.info(f"[{year}] stage B already done, skipping")
        return
    old = [p for p in parts.glob(f"B_{year}_*.npz")]
    if old and not (parts / f"B_{year}.v{B_VERSION}").exists():
        # chunks from an older version of this stage: rebuild them
        for p in old:
            p.unlink()
        for m in (f"B_{year}", f"C_{year}"):
            (state.dir / f"{m}.done").unlink(missing_ok=True)
        log.info(f"[{year}] stage B code changed: rebuilding its chunks")
    (parts / f"B_{year}.v{B_VERSION}").touch()
    df = pd.read_parquet(out / f"compact_{year}.parquet")
    lut = np.full(1000, UNK, np.int16)
    for k, v in vocab.items():
        if not k.startswith("_"):
            lut[int(k)] = v
    persons = df["person"].to_numpy()
    starts = np.r_[0, np.flatnonzero(np.diff(persons)) + 1, len(df)]
    n_persons = len(starts) - 1
    n_chunks = -(-n_persons // chunk_persons)
    t0 = time.time()
    for k in range(n_chunks):
        part = parts / f"B_{year}_{k:05d}.npz"
        if part.exists():
            continue
        a = starts[k * chunk_persons]
        b = starts[min((k + 1) * chunk_persons, n_persons)]
        res = build_chunk(df.iloc[a:b], lut)
        atomic_npz(part, **res)
        log.info(f"[{year}] stage B chunk {k + 1}/{n_chunks} saved ({time.time() - t0:.0f}s)")
    state.mark(name, {"chunks": n_chunks, "persons": int(n_persons), "version": B_VERSION})
    (state.dir / f"C_{year}.done").unlink(missing_ok=True)  # stage C must use the new chunks


# ---------------------------------------------------------------- stage C: final arrays
def split_of(year, hh_key):
    h = int(hashlib.md5(f"{SPLIT_SALT}-{year}-{hh_key}".encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else ("val" if h < 85 else "test")


def stage_c(out, parts, state, year):
    name = f"C_{year}"
    if state.done(name):
        log.info(f"[{year}] stage C already done, skipping")
        return
    info = state.info(f"B_{year}")
    files = [parts / f"B_{year}_{k:05d}.npz" for k in range(info["chunks"])]
    N = info["persons"]
    arrays = {}
    specs = {"act": (np.int16, (N, N_SLOTS, MAX_ACT)), "loc": (np.int8, (N, N_SLOTS, MAX_ACT)),
             "paid": (np.int8, (N, N_SLOTS, MAX_ACT)), "major": (np.int8, (N, N_SLOTS, MAX_ACT)),
             "nact": (np.int8, (N, N_SLOTS)), "sim": (np.int8, (N, N_SLOTS))}
    for key, (dt, shp) in specs.items():
        arrays[key] = np.lib.format.open_memmap(out / f"{key}_{year}.npy.tmp", mode="w+",
                                                dtype=dt, shape=shp)
    metas, totals, pos = [], {}, 0
    for f in files:
        z = np.load(f, allow_pickle=False)
        m = len(z["person"])
        for key in specs:
            arrays[key][pos:pos + m] = z[key]
        metas.append(pd.DataFrame.from_records(z["meta"]))
        for k2, v in json.loads(str(z["stats"])).items():
            totals[k2] = totals.get(k2, 0) + v
        pos += m
    assert pos == N, f"expected {N} persons, got {pos}"
    for key in specs:
        arrays[key].flush()
        del arrays[key]
        os.replace(out / f"{key}_{year}.npy.tmp", out / f"{key}_{year}.npy")
    meta = pd.concat(metas, ignore_index=True)
    meta.insert(0, "row", np.arange(N))
    meta["split"] = [split_of(year, h) for h in meta["hh_key"]]
    atomic_parquet(meta, out / f"persons_{year}.parquet")

    a2 = state.info(f"A2_{year}")
    stats = dict(a2)
    stats.update(totals)
    stats["structural_multi_share"] = round(totals["records_in_multi_slot"] / max(totals["records"], 1), 4)
    stats["split_counts"] = meta["split"].value_counts().to_dict()
    stats["records_per_person_median"] = float(np.median(
        pd.read_parquet(out / f"compact_{year}.parquet", columns=["person"])["person"]
        .value_counts().to_numpy()))
    atomic_json(out / f"stats_{year}.json", stats)
    state.mark(name, {"persons": N})
    log.info(f"[{year}] stage C done: {stats}")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=DEFAULT_BASE)
    ap.add_argument("--years", nargs="+", type=int, default=[2019, 2024])
    ap.add_argument("--chunk-persons", type=int, default=25_000)
    args = ap.parse_args()

    base = Path(args.base)
    out = base / "analysis" / "step4"
    parts = out / "_parts"
    parts.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(out / "step4.log", encoding="utf-8"),
                                  logging.StreamHandler(sys.stdout)])
    state = State(out)
    log.info(f"Step 4 starting; output folder {out}")

    for y in args.years:
        stage_a(base, out, parts, state, y)
        stage_a2(out, parts, state, y)
    vocab = stage_vocab(out, state, args.years)
    for y in args.years:
        stage_b(out, parts, state, y, vocab, args.chunk_persons)
        stage_c(out, parts, state, y)

    log.info("Step 4 finished. Compare stats_<year>.json with your data notes:")
    log.info("  flag_based_multi_share should be about 0.348 (2019) and 0.334 (2024).")
    log.info("You may delete analysis/step4/_parts to free disk space.")


if __name__ == "__main__":
    main()
