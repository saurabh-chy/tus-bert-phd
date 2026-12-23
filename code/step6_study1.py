"""
TUS Step 6: Study 1 (hypotheses H1-H3), TUS 2019.

Trains, evaluates and analyses every model Study 1 needs, then writes the tables:
  H1  TUS-BERT (set-sequence) vs flat transformer, slot masking, 5 seeds each:
      micro-F1 on identical hidden slots (non-inferiority, margin 0.01) and
      micro-F1 on slots with concurrent activities (superiority);
      paired bootstrap over households.
  H2  TUS-BERT with slot, span and activity masking (5 seeds each): frozen-embedding
      linear probes for (a) employed vs not (age 15+) and (b) graduate or above vs not
      (age 25+), with shuffled-label control probes (selectivity).
  H3  Perturbation tests on test diaries: within-slot reordering and moving the day by
      2-6 hours (same activities, same durations); change in the day embedding,
      relative to the typical distance between two different diaries.
  Ablations (3 seeds each): major activity only, no time-of-day position,
      activity code only.

Data: Step 4 output for 2019 (train / val / test household splits) and the 2019
person file (LEVEL-02, Block 3) for the probe labels. The 2024 test split is not
touched: it is the sealed test set of Study 3.

Each model trains for up to MAX_EPOCHS with early stopping on a fixed validation
subset (patience PATIENCE); the best epoch is used for all tests.

RESUMING: run again; every finished stage of every run is skipped, and an
unfinished training run continues from its last checkpoint.

Outputs in <BASE>/analysis/step6/:
  runs/<run>/  ckpt.pt, best.pt, log.csv, result.json, probe.json, perturb.json and
               per-diary arrays (*.npz) used by the bootstrap: keep these local
  results/     study1_results.json, h1_table.csv, h2_table.csv, h3_table.csv,
               ablation_table.csv, per_run.csv, label_summary.json  (aggregate: commit)
Needs: pandas, numpy, pyarrow, torch, and step5_pilot.py in the same folder.
"""
import json
import logging
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step5_pilot as s5  # noqa: E402  (models, masking, helpers)

# ---------------------------------------------------------------- settings
BASE = Path(r"D:\My Activity Dataset for new PhD Lincoln")
YEAR = 2019
SEEDS = [1, 2, 3, 4, 5]
ABLATION_SEEDS = [1, 2, 3]
MAX_EPOCHS, PATIENCE = 30, 5
TRAIN_BATCH, EVAL_BATCH = 512, 1024
LR, WARMUP_STEPS, WEIGHT_DECAY = 3e-4, 500, 0.01
CKPT_EVERY = 200
N_VAL_EARLY = 20_000          # validation diaries used for early stopping
N_PROBE_TRAIN = 100_000       # labelled training diaries for the linear probes
N_PERTURB = 5_000             # test diaries for the perturbation tests
N_BOOT = 2_000                # household bootstrap resamples
NI_MARGIN = 0.01              # H1 non-inferiority margin on micro-F1 (agree with supervisor)
EVAL_SEED, PROBE_SEED, PERTURB_SEED, BOOT_SEED = 2026, 7, 11, 13

# (model, masking, ablation, seeds) in priority order: the H1 pairs first
PLAN = ([(k, "slot", "none", [s]) for s in SEEDS for k in ("setseq", "flat")]
        + [("setseq", "span", "none", SEEDS), ("setseq", "activity", "none", SEEDS)]
        + [("setseq", "slot", ab, ABLATION_SEEDS) for ab in ("major_only", "no_position", "code_only")])

# 2019 person file (LEVEL-02, Block 3): probe labels
LABEL_COLS = dict(fsu="fsu", hh="b1q4", person="b3q1", gender="b3q4", age="b3q5",
                  education="b3q7", status="b3q8")
EMPLOYED = {11, 12, 21, 31, 41, 51}
NOT_EMPLOYED = {81, 91, 92, 93, 94, 95, 97}
GRADUATE = {11, 12}            # 11 graduate, 12 postgraduate and above

FIELDS = s5.FIELDS
N_SLOTS, MAX_ACT = s5.N_SLOTS, s5.MAX_ACT
log = logging.getLogger("step6")


# ---------------------------------------------------------------- setup helpers
def setup_logging(out):
    log.setLevel(logging.INFO)
    if not log.handlers:
        fmt = logging.Formatter("%(asctime)s %(message)s")
        for h in (logging.FileHandler(out / "step6.log", encoding="utf-8"), logging.StreamHandler(sys.stdout)):
            h.setFormatter(fmt)
            log.addHandler(h)
    log.propagate = False


def run_name(kind, strategy, ablation, seed):
    return f"{kind}_{strategy}_{ablation}_s{seed}"


def load_rows(step4, year, rows, device):
    data = {}
    for k in FIELDS:
        mm = np.load(step4 / f"{k}_{year}.npy", mmap_mode="r")
        data[k] = torch.from_numpy(np.ascontiguousarray(mm[rows]).astype(np.int16)).to(device)
    return data


def take(data, idx):
    return {k: v[idx] for k, v in data.items()}


# ---------------------------------------------------------------- probe labels
def find_label_file(base, year):
    needed = set(LABEL_COLS.values())
    root = base / str(year)
    for p in sorted(root.rglob("*.parquet")):
        try:
            if needed <= set(pq.read_schema(p).names):
                return p, "parquet"
        except Exception:
            continue
    for p in sorted(root.rglob("*.csv")):
        with open(p, "r", encoding="utf-8-sig", errors="replace") as f:
            names = {h.strip().strip('"') for h in f.readline().strip().split(",")}
        if needed <= names:
            return p, "csv"
    sys.exit(f"No file under {root} has the person columns {sorted(needed)}; edit LABEL_COLS.")


def build_labels(base, year, persons):
    path, kind = find_label_file(base, year)
    cols = list(LABEL_COLS.values())
    raw = pd.read_parquet(path, columns=cols) if kind == "parquet" else pd.read_csv(path, usecols=cols, dtype=str)
    num = {k: pd.to_numeric(raw[c].astype("string").str.strip(), errors="coerce") for k, c in LABEL_COLS.items()}
    key = (num["fsu"] * 1000 + num["hh"]) * 1000 + num["person"]
    lab = pd.DataFrame({"person": key, "age": num["age"], "gender": num["gender"],
                        "education": num["education"], "status": num["status"]}).dropna(subset=["person"])
    lab["person"] = lab["person"].astype("int64")
    lab = lab.drop_duplicates("person")
    m = persons[["row", "person", "hh_key", "split"]].merge(lab, on="person", how="left")
    emp = pd.Series(np.nan, index=m.index)
    emp[m["status"].isin(EMPLOYED)] = 1
    emp[m["status"].isin(NOT_EMPLOYED)] = 0
    emp[~(m["age"] >= 15)] = np.nan
    grad = pd.Series(np.nan, index=m.index)
    ok = m["education"].between(1, 12)
    grad[ok] = m.loc[ok, "education"].isin(GRADUATE).astype(float)
    grad[~(m["age"] >= 25)] = np.nan
    m["employed"], m["graduate"] = emp, grad
    summary = {"source": path.name, "diaries": int(len(m)), "matched_to_person_file": int(m["age"].notna().sum())}
    for lbl in ("employed", "graduate"):
        for sp in ("train", "val", "test"):
            v = m.loc[m["split"] == sp, lbl]
            summary[f"{lbl}_{sp}_n"] = int(v.notna().sum())
            summary[f"{lbl}_{sp}_share_positive"] = round(float(v.mean()), 4) if v.notna().any() else None
    summary["status_codes_seen"] = sorted(int(x) for x in m["status"].dropna().unique())
    summary["education_codes_seen"] = sorted(int(x) for x in m["education"].dropna().unique())
    return m.sort_values("row").reset_index(drop=True), summary


# ---------------------------------------------------------------- inputs, ablations, models
def prepare(batch):
    x = {k: v.long() for k, v in batch.items()}
    x["nact"] = x["nact"].clamp(max=3)
    x["loc"] = x["loc"].clamp(max=3)
    x["paid"] = x["paid"].clamp(max=18)
    x["major"] = x["major"].clamp(max=2)
    x["sim"] = x["sim"].clamp(max=3)
    return x


def ablate(x, ablation):
    if ablation == "major_only":
        extra = (torch.arange(MAX_ACT, device=x["act"].device) > 0).expand_as(x["act"])
        for k in ("act", "loc", "paid", "major"):
            x[k] = x[k].masked_fill(extra, 0)
        x["sim"] = torch.where(x["sim"] == s5.SIM_MASK, x["sim"], torch.zeros_like(x["sim"]))
        x["nact"] = torch.where(x["nact"] == s5.NACT_MASK, x["nact"], x["nact"].clamp(max=1))
    elif ablation == "code_only":
        for k in ("loc", "paid", "major", "sim", "nact"):
            x[k] = torch.zeros_like(x[k])
    return x


def build_model(kind, ablation, seed, vocab_size, device):
    torch.manual_seed(seed)
    m = s5.SetSeqTUSBERT(vocab_size) if kind == "setseq" else s5.FlatTransformer(vocab_size)
    with torch.no_grad():
        m.head.bias.fill_(-math.log(vocab_size))
        if ablation == "no_position":
            m.pos.weight.zero_()
    if ablation == "no_position":
        m.pos.weight.requires_grad_(False)
    return m.to(device)


def day_embedding(model, kind, x):
    if kind == "setseq":
        return model.day_embedding(x)
    B = x["act"].shape[0]   # flat: mean of the token states of the recorded activities
    tok = (model.entry(x) + model.slot_feat(x).unsqueeze(2) + model.pos.weight[:, None, :]
           + model.rank.weight[None, :, :])
    present = x["act"] > 0
    h = model.enc(model.norm_in(tok.reshape(B, N_SLOTS * MAX_ACT, -1)), src_key_padding_mask=~present.reshape(B, -1))
    h = model.norm_out(h)
    p = present.reshape(B, -1, 1).to(h.dtype)
    return (h * p).sum(1) / p.sum(1).clamp(min=1)


# ---------------------------------------------------------------- training
def lr_at(step, total):
    if step < WARMUP_STEPS:
        return LR * (step + 1) / WARMUP_STEPS
    t = (step - WARMUP_STEPS) / max(total - WARMUP_STEPS, 1)
    return LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(t, 1.0))))


def train_step(model, opt, scaler, batch, strategy, ablation, gen, vocab_size, device):
    entry, full = s5.make_mask(batch["act"], strategy, gen)
    x, tgt, w = s5.apply_mask(batch, entry, full, vocab_size)
    x = ablate(x, ablation)
    with s5.autocast(device):
        logits = model(x)
    loss = s5.loss_fn(logits, tgt, w)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    scaler.step(opt)
    scaler.update()
    return float(loss.detach())


@torch.no_grad()
def evaluate(model, data, ablation, vocab_size, device, per_diary=False):
    """Fixed whole-slot masks (same for every model). Optionally per-diary counts for the bootstrap."""
    model.eval()
    gen = torch.Generator(device=device)
    gen.manual_seed(EVAL_SEED)
    n = data["act"].shape[0]
    tp_c = torch.zeros(vocab_size, device=device)
    fp_c, fn_c = torch.zeros_like(tp_c), torch.zeros_like(tp_c)
    loss_sum = n_slots = hit = n_true = 0.0
    rows_all, rows_conc = [], []
    for a in range(0, n, EVAL_BATCH):
        b = take(data, slice(a, a + EVAL_BATCH))
        entry, full = s5.make_mask(b["act"], "slot", gen)
        x, tgt, w = s5.apply_mask(b, entry, full, vocab_size)
        x = ablate(x, ablation)
        with s5.autocast(device):
            logits = model(x).float()
        loss_sum += float((F.binary_cross_entropy_with_logits(logits, tgt, reduction="none") * w).sum())
        n_slots += float(full.sum())
        pred, true = logits > 0, tgt > 0.5
        conc = full & (b["nact"].long() > 1)
        for sel, store in ((full, rows_all), (conc, rows_conc)):
            s = sel.unsqueeze(-1)
            store.append(torch.stack([((pred & true) & s).sum((1, 2)), ((pred & ~true) & s).sum((1, 2)),
                                      ((~pred & true) & s).sum((1, 2))], 1).cpu())
        ps, ts = pred[full], true[full]
        tp_c += (ps & ts).sum(0)
        fp_c += (ps & ~ts).sum(0)
        fn_c += (~ps & ts).sum(0)
        sc, k = logits[full], ts.sum(-1)
        ranks = sc.argsort(-1, descending=True).argsort(-1)
        hit += float(((ranks < k.unsqueeze(-1)) & ts).sum())
        n_true += float(k.sum())
    model.train()
    ca, cc = torch.cat(rows_all).numpy(), torch.cat(rows_conc).numpy()
    f1 = lambda t: float(2 * t[0] / max(2 * t[0] + t[1] + t[2], 1))
    support = (tp_c + fn_c) > 0
    pc = 2 * tp_c / (2 * tp_c + fp_c + fn_c).clamp(min=1)
    res = {"loss_per_slot": round(loss_sum / max(n_slots, 1), 5), "micro_f1": round(f1(ca.sum(0)), 4),
           "macro_f1": round(float(pc[support].mean()), 4), "concurrent_micro_f1": round(f1(cc.sum(0)), 4),
           "recall_at_k": round(hit / max(n_true, 1), 4), "hidden_slots": int(n_slots),
           "hidden_concurrent_slots": int((cc.sum(1) > 0).sum())}
    return (res, ca, cc) if per_diary else res


def train_run(rdir, kind, strategy, ablation, seed, train, val, vocab_size, device):
    rdir.mkdir(parents=True, exist_ok=True)
    done, ckpt_path, best_path, log_path = rdir / "train.done", rdir / "ckpt.pt", rdir / "best.pt", rdir / "log.csv"
    if done.exists():
        return
    n = train["act"].shape[0]
    spe = n // TRAIN_BATCH
    total = MAX_EPOCHS * spe
    model = build_model(kind, ablation, seed, vocab_size, device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    st = {"step": 0, "train_sec": 0.0, "evals": [], "best": float("inf"), "best_epoch": 0, "bad": 0}
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        st = ck["state"]
        log.info(f"{rdir.name}: resuming at step {st['step']}")
    else:
        log_path.write_text("step,epoch,lr,loss\n")
    gen = torch.Generator(device=device)
    perm, perm_epoch = None, -1
    model.train()
    t0 = time.time()
    step = st["step"]
    while step < total and st["bad"] < PATIENCE:
        epoch, k = divmod(step, spe)
        if epoch != perm_epoch:
            perm, perm_epoch = torch.randperm(n, generator=torch.Generator().manual_seed(seed * 1000 + epoch)).to(device), epoch
        for g in opt.param_groups:
            g["lr"] = lr_at(step, total)
        gen.manual_seed(seed * 100_003 + step)
        loss = train_step(model, opt, scaler, take(train, perm[k * TRAIN_BATCH:(k + 1) * TRAIN_BATCH]),
                          strategy, ablation, gen, vocab_size, device)
        step += 1
        if step % 50 == 1:
            with open(log_path, "a") as f:
                f.write(f"{step - 1},{epoch},{opt.param_groups[0]['lr']:.6g},{loss:.5f}\n")
        end = (k == spe - 1)
        if end:
            ev = evaluate(model, val, ablation, vocab_size, device)
            ev["epoch"] = epoch + 1
            st["evals"].append(ev)
            if ev["loss_per_slot"] < st["best"] - 1e-4:
                st["best"], st["best_epoch"], st["bad"] = ev["loss_per_slot"], epoch + 1, 0
                s5.atomic_torch_save(model.state_dict(), best_path)
            else:
                st["bad"] += 1
            log.info(f"{rdir.name}: epoch {epoch + 1} val loss {ev['loss_per_slot']} micro-F1 {ev['micro_f1']} "
                     f"(best epoch {st['best_epoch']}, {st['bad']}/{PATIENCE} without improvement)")
        if step % CKPT_EVERY == 0 or end:
            st["step"] = step
            st["train_sec"] += time.time() - t0
            t0 = time.time()
            s5.atomic_torch_save({"model": model.state_dict(), "opt": opt.state_dict(),
                                  "scaler": scaler.state_dict(), "state": st}, ckpt_path)
    st["step"] = step
    st["train_sec"] += time.time() - t0
    s5.atomic_json(rdir / "train.json", {"run": rdir.name, "model": kind, "masking": strategy, "ablation": ablation,
                                         "seed": seed, "params": s5.n_params(model), "steps": step,
                                         "epochs_run": len(st["evals"]), "best_epoch": st["best_epoch"],
                                         "train_minutes": round(st["train_sec"] / 60, 1), "val_curve": st["evals"]})
    done.touch()
    log.info(f"{rdir.name}: training finished, best epoch {st['best_epoch']}")


def load_best(rdir, kind, ablation, seed, vocab_size, device):
    m = build_model(kind, ablation, seed, vocab_size, device)
    m.load_state_dict(torch.load(rdir / "best.pt", map_location=device, weights_only=False))
    return m.eval()


# ---------------------------------------------------------------- stage: test evaluation
def test_stage(rdir, kind, ablation, seed, test, vocab_size, device):
    if (rdir / "test.done").exists():
        return
    model = load_best(rdir, kind, ablation, seed, vocab_size, device)
    res, ca, cc = evaluate(model, test, ablation, vocab_size, device, per_diary=True)
    np.savez_compressed(rdir / "test_counts.npz", all=ca.astype(np.int32), conc=cc.astype(np.int32))
    s5.atomic_json(rdir / "test.json", res)
    (rdir / "test.done").touch()
    log.info(f"{rdir.name}: test {res}")


# ---------------------------------------------------------------- stage: probes (H2)
@torch.no_grad()
def embed(model, kind, data, ablation, device):
    out = []
    for a in range(0, data["act"].shape[0], EVAL_BATCH):
        x = ablate(prepare(take(data, slice(a, a + EVAL_BATCH))), ablation)
        with s5.autocast(device):
            out.append(day_embedding(model, kind, x).float())
    return torch.cat(out)


def auroc(score, y):
    order = score.argsort()
    ranks = torch.empty_like(score)
    ranks[order] = torch.arange(1, len(score) + 1, device=score.device, dtype=score.dtype)
    npos = y.sum()
    nneg = len(y) - npos
    return float((ranks[y > 0.5].sum() - npos * (npos + 1) / 2) / (npos * nneg).clamp(min=1))


def fit_probe(xtr, ytr, xte, seed):
    mu, sd = xtr.mean(0), xtr.std(0).clamp(min=1e-6)
    xtr, xte = (xtr - mu) / sd, (xte - mu) / sd
    torch.manual_seed(seed)
    lin = torch.nn.Linear(xtr.shape[1], 1).to(xtr.device)
    pos = ytr.mean().clamp(1e-3, 1 - 1e-3)
    opt = torch.optim.Adam(lin.parameters(), lr=0.01, weight_decay=1e-4)
    for _ in range(300):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(lin(xtr).squeeze(1), ytr, pos_weight=(1 - pos) / pos)
        loss.backward()
        opt.step()
    with torch.no_grad():
        return lin(xte).squeeze(1)


def probe_metrics(score, y):
    pred = score > 0
    tp = float((pred & (y > 0.5)).sum())
    tn = float((~pred & (y < 0.5)).sum())
    fp = float((pred & (y < 0.5)).sum())
    fn = float((~pred & (y > 0.5)).sum())
    ba = 0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1))
    return {"balanced_accuracy": round(ba, 4), "f1": round(2 * tp / max(2 * tp + fp + fn, 1), 4),
            "auroc": round(auroc(score, y), 4)}


def probe_stage(rdir, kind, ablation, seed, probe_sets, vocab_size, device):
    if (rdir / "probe.done").exists():
        return
    model = load_best(rdir, kind, ablation, seed, vocab_size, device)
    res, arrays = {}, {}
    for lbl, (dtr, ytr, dte, yte) in probe_sets.items():
        xtr, xte = embed(model, kind, dtr, ablation, device), embed(model, kind, dte, ablation, device)
        score = fit_probe(xtr, ytr, xte, PROBE_SEED)
        g = torch.Generator().manual_seed(PROBE_SEED)
        ytr_c = ytr[torch.randperm(len(ytr), generator=g).to(device)]
        yte_c = yte[torch.randperm(len(yte), generator=g).to(device)]
        score_c = fit_probe(xtr, ytr_c, xte, PROBE_SEED)
        r, rc = probe_metrics(score, yte), probe_metrics(score_c, yte_c)
        r["control_balanced_accuracy"] = rc["balanced_accuracy"]
        r["selectivity"] = round(r["balanced_accuracy"] - rc["balanced_accuracy"], 4)
        res[lbl] = r
        arrays[lbl] = (score > 0).cpu().numpy()
    np.savez_compressed(rdir / "probe_preds.npz", **arrays)
    s5.atomic_json(rdir / "probe.json", res)
    (rdir / "probe.done").touch()
    log.info(f"{rdir.name}: probes {res}")


# ---------------------------------------------------------------- stage: perturbations (H3)
def roll_slots(x, shift):
    idx = (torch.arange(N_SLOTS, device=shift.device).view(1, -1) - shift.view(-1, 1)) % N_SLOTS
    return {k: torch.gather(v, 1, idx.view(*idx.shape, *([1] * (v.dim() - 2))).expand_as(v)) for k, v in x.items()}


@torch.no_grad()
def perturb_stage(rdir, kind, ablation, seed, pert, vocab_size, device):
    if (rdir / "perturb.done").exists():
        return
    model = load_best(rdir, kind, ablation, seed, vocab_size, device)
    g = torch.Generator().manual_seed(PERTURB_SEED)
    n = pert["act"].shape[0]
    shifts = torch.randint(4, 13, (n,), generator=g).to(device)       # 2 to 6 hours
    partner = torch.randperm(n, generator=g).to(device)               # a different diary, for scale
    re, tm, ref, has = [], [], [], []
    for a in range(0, n, EVAL_BATCH):
        sl = slice(a, a + EVAL_BATCH)
        x = prepare(take(pert, sl))
        multi = (x["act"] > 0).sum(-1) >= 2
        x_re = {}
        for k, v in x.items():
            if v.dim() == 3:
                sw = v.clone()
                sw[:, :, [0, 1]] = v[:, :, [1, 0]]
                x_re[k] = torch.where(multi.unsqueeze(-1), sw, v)
            else:
                x_re[k] = v
        x_tm = roll_slots(x, shifts[sl])
        x_ot = prepare(take(pert, partner[sl]))
        with s5.autocast(device):
            e, e_re, e_tm, e_ot = (day_embedding(model, kind, ablate(z, ablation)).float() for z in (x, x_re, x_tm, x_ot))
        dist = lambda u, v: (1 - F.cosine_similarity(u, v, dim=1)).clamp(min=0)
        re.append(dist(e, e_re).cpu())
        tm.append(dist(e, e_tm).cpu())
        ref.append(dist(e, e_ot).cpu())
        has.append(multi.any(1).cpu())
    re, tm, ref, has = (torch.cat(t).numpy() for t in (re, tm, ref, has))
    np.savez_compressed(rdir / "perturb.npz", reorder=re, timing=tm, other=ref, has_multi=has)
    scale = float(ref.mean())
    res = {"mean_distance_other_diary": round(scale, 5),
           "reorder_mean": float(re[has].mean()), "timing_mean": float(tm.mean()),
           "reorder_relative": round(float(re[has].mean()) / scale, 5), "timing_relative": round(float(tm.mean()) / scale, 5)}
    s5.atomic_json(rdir / "perturb.json", res)
    (rdir / "perturb.done").touch()
    log.info(f"{rdir.name}: perturbation {res}")


# ---------------------------------------------------------------- analysis
def hh_bootstrap(hh, mats, stat, n_boot=N_BOOT, seed=BOOT_SEED):
    """mats: list of per-diary count matrices (N x c). Returns the stat for each, and n_boot resampled
    values of stat(mats[0]) - stat(mats[1]), resampling households with replacement."""
    codes, inv = np.unique(hh, return_inverse=True)
    H = len(codes)
    agg = []
    for m in mats:
        a = np.zeros((H, m.shape[1]))
        np.add.at(a, inv, m)
        agg.append(a)
    point = [stat(a.sum(0)) for a in agg]
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, H, H), minlength=H)
        diffs[b] = stat(w @ agg[0]) - stat(w @ agg[1])
    return point, diffs


def f1_stat(t):
    return 2 * t[0] / max(2 * t[0] + t[1] + t[2], 1)


def ba_stat(t):  # t = tp, tn, fp, fn
    return 0.5 * (t[0] / max(t[0] + t[3], 1) + t[1] / max(t[1] + t[2], 1))


def mean_stat(t):
    return t[0] / max(t[1], 1)


def ci(d):
    return [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]


def analyse(out, runs, test_hh, probe_test, pert_hh):
    res_dir = out / "results"
    res_dir.mkdir(exist_ok=True)
    rows = []
    for r in runs:
        d = out / "runs" / r["name"]
        if not (d / "test.done").exists():
            continue
        row = {**{k: r[k] for k in ("name", "kind", "strategy", "ablation", "seed")},
               **{k: json.loads((d / "train.json").read_text())[k] for k in ("params", "best_epoch", "epochs_run", "train_minutes")},
               **{f"test_{k}": v for k, v in json.loads((d / "test.json").read_text()).items()}}
        if (d / "probe.done").exists():
            for lbl, v in json.loads((d / "probe.json").read_text()).items():
                row.update({f"probe_{lbl}_{k}": x for k, x in v.items()})
        if (d / "perturb.done").exists():
            row.update({f"perturb_{k}": v for k, v in json.loads((d / "perturb.json").read_text()).items()})
        rows.append(row)
    if not rows:
        return None
    per_run = pd.DataFrame(rows)
    per_run.to_csv(res_dir / "per_run.csv", index=False)
    summary = {}

    def group(kind, strategy, ablation):
        return [r for r in runs if (r["kind"], r["strategy"], r["ablation"]) == (kind, strategy, ablation)
                and (out / "runs" / r["name"] / "test.done").exists()]

    def mean_sd(df, col):
        v = df[col].dropna()
        return f"{v.mean():.4f} ± {v.std(ddof=1):.4f}" if len(v) > 1 else (f"{v.mean():.4f}" if len(v) else "")

    # H1: set-sequence vs flat, seeds paired, counts pooled over seeds
    a, b = group("setseq", "slot", "none"), group("flat", "slot", "none")
    seeds = sorted({r["seed"] for r in a} & {r["seed"] for r in b})
    h1_rows = []
    if seeds:
        load = lambda r, key: np.load(out / "runs" / r["name"] / "test_counts.npz")[key]
        A = {s: r for r in a for s in [r["seed"]]}
        Bm = {s: r for r in b for s in [r["seed"]]}
        for key, label in (("all", "micro_f1_all_hidden_slots"), ("conc", "micro_f1_concurrent_slots")):
            ma = sum(load(A[s], key) for s in seeds)
            mb = sum(load(Bm[s], key) for s in seeds)
            (pa, pb), d = hh_bootstrap(test_hh, [ma, mb], f1_stat)
            per_seed = [round(f1_stat(load(A[s], key).sum(0)) - f1_stat(load(Bm[s], key).sum(0)), 4) for s in seeds]
            entry = {"metric": label, "seeds": len(seeds), "setseq": round(pa, 4), "flat": round(pb, 4),
                     "difference": round(pa - pb, 4), "ci95": ci(d),
                     "per_seed_difference": per_seed, "seeds_favouring_setseq": int(sum(x > 0 for x in per_seed)),
                     "seed_sd_of_difference": round(float(np.std(per_seed, ddof=1)), 4) if len(per_seed) > 1 else None}
            if key == "all":
                entry["non_inferiority_margin"] = NI_MARGIN
                entry["non_inferior"] = bool(np.percentile(d, 2.5) > -NI_MARGIN)
                entry["p_inferior_by_margin"] = round(float((d <= -NI_MARGIN).mean()), 4)
            else:
                entry["superior"] = bool(np.percentile(d, 2.5) > 0)
                entry["p_one_sided"] = round(float((d <= 0).mean()), 4)
            h1_rows.append(entry)
        summary["H1"] = h1_rows
        pd.DataFrame(h1_rows).to_csv(res_dir / "h1_table.csv", index=False)

    # H2: probes per masking strategy; structured masking vs activity masking
    h2_rows = []
    for lbl, (y, hh) in probe_test.items():
        yy = y.astype(bool)
        groups = {s: group("setseq", s, "none") for s in ("slot", "span", "activity")}
        pooled = {}
        for s, rs in groups.items():
            rs = [r for r in rs if (out / "runs" / r["name"] / "probe.done").exists()]
            if not rs:
                continue
            m = 0
            for r in rs:
                p = np.load(out / "runs" / r["name"] / "probe_preds.npz")[lbl]
                m = m + np.stack([p & yy, ~p & ~yy, p & ~yy, ~p & yy], 1).astype(np.int32)
            pooled[s] = m
            df = per_run[(per_run["kind"] == "setseq") & (per_run["strategy"] == s) & (per_run["ablation"] == "none")]
            h2_rows.append({"label": lbl, "masking": s, "seeds": len(rs),
                            "balanced_accuracy": mean_sd(df, f"probe_{lbl}_balanced_accuracy"),
                            "auroc": mean_sd(df, f"probe_{lbl}_auroc"),
                            "selectivity": mean_sd(df, f"probe_{lbl}_selectivity")})
        for s in ("slot", "span"):
            if s in pooled and "activity" in pooled:
                (pa, pb), d = hh_bootstrap(hh, [pooled[s], pooled["activity"]], ba_stat)
                h2_rows.append({"label": lbl, "masking": f"{s} minus activity", "difference": round(pa - pb, 4),
                                "ci95": ci(d), "p_one_sided": round(float((d <= 0).mean()), 4),
                                "better": bool(np.percentile(d, 2.5) > 0)})
    if h2_rows:
        summary["H2"] = h2_rows
        pd.DataFrame(h2_rows).to_csv(res_dir / "h2_table.csv", index=False)

    # H3: relative change of the day embedding
    h3_rows = []
    for kind in ("setseq", "flat"):
        rs = [r for r in group(kind, "slot", "none") if (out / "runs" / r["name"] / "perturb.done").exists()]
        if rs:
            df = per_run[per_run["name"].isin([r["name"] for r in rs])]
            h3_rows.append({"model": kind, "seeds": len(rs),
                            "reorder_relative": mean_sd(df, "perturb_reorder_relative"),
                            "timing_relative": mean_sd(df, "perturb_timing_relative")})
    rs_a = [r for r in group("setseq", "slot", "none") if (out / "runs" / r["name"] / "perturb.done").exists()]
    rs_b = [r for r in group("flat", "slot", "none") if (out / "runs" / r["name"] / "perturb.done").exists()]
    common = sorted({r["seed"] for r in rs_a} & {r["seed"] for r in rs_b})
    if common:
        def rel(r, key):
            z = np.load(out / "runs" / r["name"] / "perturb.npz")
            return z[key] / z["other"].mean()
        A = {r["seed"]: r for r in rs_a}
        Bm = {r["seed"]: r for r in rs_b}
        ta = np.mean([rel(A[s], "timing") for s in common], 0)
        tb = np.mean([rel(Bm[s], "timing") for s in common], 0)
        ones = np.ones_like(ta)
        (pa, pb), d = hh_bootstrap(pert_hh, [np.stack([ta, ones], 1), np.stack([tb, ones], 1)], mean_stat)
        per_seed = [round(float(rel(A[s], "timing").mean() - rel(Bm[s], "timing").mean()), 5) for s in common]
        h3_rows.append({"model": "timing: setseq minus flat", "seeds": len(common), "difference": round(pa - pb, 5),
                        "ci95": [round(float(np.percentile(d, 2.5)), 5), round(float(np.percentile(d, 97.5)), 5)],
                        "setseq_at_least_as_sensitive": bool(np.percentile(d, 2.5) > -0.0),
                        "per_seed_difference": per_seed, "seeds_favouring_setseq": int(sum(x >= 0 for x in per_seed))})
    if h3_rows:
        summary["H3"] = h3_rows
        pd.DataFrame(h3_rows).to_csv(res_dir / "h3_table.csv", index=False)

    # ablations vs the full model (same seeds)
    ab_rows = []
    full = {r["seed"]: r for r in group("setseq", "slot", "none")}
    for ab in ("major_only", "no_position", "code_only"):
        rs = group("setseq", "slot", ab)
        common = sorted({r["seed"] for r in rs} & set(full))
        if not common:
            continue
        df = per_run[per_run["name"].isin([r["name"] for r in rs])]
        row = {"ablation": ab, "seeds": len(common), "test_micro_f1": mean_sd(df, "test_micro_f1"),
               "test_concurrent_micro_f1": mean_sd(df, "test_concurrent_micro_f1")}
        A = {r["seed"]: r for r in rs}
        for key in ("all", "conc"):
            ma = sum(np.load(out / "runs" / A[s]["name"] / "test_counts.npz")[key] for s in common)
            mb = sum(np.load(out / "runs" / full[s]["name"] / "test_counts.npz")[key] for s in common)
            (pa, pb), d = hh_bootstrap(test_hh, [ma, mb], f1_stat)
            row[f"{key}_difference_vs_full"] = round(pa - pb, 4)
            row[f"{key}_ci95"] = ci(d)
        if "probe_employed_balanced_accuracy" in df:
            row["probe_employed_balanced_accuracy"] = mean_sd(df, "probe_employed_balanced_accuracy")
        ab_rows.append(row)
    if ab_rows:
        summary["ablations"] = ab_rows
        pd.DataFrame(ab_rows).to_csv(res_dir / "ablation_table.csv", index=False)

    # model-level means
    grp = per_run.groupby(["kind", "strategy", "ablation"])
    summary["by_model"] = [{"model": k[0], "masking": k[1], "ablation": k[2], "runs": int(len(g)),
                            "test_micro_f1": mean_sd(g, "test_micro_f1"), "test_macro_f1": mean_sd(g, "test_macro_f1"),
                            "test_concurrent_micro_f1": mean_sd(g, "test_concurrent_micro_f1"),
                            "best_epoch": mean_sd(g, "best_epoch"), "train_minutes": mean_sd(g, "train_minutes")}
                           for k, g in grp]
    s5.atomic_json(res_dir / "study1_results.json", summary)
    return summary


# ---------------------------------------------------------------- main
def expand_plan():
    return [{"name": run_name(k, s, ab, sd), "kind": k, "strategy": s, "ablation": ab, "seed": sd}
            for k, s, ab, seeds in PLAN for sd in seeds]


def main():
    global SEEDS, ABLATION_SEEDS, MAX_EPOCHS, N_VAL_EARLY, N_PROBE_TRAIN, N_PERTURB, N_BOOT, PLAN, TRAIN_BATCH, CKPT_EVERY, WARMUP_STEPS
    step4 = BASE / "analysis" / "step4"
    out = BASE / "analysis" / "step6"
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(out)
    info = s5.device_info()
    device = torch.device(info["device"])
    log.info(f"Step 6 (Study 1, TUS {YEAR}); device {info}")
    persons = pd.read_parquet(step4 / f"persons_{YEAR}.parquet")
    if device.type == "cpu":
        log.info("No CUDA GPU: tiny CPU test only.")
        persons = persons.groupby("split").head(1500)
        MAX_EPOCHS, N_VAL_EARLY, N_PROBE_TRAIN, N_PERTURB, N_BOOT = 2, 300, 1000, 200, 100
        TRAIN_BATCH, CKPT_EVERY, WARMUP_STEPS = 64, 10, 5
        PLAN = [("setseq", "slot", "none", [1]), ("flat", "slot", "none", [1]),
                ("setseq", "span", "none", [1]), ("setseq", "activity", "none", [1]),
                ("setseq", "slot", "code_only", [1])]
    vocab = json.loads((step4 / "vocab.json").read_text())
    vocab_size = max(vocab.values()) + 1

    labelled, label_summary = build_labels(BASE, YEAR, persons)
    (out / "results").mkdir(exist_ok=True)
    s5.atomic_json(out / "results" / "label_summary.json", label_summary)
    log.info(f"labels: {label_summary}")

    rng = np.random.default_rng(0)
    split_rows = {sp: labelled.loc[labelled["split"] == sp, "row"].to_numpy() for sp in ("train", "val", "test")}
    val_rows = np.sort(rng.choice(split_rows["val"], size=min(N_VAL_EARLY, len(split_rows["val"])), replace=False))
    train = load_rows(step4, YEAR, split_rows["train"], device)
    val = load_rows(step4, YEAR, val_rows, device)
    test = load_rows(step4, YEAR, split_rows["test"], device)
    test_hh = labelled.set_index("row").loc[split_rows["test"], "hh_key"].to_numpy()
    log.info(f"diaries: train {len(split_rows['train']):,}, early-stopping val {len(val_rows):,}, test {len(split_rows['test']):,}")

    probe_sets, probe_test = {}, {}
    by_row = labelled.set_index("row")
    for lbl in ("employed", "graduate"):
        tr = by_row.loc[split_rows["train"], lbl].dropna()
        tr_rows = np.sort(rng.choice(tr.index.to_numpy(), size=min(N_PROBE_TRAIN, len(tr)), replace=False))
        te = by_row.loc[split_rows["test"], lbl].dropna()
        te_rows = te.index.to_numpy()
        probe_sets[lbl] = (load_rows(step4, YEAR, tr_rows, device),
                           torch.tensor(by_row.loc[tr_rows, lbl].to_numpy(), dtype=torch.float32, device=device),
                           load_rows(step4, YEAR, te_rows, device),
                           torch.tensor(te.to_numpy(), dtype=torch.float32, device=device))
        probe_test[lbl] = (te.to_numpy(), by_row.loc[te_rows, "hh_key"].to_numpy())
    pert_rows = np.sort(rng.choice(split_rows["test"], size=min(N_PERTURB, len(split_rows["test"])), replace=False))
    pert = load_rows(step4, YEAR, pert_rows, device)
    pert_hh = by_row.loc[pert_rows, "hh_key"].to_numpy()

    runs = expand_plan()
    log.info(f"{len(runs)} runs planned")
    for i, r in enumerate(runs, 1):
        rdir = out / "runs" / r["name"]
        log.info(f"--- run {i}/{len(runs)}: {r['name']}")
        train_run(rdir, r["kind"], r["strategy"], r["ablation"], r["seed"], train, val, vocab_size, device)
        test_stage(rdir, r["kind"], r["ablation"], r["seed"], test, vocab_size, device)
        probe_stage(rdir, r["kind"], r["ablation"], r["seed"], probe_sets, vocab_size, device)
        if r["strategy"] == "slot" and r["ablation"] == "none":
            perturb_stage(rdir, r["kind"], r["ablation"], r["seed"], pert, vocab_size, device)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        analyse(out, runs, test_hh, probe_test, pert_hh)   # tables are refreshed after every run
    summary = analyse(out, runs, test_hh, probe_test, pert_hh)
    log.info("Step 6 finished. Tables in analysis/step6/results")
    log.info(json.dumps({k: summary.get(k) for k in ("H1", "H2", "H3")}, indent=1, default=str))


if __name__ == "__main__":
    main()
