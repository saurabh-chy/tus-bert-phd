"""
TUS Step 5: pilot of TUS-BERT on a laptop GPU (proposal Section 6.4).

What the pilot measures, on a sample of the Step 4 diaries:
  1. Data shape: slots with 1, 2 or 3 activities; tokens per diary.
  2. Speed and memory: for each model and batch size, peak GPU memory, seconds per
     step, diaries per second, and the estimated time of one full training epoch.
  3. Short training runs (default 2 epochs on 50,000 diaries) of:
       setseq + slot masking      (TUS-BERT, the proposed model)
       setseq + activity masking
       setseq + span masking
       flat   + slot masking      (flattened transformer baseline)
     each evaluated on the same fixed whole-slot masks of 10,000 validation diaries
     (micro and macro F1, overall and on slots with concurrent activities).
  Pilot numbers are for planning, not for the papers: the runs are short.

Outputs (in <BASE>/analysis/step5/):
  benchmark.json, runs/<name>/{ckpt.pt, log.csv, result.json}, data_profile.json,
  pilot_summary.json and pilot_summary.csv (aggregate figures, safe to commit).

RESUMING AFTER A CRASH: run again. Finished benchmarks and runs are skipped; an
unfinished run continues from its last checkpoint (saved every CKPT_EVERY steps).

Needs: pandas, numpy, pyarrow, torch (CUDA build: see pytorch.org "Get Started").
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
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------- settings
BASE = Path(r"D:\My Activity Dataset for new PhD Lincoln")
PILOT_VERSION = "v2"            # results go to analysis/step5/<PILOT_VERSION>
YEAR = 2024                     # Study 1 pilot uses the 2024 training split
N_TRAIN, N_VAL = 400_000, 20_000  # v2: the whole 2024 training split (316,269 diaries)
D_MODEL, N_LAYERS, N_HEADS, D_FFN, DROPOUT = 256, 4, 4, 1024, 0.1
MASK_RATE = 0.15
BENCH_BATCHES = [128, 256, 512]
BENCH_WARMUP, BENCH_STEPS = 5, 30
TRAIN_BATCH = 512               # v1 pilot: fastest, 1.5 GB peak on the RTX 4050
EPOCHS = 5
LR, WARMUP_STEPS, WEIGHT_DECAY = 3e-4, 500, 0.01
CKPT_EVERY = 200
SEED, EVAL_SEED = 42, 2026
RUNS = [("setseq", "slot"), ("setseq", "activity"), ("setseq", "span"), ("flat", "slot")]
FULL_EPOCHS_PLANNED = 30        # used only for the time estimate of a full run

N_SLOTS, MAX_ACT = 48, 3
PAD, MASK = 0, 1                # activity indices from Step 4 vocab.json
LOC_MASK, PAID_MASK, MAJOR_MASK, SIM_MASK, NACT_MASK = 4, 19, 3, 4, 4
FIELDS = ["act", "loc", "paid", "major", "nact", "sim"]

log = logging.getLogger("step5")


# ---------------------------------------------------------------- helpers
def setup_logging(out):
    log.setLevel(logging.INFO)
    if not log.handlers:
        fmt = logging.Formatter("%(asctime)s %(message)s")
        for h in (logging.FileHandler(out / "step5.log", encoding="utf-8"), logging.StreamHandler(sys.stdout)):
            h.setFormatter(fmt)
            log.addHandler(h)
    log.propagate = False


def atomic_json(path, obj):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def atomic_torch_save(obj, path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def device_info():
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        return {"device": "cuda", "gpu": p.name, "gpu_memory_GB": round(p.total_memory / 1024**3, 2),
                "torch": torch.__version__, "cuda": torch.version.cuda}
    return {"device": "cpu", "torch": torch.__version__}


# ---------------------------------------------------------------- data
def load_split(step4, year, split, n, seed, device):
    persons = pd.read_parquet(step4 / f"persons_{year}.parquet", columns=["row", "split"])
    rows = persons.loc[persons["split"] == split, "row"].to_numpy()
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(rows, size=min(n, len(rows)), replace=False))
    data = {}
    for k in FIELDS:
        mm = np.load(step4 / f"{k}_{year}.npy", mmap_mode="r")
        data[k] = torch.from_numpy(np.ascontiguousarray(mm[rows]).astype(np.int16)).to(device)
    return data, rows


def take(data, idx):
    return {k: v[idx] for k, v in data.items()}


def data_profile(data):
    nact = data["nact"].long().clamp(max=3)
    tokens = (data["act"] > 0).sum(dim=(1, 2)).float()
    counts = torch.bincount(nact.flatten(), minlength=4).cpu().numpy()
    tot = counts.sum()
    return {"diaries": int(nact.shape[0]),
            "slot_share_0_1_2_3_activities": [round(float(c / tot), 4) for c in counts],
            "tokens_per_diary_mean": round(float(tokens.mean()), 1),
            "tokens_per_diary_p95": float(torch.quantile(tokens, 0.95)),
            "tokens_per_diary_max": float(tokens.max())}


# ---------------------------------------------------------------- masking
def ensure_one(m, eligible, gen):
    """Make sure every diary with an eligible position has at least one masked position."""
    none = (~m.flatten(1).any(1)) & eligible.flatten(1).any(1)
    if none.any():
        scores = torch.rand(eligible.shape, generator=gen, device=eligible.device).masked_fill(~eligible, -1.0)
        pick = scores.flatten(1).argmax(1)
        add = torch.zeros_like(m.flatten(1))
        add[torch.arange(len(pick), device=m.device), pick] = True
        m = m | (add.view_as(m) & none.view(-1, *([1] * (m.dim() - 1))))
    return m


def make_mask(act, strategy, gen, rate=MASK_RATE):
    """Returns entry mask (B,48,3) and full-slot mask (B,48)."""
    B, dev = act.shape[0], act.device
    valid = act > 0
    has = valid.any(-1)
    if strategy == "activity":
        entry = (torch.rand(act.shape, generator=gen, device=dev) < rate) & valid
        entry = ensure_one(entry, valid, gen)
        full = (entry | ~valid).all(-1) & has
        return entry, full
    if strategy == "slot":
        slot = (torch.rand((B, N_SLOTS), generator=gen, device=dev) < rate) & has
    elif strategy == "span":
        k = 3  # three spans of 1-4 slots: about 15% of the day on average
        starts = torch.randint(0, N_SLOTS, (B, k), generator=gen, device=dev)
        lens = torch.randint(1, 5, (B, k), generator=gen, device=dev)
        pos = torch.arange(N_SLOTS, device=dev).view(1, 1, N_SLOTS)
        slot = ((pos >= starts[..., None]) & (pos < (starts + lens)[..., None])).any(1) & has
    else:
        raise ValueError(strategy)
    slot = ensure_one(slot, has, gen)
    return slot[..., None] & valid, slot


def apply_mask(batch, entry, full, vocab_size):
    x = {k: v.long() for k, v in batch.items()}
    x["nact"] = x["nact"].clamp(max=3)
    x["act"] = x["act"].masked_fill(entry, MASK)
    x["loc"] = x["loc"].clamp(max=3).masked_fill(entry, LOC_MASK)
    x["paid"] = x["paid"].clamp(max=18).masked_fill(entry, PAID_MASK)
    x["major"] = x["major"].clamp(max=2).masked_fill(entry, MAJOR_MASK)
    x["sim"] = x["sim"].clamp(max=3).masked_fill(full, SIM_MASK)
    x["nact"] = x["nact"].masked_fill(full, NACT_MASK)
    # A fully masked slot becomes ONE mask token, so no model can count its hidden activities
    # (in pilot v1 the flat model saw one mask token per hidden activity).
    extra = full.unsqueeze(-1) & (torch.arange(MAX_ACT, device=full.device) > 0)
    for k in ("act", "loc", "paid", "major"):
        x[k] = x[k].masked_fill(extra, 0)
    true = batch["act"].long()
    B = true.shape[0]
    tgt = torch.zeros(B, N_SLOTS, vocab_size, device=true.device)
    tgt.scatter_(2, true.masked_fill(~entry, PAD), 1.0)
    vis = torch.zeros_like(tgt)
    vis.scatter_(2, true.masked_fill(entry, PAD), 1.0)   # codes still visible in a partly masked slot
    tgt[..., PAD] = 0
    vis[..., PAD] = 0
    weight = entry.any(-1, keepdim=True).float() * (1.0 - vis * (1.0 - tgt))
    return x, tgt, weight


# ---------------------------------------------------------------- models
class EntryEmbed(nn.Module):
    def __init__(self, vocab_size, d):
        super().__init__()
        self.act = nn.Embedding(vocab_size, d, padding_idx=PAD)
        self.loc = nn.Embedding(LOC_MASK + 1, d)
        self.paid = nn.Embedding(PAID_MASK + 1, d)
        self.major = nn.Embedding(MAJOR_MASK + 1, d)

    def forward(self, x):
        return self.act(x["act"]) + self.loc(x["loc"]) + self.paid(x["paid"]) + self.major(x["major"])


class SlotFeatures(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.sim = nn.Embedding(SIM_MASK + 1, d)
        self.nact = nn.Embedding(NACT_MASK + 1, d)

    def forward(self, x):
        return self.sim(x["sim"]) + self.nact(x["nact"])


def encoder(d, layers, heads, ffn, drop):
    layer = nn.TransformerEncoderLayer(d, heads, ffn, drop, activation="gelu", batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


class SetSeqTUSBERT(nn.Module):
    """Activities in a slot pooled as a set (DeepSets, masked mean); slots read in order."""
    def __init__(self, vocab_size, d=D_MODEL, layers=N_LAYERS, heads=N_HEADS, ffn=D_FFN, drop=DROPOUT):
        super().__init__()
        self.entry = EntryEmbed(vocab_size, d)
        self.phi = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.slot_feat = SlotFeatures(d)
        self.pos = nn.Embedding(N_SLOTS, d)
        self.norm_in, self.drop = nn.LayerNorm(d), nn.Dropout(drop)
        self.enc = encoder(d, layers, heads, ffn, drop)
        self.norm_out = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size)

    def slot_states(self, x):
        e = self.phi(self.entry(x))                                  # (B,48,3,d)
        present = (x["act"] > 0).unsqueeze(-1).to(e.dtype)
        pooled = (e * present).sum(2) / present.sum(2).clamp(min=1)  # order-invariant
        h = pooled + self.slot_feat(x) + self.pos.weight
        return self.norm_out(self.enc(self.drop(self.norm_in(h))))

    def forward(self, x):
        return self.head(self.slot_states(x))

    def day_embedding(self, x):
        h = self.slot_states(x)
        s = (x["act"] > 0).any(-1).unsqueeze(-1).to(h.dtype)
        return (h * s).sum(1) / s.sum(1).clamp(min=1)


class FlatTransformer(nn.Module):
    """Baseline: every activity is its own token, with slot and listing-position embeddings."""
    def __init__(self, vocab_size, d=D_MODEL, layers=N_LAYERS, heads=N_HEADS, ffn=D_FFN, drop=DROPOUT):
        super().__init__()
        self.entry = EntryEmbed(vocab_size, d)
        self.slot_feat = SlotFeatures(d)
        self.pos = nn.Embedding(N_SLOTS, d)
        self.rank = nn.Embedding(MAX_ACT, d)
        self.norm_in, self.drop = nn.LayerNorm(d), nn.Dropout(drop)
        self.enc = encoder(d, layers, heads, ffn, drop)
        self.norm_out = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size)

    def forward(self, x):
        B = x["act"].shape[0]
        tok = self.entry(x) + self.slot_feat(x).unsqueeze(2) + self.pos.weight[:, None, :] + self.rank.weight[None, :, :]
        present = x["act"] > 0
        h = self.enc(self.drop(self.norm_in(tok.reshape(B, N_SLOTS * MAX_ACT, -1))),
                     src_key_padding_mask=~present.reshape(B, -1))
        h = self.norm_out(h).reshape(B, N_SLOTS, MAX_ACT, -1)
        p = present.unsqueeze(-1).to(h.dtype)
        return self.head((h * p).sum(2) / p.sum(2).clamp(min=1))


def build_model(kind, vocab_size, device):
    torch.manual_seed(SEED)
    m = SetSeqTUSBERT(vocab_size) if kind == "setseq" else FlatTransformer(vocab_size)
    with torch.no_grad():   # start near the true base rate (about 1 code per slot) instead of p = 0.5
        m.head.bias.fill_(-math.log(vocab_size))
    return m.to(device)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ---------------------------------------------------------------- training pieces
def autocast(device):
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda")


def loss_fn(logits, tgt, weight):
    """Multi-label BCE, summed over activity codes and averaged over masked slots."""
    raw = F.binary_cross_entropy_with_logits(logits.float(), tgt, reduction="none")
    n_slots = (weight.amax(-1) > 0).sum()
    return (raw * weight).sum() / n_slots.clamp(min=1)


def train_step(model, opt, scaler, batch, strategy, gen, vocab_size, device):
    entry, full = make_mask(batch["act"], strategy, gen)
    x, tgt, w = apply_mask(batch, entry, full, vocab_size)
    with autocast(device):
        logits = model(x)
    loss = loss_fn(logits, tgt, w)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt)
    scaler.update()
    return float(loss.detach())


@torch.no_grad()
def evaluate(model, val, vocab_size, device, batch_size=None):
    """Same fixed whole-slot masks for every model: micro and macro F1, overall and on concurrent slots."""
    model.eval()
    batch_size = batch_size or 2 * TRAIN_BATCH
    gen = torch.Generator(device=device)
    gen.manual_seed(EVAL_SEED)
    n = val["act"].shape[0]
    tp = torch.zeros(vocab_size, device=device)
    fp, fn = torch.zeros_like(tp), torch.zeros_like(tp)
    ctp = cfp = cfn = 0.0
    hit, n_true = 0.0, 0.0
    loss_sum, w_sum = 0.0, 0.0
    for a in range(0, n, batch_size):
        b = take(val, slice(a, a + batch_size))
        entry, full = make_mask(b["act"], "slot", gen)
        x, tgt, w = apply_mask(b, entry, full, vocab_size)
        with autocast(device):
            logits = model(x)
        loss_sum += float((F.binary_cross_entropy_with_logits(logits.float(), tgt, reduction="none") * w).sum())
        w_sum += float((w.amax(-1) > 0).sum())
        sel = full                                   # evaluated slots
        pred = (logits.float() > 0)[sel]
        true = tgt[sel] > 0.5
        # threshold-free: share of true codes found among the top-k scores (k = codes in the slot)
        scores = logits.float()[sel]
        k = true.sum(-1)
        ranks = scores.argsort(-1, descending=True).argsort(-1)
        hit += float(((ranks < k.unsqueeze(-1)) & true).sum())
        n_true += float(k.sum())
        tp += (pred & true).sum(0)
        fp += (pred & ~true).sum(0)
        fn += (~pred & true).sum(0)
        conc = (b["nact"].long() > 1)[sel]
        if conc.any():
            ctp += float((pred[conc] & true[conc]).sum())
            cfp += float((pred[conc] & ~true[conc]).sum())
            cfn += float((~pred[conc] & true[conc]).sum())
    model.train()
    micro = float(2 * tp.sum() / (2 * tp.sum() + fp.sum() + fn.sum()).clamp(min=1))
    support = (tp + fn) > 0
    f1 = 2 * tp / (2 * tp + fp + fn).clamp(min=1)
    macro = float(f1[support].mean()) if support.any() else 0.0
    conc_micro = 2 * ctp / max(2 * ctp + cfp + cfn, 1)
    return {"val_loss_per_slot": round(loss_sum / max(w_sum, 1), 5), "micro_f1": round(micro, 4),
            "macro_f1": round(macro, 4), "concurrent_slots_micro_f1": round(conc_micro, 4),
            "recall_at_k": round(hit / max(n_true, 1), 4)}


def lr_at(step, total):
    if step < WARMUP_STEPS:
        return LR * (step + 1) / WARMUP_STEPS
    t = (step - WARMUP_STEPS) / max(total - WARMUP_STEPS, 1)
    return LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(t, 1.0))))


def make_optim(model, device):
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    return opt, scaler


# ---------------------------------------------------------------- stage 1: speed and memory
def benchmark(out, train, vocab_size, device, n_full_train):
    path = out / "benchmark.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    n = train["act"].shape[0]
    for kind in ["setseq", "flat"]:
        for bs in BENCH_BATCHES:
            key = f"{kind}_bs{bs}"
            if key in results:
                log.info(f"benchmark {key} already done, skipping")
                continue
            model = build_model(kind, vocab_size, device)
            opt, scaler = make_optim(model, device)
            gen = torch.Generator(device=device)
            gen.manual_seed(SEED)
            rec = {"model": kind, "batch_size": bs, "params": n_params(model)}
            try:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                for i in range(BENCH_WARMUP + BENCH_STEPS):
                    if i == BENCH_WARMUP:
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        t0 = time.time()
                    idx = torch.randint(0, n, (bs,), generator=gen, device=device)
                    train_step(model, opt, scaler, take(train, idx), "slot", gen, vocab_size, device)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                sec = (time.time() - t0) / BENCH_STEPS
                rec.update({"sec_per_step": round(sec, 4), "diaries_per_sec": round(bs / sec, 1),
                            "est_full_epoch_min": round(math.ceil(n_full_train / bs) * sec / 60, 2)})
                if device.type == "cuda":
                    rec["peak_gpu_memory_MB"] = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
            except torch.cuda.OutOfMemoryError:
                rec["oom"] = True
                log.info(f"benchmark {key}: out of GPU memory")
            del model, opt
            if device.type == "cuda":
                torch.cuda.empty_cache()
            results[key] = rec
            atomic_json(path, results)
            log.info(f"benchmark {key}: {rec}")
    return results


# ---------------------------------------------------------------- stage 2: short training runs
def train_run(out, name, kind, strategy, train, val, vocab_size, device):
    rdir = out / "runs" / name
    rdir.mkdir(parents=True, exist_ok=True)
    res_path, ckpt_path, log_path = rdir / "result.json", rdir / "ckpt.pt", rdir / "log.csv"
    if res_path.exists():
        log.info(f"run {name} already finished, skipping")
        return json.loads(res_path.read_text())
    n = train["act"].shape[0]
    bs = TRAIN_BATCH
    steps_per_epoch = n // bs
    total = EPOCHS * steps_per_epoch
    model = build_model(kind, vocab_size, device)
    opt, scaler = make_optim(model, device)
    start, train_sec, epoch_evals = 0, 0.0, []
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start, train_sec, epoch_evals = ck["step"], ck["train_sec"], ck["epoch_evals"]
        log.info(f"run {name}: resuming at step {start}/{total}")
    else:
        log_path.write_text("step,epoch,lr,loss\n")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    gen = torch.Generator(device=device)
    perm, perm_epoch = None, -1
    model.train()
    t0 = time.time()
    for step in range(start, total):
        epoch, k = divmod(step, steps_per_epoch)
        if epoch != perm_epoch:   # same order on resume: permutation depends only on the epoch
            g = torch.Generator().manual_seed(SEED + epoch)
            perm, perm_epoch = torch.randperm(n, generator=g).to(device), epoch
        for group in opt.param_groups:
            group["lr"] = lr_at(step, total)
        gen.manual_seed(SEED * 100_003 + step)
        loss = train_step(model, opt, scaler, take(train, perm[k * bs:(k + 1) * bs]), strategy, gen, vocab_size, device)
        if step % 50 == 0:
            with open(log_path, "a") as f:
                f.write(f"{step},{epoch},{opt.param_groups[0]['lr']:.6g},{loss:.5f}\n")
        end_of_epoch = (k == steps_per_epoch - 1)
        if end_of_epoch:
            ev = evaluate(model, val, vocab_size, device)
            ev["epoch"] = epoch + 1
            epoch_evals.append(ev)
            log.info(f"run {name}: epoch {epoch + 1}/{EPOCHS} {ev}")
        if (step + 1) % CKPT_EVERY == 0 or end_of_epoch:
            if device.type == "cuda":
                torch.cuda.synchronize()
            atomic_torch_save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                               "step": step + 1, "train_sec": train_sec + time.time() - t0,
                               "epoch_evals": epoch_evals}, ckpt_path)
            log.info(f"run {name}: checkpoint at step {step + 1}/{total}")
    train_sec += time.time() - t0
    result = {"run": name, "model": kind, "masking": strategy, "params": n_params(model),
              "train_diaries": n, "batch_size": bs, "epochs": EPOCHS, "steps": total,
              "train_minutes": round(train_sec / 60, 2), "epoch_evals": epoch_evals,
              "final": epoch_evals[-1] if epoch_evals else evaluate(model, val, vocab_size, device)}
    if device.type == "cuda":
        result["peak_gpu_memory_MB"] = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
    atomic_json(res_path, result)
    log.info(f"run {name} finished: {result['final']}")
    return result


# ---------------------------------------------------------------- stage 3: summary
def summarise(out, info, profile, bench, results, n_full_train, gpu_mem_gb):
    ok = [r for r in bench.values() if not r.get("oom") and r["model"] == "setseq"]
    rec_bs = None
    if ok:
        limit = 0.8 * gpu_mem_gb * 1024 if gpu_mem_gb else float("inf")
        fits = [r for r in ok if r.get("peak_gpu_memory_MB", 0) <= limit]
        best = max(fits or ok, key=lambda r: r["diaries_per_sec"])
        rec_bs = best["batch_size"]
        full_run_h = best["est_full_epoch_min"] * FULL_EPOCHS_PLANNED / 60
    summary = {"device": info, "data_profile": profile, "benchmark": bench,
               "runs": {r["run"]: {"model": r["model"], "masking": r["masking"], "params": r["params"],
                                   "train_minutes": r["train_minutes"], **r["final"]} for r in results},
               "recommendation": None if rec_bs is None else {
                   "batch_size": rec_bs,
                   "full_train_split_diaries": int(n_full_train),
                   "est_minutes_per_full_epoch": best["est_full_epoch_min"],
                   f"est_hours_for_{FULL_EPOCHS_PLANNED}_epochs": round(full_run_h, 1)}}
    atomic_json(out / "pilot_summary.json", summary)
    rows = [{"run": k, **v} for k, v in summary["runs"].items()]
    pd.DataFrame(rows).to_csv(out / "pilot_summary.csv", index=False)
    return summary


# ---------------------------------------------------------------- main
def main():
    global N_TRAIN, N_VAL, BENCH_BATCHES, EPOCHS, CKPT_EVERY, WARMUP_STEPS, TRAIN_BATCH
    step4 = BASE / "analysis" / "step4"
    out = BASE / "analysis" / "step5" / PILOT_VERSION
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(out)
    info = device_info()
    device = torch.device(info["device"])
    log.info(f"Step 5 pilot; device {info}")
    if device.type == "cpu":
        log.info("No CUDA GPU found: running a tiny CPU version only. Install the CUDA build of PyTorch.")
        N_TRAIN, N_VAL, BENCH_BATCHES, EPOCHS, CKPT_EVERY, WARMUP_STEPS, TRAIN_BATCH = 2000, 500, [32], 1, 10, 5, 32
    vocab = json.loads((step4 / "vocab.json").read_text())
    vocab_size = max(vocab.values()) + 1
    persons = pd.read_parquet(step4 / f"persons_{YEAR}.parquet", columns=["split"])
    n_full_train = int((persons["split"] == "train").sum())
    train, _ = load_split(step4, YEAR, "train", N_TRAIN, SEED, device)
    val, _ = load_split(step4, YEAR, "val", N_VAL, SEED + 1, device)
    profile = data_profile(train)
    atomic_json(out / "data_profile.json", profile)
    log.info(f"data profile: {profile}")
    bench = benchmark(out, train, vocab_size, device, n_full_train)
    results = [train_run(out, f"{kind}_{strat}", kind, strat, train, val, vocab_size, device) for kind, strat in RUNS]
    summary = summarise(out, info, profile, bench, results, n_full_train, info.get("gpu_memory_GB"))
    log.info("Step 5 pilot finished. Summary in pilot_summary.json / pilot_summary.csv")
    log.info(json.dumps(summary["recommendation"], indent=2))


if __name__ == "__main__":
    main()
