#!/usr/bin/env python3
"""Train the full 8-session `task1_train` 3-seed Stavisky-inspired HybridLanguageBiGRU + NLE ensemble.
All hyperparameters (`lambda_nle=3.0`, linear front-end, shared input, channel-masking) were locked
strictly on the forward dev fold (`train_01..06` -> `train_07..08`) before touching `private_data`.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TASK_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TASK_DIR))
from model_lib import (  # noqa: E402
    CharNGramLM,
    compute_reference_stats,
    encode_cue,
    preprocess_session_trials,
)
from nle_ensemble import (  # noqa: E402
    HybridLanguageBiGRU,
    SentenceEmbedder,
    augment_stavisky_drift,
)

TRAIN_DIR = Path("/home/dell/data/human-bci-bench/task1_train")
CKPT_DIR = TASK_DIR / "solution" / "checkpoints"


def train_seed(
    items: list[tuple[torch.Tensor, list[int], torch.Tensor]],
    emb_dim: int,
    seed: int,
    device: torch.device,
    epochs: int = 75,
) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = HybridLanguageBiGRU(hidden=384, n_layers=3, emb_dim=emb_dim, dropout=0.22).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    lengths_all = np.array([it[0].shape[0] for it in items], dtype=np.float32)
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        tot_ctc, tot_nle = 0.0, 0.0
        warmup = min(1.0, max(0.0, (ep - 3) / 18.0))
        order = np.argsort(lengths_all + rng.normal(0.0, 40.0, size=len(items)))
        # Dynamic length-aware micro-batching: 6 for <=750 bins, 3 for long trials (fast & 0 OOM)
        batches: list[np.ndarray] = []
        i = 0
        while i < len(order):
            k = 3 if lengths_all[order[min(len(order) - 1, i + 5)]] > 750 else 6
            batches.append(order[i : i + k])
            i += k
        rng.shuffle(batches)
        opt.zero_grad()
        accum = 0
        for bi, batch_idx in enumerate(batches):
            sub = [items[int(k)] for k in batch_idx]
            xs = [s[0] for s in sub]
            ys = [s[1] for s in sub]
            ez = torch.stack([s[2] for s in sub], dim=0).to(device)
            max_t = max(x.shape[0] for x in xs)
            bx = torch.zeros((len(xs), max_t, 192), dtype=torch.float32, device=device)
            lx = torch.zeros(len(xs), dtype=torch.long, device=device)
            for j, x in enumerate(xs):
                bx[j, : x.shape[0]] = x.to(device)
                lx[j] = x.shape[0]
            bx, lx = augment_stavisky_drift(bx, lx, warmup=warmup)
            ty = torch.tensor([tok for y in ys for tok in y], dtype=torch.long, device=device)
            ly = torch.tensor([len(y) for y in ys], dtype=torch.long, device=device)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                lp, ol, z_pred = model(bx, lx)
            lp_f = lp.float()
            z_f = z_pred.float()
            l_ctc = ctc(lp_f.transpose(0, 1), ty, ol, ly)
            cos_loss = (1.0 - (z_f * ez).sum(dim=-1)).mean()
            logits = (z_f @ ez.T) / 0.12
            labels = torch.arange(len(xs), device=device)
            nce_loss = F.cross_entropy(logits, labels)
            l_nle = cos_loss + 0.35 * nce_loss
            loss = l_ctc + 0.30 * l_nle
            # Accumulate if micro-batch is size 3 so effective batch size stays ~6
            if len(xs) <= 3 and accum == 0 and (bi + 1) < len(batches):
                (loss * 0.5).backward()
                accum = 1
            else:
                (loss * (0.5 if accum else 1.0)).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                opt.zero_grad()
                accum = 0
            tot_ctc += float(l_ctc.item())
            tot_nle += float(l_nle.item())
        sched.step()
        if ep in (1, 25, 50, epochs):
            print(f"  [full seed={seed}] ep {ep:03d} ({time.perf_counter()-t0:.1f}s) ctc={tot_ctc:.2f} nle={tot_nle:.2f}", flush=True)
    return model.cpu().state_dict()


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sessions = []
    for f in sorted(TRAIN_DIR.glob("*.npz")):
        with np.load(f) as d:
            sessions.append((d["spikes"], d["trial_bounds"], [str(x) for x in d["cues"].tolist()]))

    ref_rate = compute_reference_stats([(s, b) for s, b, _ in sessions])
    train_cues = [c for _, _, cs in sessions for c in cs]
    lm = CharNGramLM(order=4).fit(train_cues)
    embedder = SentenceEmbedder(dim=128).fit(train_cues)

    items = []
    for sp, bd, cs in sessions:
        trs, _ = preprocess_session_trials(sp, bd, ref_raw_rate=ref_rate, use_step1_sqrt=False, use_step2_robust_gate=True)
        embs = embedder.encode(cs)
        for tr, c, emb in zip(trs, cs, embs):
            items.append((torch.from_numpy(tr), encode_cue(c), torch.from_numpy(emb)))

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    seeds = (42, 101, 202)
    state_dicts = []
    for s in seeds:
        part_ck = Path(f"/tmp/full_nle_seed{s}.pt")
        if part_ck.is_file():
            sd = torch.load(part_ck, map_location="cpu", weights_only=True)
            print(f"  [loaded cached] {part_ck.name}", flush=True)
        else:
            sd = train_seed(items, embedder.dim, seed=s, device=device, epochs=75)
            torch.save(sd, part_ck)
        state_dicts.append(sd)
        torch.cuda.empty_cache()

    out_path = CKPT_DIR / "nle_ensemble_v2.pt"
    torch.save({
        "state_dicts": state_dicts,
        "seeds": list(seeds),
        "hidden": 384,
        "n_layers": 3,
        "emb_dim": embedder.dim,
        "dropout": 0.22,
        "lambda_nle": 3.0,
        "ref_rate": ref_rate,
        "lm": lm.to_dict(),
        "embedder": embedder.to_dict(),
    }, out_path)
    print(f"Saved {out_path} ({out_path.stat().st_size / (1024*1024):.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
