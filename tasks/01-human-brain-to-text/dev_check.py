#!/usr/bin/env python3
"""Fast GPU Dev-Fold Verification of Willett/CORP-physics StrokePatchBiGRU on `task1_train` ONLY (`train_01..06` -> `train_07..08`)."""

import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_lib import (
    CharNGramLM,
    StrokePatchBiGRU,
    compute_reference_stats,
    ctc_beam_decode,
    encode_cue,
    greedy_ctc_decode,
    preprocess_session_trials,
    unsupervised_tta_day_adapter,
)
from tests.grade import compute_cer_wer, make_electrode_fault_probe


def augment_willett_gpu(bx: torch.Tensor, lx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Willett et al. (Nature 2021) biophysical regularization:
    - Per-trial constant channel baseline-offset jitter (SD = 0.60)
    - Heavy per-bin white noise (SD = 1.00)
    - Per-channel gain jitter (SD = 0.20) + 15% channel dropout
    - Time-stretch (±12%)
    """
    bsz, max_t, ch = bx.shape
    scale = float(torch.empty(1).uniform_(0.88, 1.12).item())
    new_t = max(28, int(round(max_t * scale)))
    x = F.interpolate(bx.transpose(1, 2), size=new_t, mode="linear", align_corners=False).transpose(1, 2)
    new_lx = torch.clamp((lx.float() * scale).long(), min=16, max=new_t)

    gain = torch.exp(torch.randn(bsz, 1, ch, device=bx.device) * 0.20)
    offset = torch.randn(bsz, 1, ch, device=bx.device) * 0.60
    drop = (torch.rand(bsz, 1, ch, device=bx.device) > 0.15).float()
    white = torch.randn_like(x) * 1.00
    x = (x * gain + offset) * drop + white
    return x, new_lx


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dir = Path("/home/dell/data/human-bci-bench/task1_train")
    sessions = []
    for f in sorted(train_dir.glob("*.npz")):
        with np.load(f) as d:
            sessions.append((d["spikes"], d["trial_bounds"], [str(x) for x in d["cues"].tolist()]))

    dev_train = sessions[:6]
    dev_val = sessions[6:]

    ref_rate = compute_reference_stats([(s, b) for s, b, _ in dev_train])
    lm = CharNGramLM(order=4).fit([c for _, _, cs in dev_train for c in cs])

    day_trials: list[list[tuple[torch.Tensor, list[int]]]] = []
    for day_id, (sp, bd, cs) in enumerate(dev_train):
        trs, _ = preprocess_session_trials(sp, bd, ref_raw_rate=ref_rate)
        day_trials.append([(torch.from_numpy(tr).to(device), encode_cue(c)) for tr, c in zip(trs, cs)])

    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    model = StrokePatchBiGRU(n_days=len(dev_train), patch_win=14, patch_stride=7, hidden=512, n_layers=2, dropout=0.45).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-2)
    epochs = 120
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        day_order = rng.permutation(len(day_trials))
        tot_loss = 0.0
        for d_idx in day_order:
            items = day_trials[int(d_idx)]
            perm = rng.permutation(len(items))
            for b0 in range(0, len(perm), 16):
                sub = [items[k] for k in perm[b0 : b0 + 16]]
                xs = [s[0] for s in sub]
                ys = [s[1] for s in sub]
                max_t = max(x.shape[0] for x in xs)
                bx = torch.zeros((len(xs), max_t, 192), dtype=torch.float32, device=device)
                lx = torch.zeros(len(xs), dtype=torch.long, device=device)
                for j, x in enumerate(xs):
                    bx[j, : x.shape[0]] = x
                    lx[j] = x.shape[0]
                bx, lx = augment_willett_gpu(bx, lx)
                ty = torch.tensor([tok for y in ys for tok in y], dtype=torch.long, device=device)
                ly = torch.tensor([len(y) for y in ys], dtype=torch.long, device=device)
                opt.zero_grad()
                lp, ol = model(bx, lx, day_idx=int(d_idx))
                loss = ctc(lp.transpose(0, 1), ty, ol, ly)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                tot_loss += float(loss.item())
        sched.step()
        if epoch in (1, 30, 60, 90, 120):
            print(f"Epoch {epoch:03d} ({time.perf_counter()-t0:.1f}s) | ctc_loss={tot_loss:.3f}", flush=True)

    model.eval()
    for label, fault in [("dev_val clean", False), ("dev_val 36ch fault", True)]:
        te0 = time.perf_counter()
        all_p_greedy, all_p_beam, all_r = [], [], []
        for sp, bd, cs in dev_val:
            if fault:
                sp, bd = make_electrode_fault_probe(sp, bd)
            trs, _ = preprocess_session_trials(sp, bd, ref_raw_rate=ref_rate)
            w_ad, b_ad = unsupervised_tta_day_adapter(model, trs, lm, device=device, steps=6)
            for tr, c in zip(trs, cs):
                xt = torch.from_numpy(tr).unsqueeze(0).to(device)
                with torch.no_grad():
                    xa = F.softsign(F.linear(xt, w_ad, b_ad))
                    lp, ol = model.forward_adapted(xa, torch.tensor([len(tr)], device=device))
                    seq = lp[0, : int(ol[0].item())].cpu().numpy()
                all_p_greedy.append(greedy_ctc_decode(seq))
                all_p_beam.append(ctc_beam_decode(seq, lm, beam_width=12))
                all_r.append(c)
        print(
            f"{label} ({time.perf_counter()-te0:.1f}s) | Greedy CER/WER: {compute_cer_wer(all_p_greedy, all_r)} | Beam CER/WER: {compute_cer_wer(all_p_beam, all_r)}",
            flush=True,
        )
        print("  Ref :", all_r[0], flush=True)
        print("  Beam:", all_p_beam[0], flush=True)


if __name__ == "__main__":
    main()
