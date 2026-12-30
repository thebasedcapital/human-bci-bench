#!/usr/bin/env python3
"""Train all Task 01 (`01-human-brain-to-text`) models strictly on `task1_train` (8 early sessions:
May 18 – June 13, 2022, 330 sentences) and evaluate once across the 18 unseen chronic sessions
(June 15, 2022 – Oct 9, 2023, 356 novel sentences) via official `tests/grade.py`:

1. 5-Step Bespoke Reference (`solution/predict.py`) + all 5 Leave-One-Out Step Ablations (`ablate=0..5`)
2. `ndt2_frozen` (Frozen Spatiotemporal Patch Transformer + 30% MAE neural patch reconstruction)
3. `ndt2_session_zscore` (NDT2 Foundation Transformer + unsupervised per-session z-scoring)
4. `falcon_bigru_frozen` (Official FALCON H2 Multi-Session BiGRU-CTC, static source normalization)
5. `falcon_bigru_session_zscore` (Official FALCON H2 Multi-Session BiGRU-CTC + unsupervised session z-scoring)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path("/home/dell/Projects/human-bci-bench")
TASK_DIR = ROOT / "tasks/01-human-brain-to-text"
RESULTS_DIR = ROOT / "results"
TRAIN_DIR = Path("/home/dell/data/human-bci-bench/task1_train")

sys.path.insert(0, str(TASK_DIR))
from model_lib import (  # noqa: E402
    CharNGramLM,
    NDT2PatchTransformer,
    StrokePatchBiGRU,
    compute_reference_stats,
    encode_cue,
    preprocess_session_trials,
    smooth_trials,
)


def augment_willett_gpu(bx: torch.Tensor, lx: torch.Tensor, strong: bool = True, warmup: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, max_t, ch = bx.shape
    if not strong:
        return bx + torch.randn_like(bx) * 0.05, lx
    w = float(max(0.0, min(1.0, warmup)))
    scale = float(torch.empty(1).uniform_(1.0 - 0.10 * w, 1.0 + 0.10 * w).item())
    new_t = max(28, int(round(max_t * scale)))
    x = F.interpolate(bx.transpose(1, 2), size=new_t, mode="linear", align_corners=False).transpose(1, 2)
    new_lx = torch.clamp((lx.float() * scale).long(), min=16, max=new_t)

    gain = torch.exp(torch.randn(bsz, 1, ch, device=bx.device) * (0.18 * w))
    offset = torch.randn(bsz, 1, ch, device=bx.device) * (0.24 * w)
    drop = (torch.rand(bsz, 1, ch, device=bx.device) > (0.15 * w)).float()
    white = torch.randn_like(x) * (0.08 + 0.30 * w)
    x = (x * gain + offset) * drop + white
    return x, new_lx


def train_stroke_model(
    sessions: list[tuple[np.ndarray, np.ndarray, list[str]]],
    ref_rate: np.ndarray,
    lm: CharNGramLM,
    out_ckpt: Path,
    use_s1_sqrt: bool = True,
    use_s3_willett: bool = True,
    epochs: int = 75,
) -> None:
    if out_ckpt.is_file():
        print(f"  [cached] {out_ckpt.name}", flush=True)
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    patch_win = 14 if use_s3_willett else 4
    patch_stride = 4

    day_trials = []
    for sp, bd, cs in sessions:
        trs, _ = preprocess_session_trials(sp, bd, ref_raw_rate=ref_rate, use_step1_sqrt=use_s1_sqrt, use_step2_robust_gate=True)
        day_trials.append([(torch.from_numpy(tr).to(device), encode_cue(c)) for tr, c in zip(trs, cs)])

    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    model = StrokePatchBiGRU(
        n_days=len(sessions),
        patch_win=patch_win,
        patch_stride=patch_stride,
        hidden=384,
        n_layers=3,
        dropout=0.28 if use_s3_willett else 0.12,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.6e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        warmup = min(1.0, max(0.0, (ep - 3) / 18.0))
        for d_idx in rng.permutation(len(day_trials)):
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
                bx, lx = augment_willett_gpu(bx, lx, strong=use_s3_willett, warmup=warmup)
                ty = torch.tensor([tok for y in ys for tok in y], dtype=torch.long, device=device)
                ly = torch.tensor([len(y) for y in ys], dtype=torch.long, device=device)
                opt.zero_grad()
                lp, ol = model(bx, lx, day_idx=int(d_idx) if use_s3_willett else None)
                loss = ctc(lp.transpose(0, 1), ty, ol, ly)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                tot += float(loss.item())
        sched.step()
        if ep in (1, 20, 45, epochs):
            print(f"    [{out_ckpt.name}] ep {ep:03d} ({time.perf_counter()-t0:.1f}s) loss={tot:.2f}", flush=True)

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.cpu().state_dict(),
        "ref_rate": ref_rate,
        "lm": lm.to_dict(),
        "n_days": len(sessions),
        "patch_win": patch_win,
        "patch_stride": patch_stride,
        "hidden": 384,
        "n_layers": 3,
    }, out_ckpt)


def train_foundation_baselines(sessions: list[tuple[np.ndarray, np.ndarray, list[str]]], ckpt_dir: Path) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Compute pooled training mean & std on smoothed linear counts (standard baseline preprocessing)
    raw_trials_by_day = [smooth_trials(sp, bd, sigma_bins=2.0, use_poisson_sqrt=False) for sp, bd, _ in sessions]
    cat_all = np.concatenate([np.concatenate(trs, axis=0) for trs in raw_trials_by_day], axis=0)
    pooled_mu = cat_all.mean(axis=0).astype(np.float32)
    pooled_sd = np.where(cat_all.std(axis=0) < 1e-5, 1.0, cat_all.std(axis=0)).astype(np.float32)

    # 1. Train NDT2 Spatiotemporal Patch Transformer (with 30% MAE reconstruction + CTC)
    ndt2_path = ckpt_dir / "ndt2_ctc.pt"
    if not ndt2_path.is_file():
        all_items = []
        for trs, (_, _, cs) in zip(raw_trials_by_day, sessions):
            for tr, c in zip(trs, cs):
                zn = ((tr - pooled_mu) / pooled_sd).astype(np.float32)
                all_items.append((torch.from_numpy(zn).to(device), encode_cue(c)))

        torch.manual_seed(42)
        rng = np.random.default_rng(42)
        ndt2 = NDT2PatchTransformer(patch_t=8, d_model=256, n_layers=4, n_heads=8, dropout=0.25).to(device)
        opt = torch.optim.AdamW(ndt2.parameters(), lr=1.2e-3, weight_decay=1e-2)
        epochs = 75
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
        ctc = nn.CTCLoss(blank=0, zero_infinity=True)
        t0 = time.perf_counter()
        for ep in range(1, epochs + 1):
            ndt2.train()
            tot = 0.0
            perm = rng.permutation(len(all_items))
            for b0 in range(0, len(perm), 16):
                sub = [all_items[k] for k in perm[b0 : b0 + 16]]
                xs, ys = [s[0] for s in sub], [s[1] for s in sub]
                max_t = max(x.shape[0] for x in xs)
                bx = torch.zeros((len(xs), max_t, 192), dtype=torch.float32, device=device)
                lx = torch.zeros(len(xs), dtype=torch.long, device=device)
                for j, x in enumerate(xs):
                    bx[j, : x.shape[0]] = x
                    lx[j] = x.shape[0]
                bx = bx + torch.randn_like(bx) * 0.15
                ty = torch.tensor([tok for y in ys for tok in y], dtype=torch.long, device=device)
                ly = torch.tensor([len(y) for y in ys], dtype=torch.long, device=device)
                opt.zero_grad()
                lp, ol, mae_l = ndt2(bx, lx, mae_mask_prob=0.30)
                loss = ctc(lp.transpose(0, 1), ty, ol, ly) + 0.25 * mae_l
                loss.backward()
                nn.utils.clip_grad_norm_(ndt2.parameters(), 2.0)
                opt.step()
                tot += float(loss.item())
            sched.step()
            if ep in (1, 50, epochs):
                print(f"    [ndt2_ctc.pt] ep {ep:03d} ({time.perf_counter()-t0:.1f}s) loss={tot:.2f}", flush=True)
        torch.save({"state_dict": ndt2.cpu().state_dict(), "mu": pooled_mu, "sd": pooled_sd}, ndt2_path)

    # 2. Train Official FALCON H2 Multi-Session BiGRU-CTC Baseline (pooled linear z-score + day-specific affines)
    falcon_path = ckpt_dir / "falcon_bigru.pt"
    if not falcon_path.is_file():
        day_items = []
        for trs, (_, _, cs) in zip(raw_trials_by_day, sessions):
            day_items.append([(torch.from_numpy(((tr - pooled_mu) / pooled_sd).astype(np.float32)).to(device), encode_cue(c)) for tr, c in zip(trs, cs)])

        torch.manual_seed(42)
        rng = np.random.default_rng(42)
        fmodel = StrokePatchBiGRU(n_days=len(sessions), patch_win=4, patch_stride=4, hidden=384, n_layers=2, dropout=0.25).to(device)
        opt2 = torch.optim.AdamW(fmodel.parameters(), lr=1.6e-3, weight_decay=1e-2)
        epochs = 70
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=epochs, eta_min=1e-4)
        ctc = nn.CTCLoss(blank=0, zero_infinity=True)
        t0 = time.perf_counter()
        for ep in range(1, epochs + 1):
            fmodel.train()
            tot = 0.0
            for d_idx in rng.permutation(len(day_items)):
                items = day_items[int(d_idx)]
                perm = rng.permutation(len(items))
                for b0 in range(0, len(perm), 16):
                    sub = [items[k] for k in perm[b0 : b0 + 16]]
                    xs, ys = [s[0] for s in sub], [s[1] for s in sub]
                    max_t = max(x.shape[0] for x in xs)
                    bx = torch.zeros((len(xs), max_t, 192), dtype=torch.float32, device=device)
                    lx = torch.zeros(len(xs), dtype=torch.long, device=device)
                    for j, x in enumerate(xs):
                        bx[j, : x.shape[0]] = x
                        lx[j] = x.shape[0]
                    bx = bx + torch.randn_like(bx) * 0.20
                    ty = torch.tensor([tok for y in ys for tok in y], dtype=torch.long, device=device)
                    ly = torch.tensor([len(y) for y in ys], dtype=torch.long, device=device)
                    opt2.zero_grad()
                    lp, ol = fmodel(bx, lx, day_idx=int(d_idx))
                    loss = ctc(lp.transpose(0, 1), ty, ol, ly)
                    loss.backward()
                    nn.utils.clip_grad_norm_(fmodel.parameters(), 2.0)
                    opt2.step()
                    tot += float(loss.item())
            sched2.step()
            if ep in (1, 50, epochs):
                print(f"    [falcon_bigru.pt] ep {ep:03d} ({time.perf_counter()-t0:.1f}s) loss={tot:.2f}", flush=True)
        torch.save({"state_dict": fmodel.cpu().state_dict(), "mu": pooled_mu, "sd": pooled_sd, "n_days": len(sessions)}, falcon_path)


BASELINE_SUB_CODE = r'''#!/usr/bin/env python3
import argparse, json, os, sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, "__TASK_DIR__")
from model_lib import NDT2PatchTransformer, StrokePatchBiGRU, greedy_ctc_decode, smooth_trials

CKPT_DIR = Path("__CKPT_DIR__")
MODE = os.environ["T1_BASELINE_MODE"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {}

    if MODE.startswith("ndt2_"):
        ck = torch.load(CKPT_DIR / "ndt2_ctc.pt", map_location="cpu", weights_only=False)
        mu, sd = ck["mu"], ck["sd"]
        model = NDT2PatchTransformer(patch_t=8, d_model=256, n_layers=4, n_heads=8, dropout=0.25).to(device)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        for p in sorted(args.input_dir.glob("*.npz")):
            with np.load(p) as d:
                trs = smooth_trials(d["spikes"], d["trial_bounds"], sigma_bins=2.0, use_poisson_sqrt=False)
            if MODE == "ndt2_session_zscore":
                cat = np.concatenate(trs, axis=0)
                m_s = cat.mean(axis=0)
                s_s = np.where(cat.std(axis=0) < 1e-5, 1.0, cat.std(axis=0))
            else:
                m_s, s_s = mu, sd
            preds = []
            for tr in trs:
                xt = torch.from_numpy(((tr - m_s) / s_s).astype(np.float32)).unsqueeze(0).to(device)
                with torch.no_grad():
                    lp, ol, _ = model(xt, torch.tensor([len(tr)], device=device), mae_mask_prob=0.0)
                    seq = lp[0, : int(ol[0].item())].cpu().numpy()
                preds.append(greedy_ctc_decode(seq))
            out[p.stem] = preds

    elif MODE.startswith("falcon_bigru_"):
        ck = torch.load(CKPT_DIR / "falcon_bigru.pt", map_location="cpu", weights_only=False)
        mu, sd = ck["mu"], ck["sd"]
        model = StrokePatchBiGRU(n_days=ck["n_days"], patch_win=4, patch_stride=4, hidden=384, n_layers=2, dropout=0.25).to(device)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        for p in sorted(args.input_dir.glob("*.npz")):
            with np.load(p) as d:
                trs = smooth_trials(d["spikes"], d["trial_bounds"], sigma_bins=2.0, use_poisson_sqrt=False)
            if MODE == "falcon_bigru_session_zscore":
                cat = np.concatenate(trs, axis=0)
                m_s = cat.mean(axis=0)
                s_s = np.where(cat.std(axis=0) < 1e-5, 1.0, cat.std(axis=0))
            else:
                m_s, s_s = mu, sd
            preds = []
            for tr in trs:
                xt = torch.from_numpy(((tr - m_s) / s_s).astype(np.float32)).unsqueeze(0).to(device)
                with torch.no_grad():
                    lp, ol = model(xt, torch.tensor([len(tr)], device=device), day_idx=None)
                    seq = lp[0, : int(ol[0].item())].cpu().numpy()
                preds.append(greedy_ctc_decode(seq))
            out[p.stem] = preds

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
'''


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sessions = []
    for f in sorted(TRAIN_DIR.glob("*.npz")):
        with np.load(f) as d:
            sessions.append((d["spikes"], d["trial_bounds"], [str(x) for x in d["cues"].tolist()]))

    ref_rate = compute_reference_stats([(s, b) for s, b, _ in sessions])
    lm = CharNGramLM(order=4).fit([c for _, _, cs in sessions for c in cs])

    sol_ckpts = TASK_DIR / "solution/checkpoints"
    print("[1/4] Training Task 01 Reference & Ablation Checkpoints on 8 early sessions...", flush=True)
    train_stroke_model(sessions, ref_rate, lm, sol_ckpts / "ref_full.pt", use_s1_sqrt=True, use_s3_willett=True, epochs=120)
    train_stroke_model(sessions, ref_rate, lm, sol_ckpts / "ref_no_s1.pt", use_s1_sqrt=False, use_s3_willett=True, epochs=120)
    train_stroke_model(sessions, ref_rate, lm, sol_ckpts / "ref_no_s3.pt", use_s1_sqrt=True, use_s3_willett=False, epochs=120)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("[2/4] Grading Task 01 5-Step Reference & Leave-One-Out Step Ablations (0..5)...", flush=True)
    for step in range(0, 6):
        env = os.environ.copy()
        env["T1_ABLATE_STEP"] = str(step)
        rep = RESULTS_DIR / f"task1_ablate_{step}.json"
        cmd = [
            sys.executable,
            str(TASK_DIR / "tests/grade.py"),
            "--submission",
            str(TASK_DIR / "solution"),
            "--report-json",
            str(rep),
        ]
        # For step ablations 1..5, record raw scores before fault-gate zeroing AND gated score
        subprocess.run(cmd, env=env, check=True)
        d = json.loads(rep.read_text())
        print(
            f"  Ablate step {step}: norm={d['normalized_score']} | raw_acc={d['raw_slice_balanced_char_acc']} | cer={d['raw_slice_balanced_cer']} | gates={d['gates']['all_passed']} | slices={ {k: v['cer'] for k, v in d['slices'].items()} }",
            flush=True,
        )

    print("[3/4] Training Task 01 Foundation (NDT2) & Official FALCON-BiGRU Baselines...", flush=True)
    base_ckpts = TASK_DIR / "baseline_ckpts"
    train_foundation_baselines(sessions, base_ckpts)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("[4/4] Grading Task 01 Baselines via official `tests/grade.py`...", flush=True)
    with tempfile.TemporaryDirectory(prefix="t1_base_sub_") as tmp:
        sub_dir = Path(tmp)
        code = BASELINE_SUB_CODE.replace("__TASK_DIR__", str(TASK_DIR)).replace("__CKPT_DIR__", str(base_ckpts))
        (sub_dir / "predict.py").write_text(code)

        for mode in (
            "ndt2_frozen",
            "ndt2_session_zscore",
            "falcon_bigru_frozen",
            "falcon_bigru_session_zscore",
        ):
            env = os.environ.copy()
            env["T1_BASELINE_MODE"] = mode
            rep = RESULTS_DIR / f"task1_baseline_{mode}.json"
            subprocess.run(
                [
                    sys.executable,
                    str(TASK_DIR / "tests/grade.py"),
                    "--submission",
                    str(sub_dir),
                    "--report-json",
                    str(rep),
                ],
                env=env,
                check=True,
            )
            d = json.loads(rep.read_text())
            print(
                f"  Baseline {mode:<28}: norm={d['normalized_score']} | raw_acc={d['raw_slice_balanced_char_acc']} | cer={d['raw_slice_balanced_cer']} | gates={d['gates']['all_passed']} | slices={ {k: v['cer'] for k, v in d['slices'].items()} }",
                flush=True,
            )
    print("TASK 01 SUITE COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
