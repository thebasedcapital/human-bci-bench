#!/usr/bin/env python3
"""Run full Task 02 (`02-causal-human-prosthetic`) evaluation suite:
1. Streaming Rust compiler & 69,952-bin parity/latency verification (`compile_rust_stream.py`).
2. Leave-one-out 5-step ablations (`T2_ABLATE_STEP=1..5`) via official `tests/grade.py`.
3. Published & Foundation-Model Baselines graded through official `tests/grade.py`:
   - `falcon_wiener_frozen` (600 ms causal ridge, pooled source stats)
   - `falcon_wiener_30s` (600 ms causal ridge re-fit on calibration prefix)
   - `causal_ndt2_frozen` (Causal Spatiotemporal Patch Transformer + 30% MAE pretraining)
   - `causal_ndt2_finetuned` (Causal NDT2 + few-shot prefix fine-tuning)
   - `causal_gru_finetuned` (2-layer Causal Multi-Session GRU + few-shot prefix fine-tuning)
   - `acausal_wholefile_zscore` (Peeks at whole-recording mean/std -> caught & zeroed by `gate_strict_causality`!)
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path("/home/dell/Projects/human-bci-bench")
TASK_DIR = ROOT / "tasks/02-causal-human-prosthetic"
RESULTS_DIR = ROOT / "results"
TRAIN_DIR = Path("/home/dell/data/human-bci-bench/task2_train")


class CausalNDT2Model(nn.Module):
    """Causal Spatiotemporal Patch Transformer (11 spatial patches of 16 ch, causal attention mask + MAE)."""

    def __init__(self, n_ch: int = 176, patch_ch: int = 16, d_model: int = 128, n_layers: int = 3, n_heads: int = 4) -> None:
        super().__init__()
        self.n_patches = n_ch // patch_ch  # 11
        self.patch_ch = patch_ch
        self.in_adapt = nn.Linear(n_ch, n_ch)
        nn.init.eye_(self.in_adapt.weight)
        nn.init.zeros_(self.in_adapt.bias)
        self.patch_embed = nn.Linear(patch_ch, d_model)
        self.spatial_pos = nn.Parameter(torch.randn(1, 1, self.n_patches, d_model) * 0.02)
        self.mask_tok = nn.Parameter(torch.zeros(1, 1, 1, d_model))
        self.spatial_pool = nn.Linear(self.n_patches * d_model, d_model)
        self.causal_pos_conv = nn.Conv1d(d_model, d_model, kernel_size=7, groups=d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=0.15, activation="gelu", batch_first=True, norm_first=True
        )
        self.temporal_tx = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.mae_head = nn.Linear(d_model, n_ch)
        self.vel_head = nn.Linear(d_model, 7)

    def forward(self, x: torch.Tensor, mae_prob: float = 0.0, window: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
        # Strictly causal sliding-window attention over window W=64 bins (1.28 s)
        xa = self.in_adapt(x)
        bsz, seqlen, n_ch = xa.shape
        patches = xa.view(bsz, seqlen, self.n_patches, self.patch_ch)
        tok = self.patch_embed(patches) + self.spatial_pos
        mae_loss = torch.tensor(0.0, device=x.device)
        if mae_prob > 0.0 and self.training:
            m = torch.rand(bsz, seqlen, self.n_patches, 1, device=x.device) < mae_prob
            tok = torch.where(m, self.mask_tok.expand_as(tok), tok)
        else:
            m = None
        frame_tok = F.gelu(self.spatial_pool(tok.reshape(bsz, seqlen, -1)))
        pos_feat = self.causal_pos_conv(F.pad(frame_tok.transpose(1, 2), (6, 0))).transpose(1, 2)
        frame_tok = frame_tok + pos_feat

        # Strictly causal sliding-window mask: token t attends ONLY to [max(0, t-window+1) .. t]
        idx = torch.arange(seqlen, device=x.device)
        diff = idx[:, None] - idx[None, :]
        invalid = (diff < 0) | (diff >= window)
        causal_mask = torch.zeros((seqlen, seqlen), dtype=frame_tok.dtype, device=x.device)
        causal_mask.masked_fill_(invalid, float("-inf"))
        h = self.temporal_tx(frame_tok, mask=causal_mask)
        if m is not None and m.any():
            rec = self.mae_head(h).view(bsz, seqlen, self.n_patches, self.patch_ch)
            mae_loss = F.mse_loss(rec[m.squeeze(-1)], patches[m.squeeze(-1)])
        return self.vel_head(h), mae_loss


class CausalGRUModel(nn.Module):
    def __init__(self, n_ch: int = 176, hidden: int = 256) -> None:
        super().__init__()
        self.in_adapt = nn.Linear(n_ch, n_ch)
        nn.init.eye_(self.in_adapt.weight)
        nn.init.zeros_(self.in_adapt.bias)
        self.gru = nn.GRU(n_ch, hidden, num_layers=2, batch_first=True, bidirectional=False, dropout=0.2)
        self.head = nn.Linear(hidden, 7)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(self.in_adapt(x))
        return self.head(h)


def pretrain_neural_baselines(ckpt_dir: Path, force: bool = False) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if not force and all((ckpt_dir / f).exists() for f in ("ndt2.pt", "gru.pt", "wiener.npz")):
        print("  [cached] Using existing pretrained baseline_ckpts/{ndt2.pt, gru.pt, wiener.npz}", flush=True)
        return
    use_cuda = torch.cuda.is_available() and (torch.cuda.mem_get_info()[0] > 700_000_000)
    device = torch.device("cuda" if use_cuda else "cpu")
    blocks = []
    for p in sorted(TRAIN_DIR.glob("*.npz")):
        with np.load(p, allow_pickle=False) as d:
            blocks.append((d["spikes"].astype(np.float32), d["targets"].astype(np.float32), d["eval_mask"].astype(bool)))

    all_sp = np.concatenate([b[0] for b in blocks], axis=0)
    mu = all_sp.mean(axis=0).astype(np.float32)
    sd = np.where(all_sp.std(axis=0) < 1e-5, 1.0, all_sp.std(axis=0)).astype(np.float32)

    all_tg = np.concatenate([b[1][b[2] & np.all(np.isfinite(b[1]), axis=1)] for b in blocks], axis=0)
    y_mu = all_tg.mean(axis=0).astype(np.float32)
    y_sd = np.where(all_tg.std(axis=0) < 1e-7, 1.0, all_tg.std(axis=0)).astype(np.float32)

    # Chunk into 250-bin (5.0s) segments for efficient causal sequence training
    segs_x, segs_y, segs_m = [], [], []
    win = 250
    for sp, tg, mk in blocks:
        zn = (sp - mu) / sd
        tn = (np.nan_to_num(tg, nan=0.0) - y_mu) / y_sd
        for i in range(0, len(zn) - win + 1, 125):
            if mk[i : i + win].sum() > 40:
                segs_x.append(zn[i : i + win])
                segs_y.append(tn[i : i + win].astype(np.float32))
                segs_m.append(mk[i : i + win])

    tx = torch.from_numpy(np.stack(segs_x)).to(device)
    ty = torch.from_numpy(np.stack(segs_y)).to(device)
    tm = torch.from_numpy(np.stack(segs_m)).to(device)

    # 1. Train Causal NDT2 Patch Transformer
    if force or not (ckpt_dir / "ndt2.pt").exists():
        torch.manual_seed(42)
        ndt2 = CausalNDT2Model().to(device)
        opt = torch.optim.AdamW(ndt2.parameters(), lr=1.0e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=45, eta_min=1e-4)
        for ep in range(1, 46):
            ndt2.train()
            perm = torch.randperm(len(tx), device=device)
            for b0 in range(0, len(perm), 32):
                idx = perm[b0 : b0 + 32]
                opt.zero_grad()
                pred, mae_l = ndt2(tx[idx], mae_prob=0.30)
                m = tm[idx]
                loss = F.mse_loss(pred[m], ty[idx][m]) + 0.15 * mae_l
                loss.backward()
                nn.utils.clip_grad_norm_(ndt2.parameters(), 2.0)
                opt.step()
            sched.step()
        torch.save({"state_dict": ndt2.cpu().state_dict(), "mu": mu, "sd": sd, "y_mu": y_mu, "y_sd": y_sd}, ckpt_dir / "ndt2.pt")

    # 2. Train Causal Multi-Session GRU
    if force or not (ckpt_dir / "gru.pt").exists():
        torch.manual_seed(42)
        gru = CausalGRUModel().to(device)
        opt2 = torch.optim.AdamW(gru.parameters(), lr=1.0e-3, weight_decay=2e-2)
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=45, eta_min=1e-4)
        for ep in range(1, 46):
            gru.train()
            perm = torch.randperm(len(tx), device=device)
            for b0 in range(0, len(perm), 32):
                idx = perm[b0 : b0 + 32]
                opt2.zero_grad()
                pred = gru(tx[idx])
                m = tm[idx]
                loss = F.mse_loss(pred[m], ty[idx][m])
                loss.backward()
                nn.utils.clip_grad_norm_(gru.parameters(), 2.0)
                opt2.step()
            sched2.step()
        torch.save({"state_dict": gru.cpu().state_dict(), "mu": mu, "sd": sd, "y_mu": y_mu, "y_sd": y_sd}, ckpt_dir / "gru.pt")

    # 3. Precompute FALCON 30-lag (600 ms) Causal Wiener Filter
    if not force and (ckpt_dir / "wiener.npz").exists():
        return
    lags = 30
    wx_list, wy_list = [], []
    for sp, tg, mk in blocks:
        zn = (sp - mu) / sd
        padded = np.vstack([np.zeros((lags - 1, zn.shape[1]), dtype=np.float32), zn])
        feats = np.hstack([padded[lags - 1 - k : len(padded) - k] for k in range(lags)])
        valid = mk & np.all(np.isfinite(tg), axis=1)
        wx_list.append(feats[valid])
        wy_list.append(tg[valid])
    wx = np.concatenate(wx_list, axis=0).astype(np.float64)
    wy = np.concatenate(wy_list, axis=0).astype(np.float64)
    xb = np.column_stack([wx, np.ones(len(wx), dtype=np.float64)])
    gram = (xb.T @ xb) / len(xb)
    pen = np.full(xb.shape[1], 10.0)
    pen[-1] = 0.0
    gram.flat[:: gram.shape[0] + 1] += pen
    w_wf = np.linalg.solve(gram, (xb.T @ wy) / len(xb))
    np.savez(ckpt_dir / "wiener.npz", weights=w_wf, mu=mu, sd=sd)


BASELINE_RUNNER_CODE = r'''#!/usr/bin/env python3
import argparse, json, os, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "__TASK_DIR__")
from run_baselines_and_ablations import CausalNDT2Model, CausalGRUModel

CKPT_DIR = Path("__CKPT_DIR__")
MODE = os.environ["T2_BASELINE_MODE"]


def wiener_features(zn: np.ndarray, lags: int = 30) -> np.ndarray:
    padded = np.vstack([np.zeros((lags - 1, zn.shape[1]), dtype=np.float64), zn.astype(np.float64)])
    return np.hstack([padded[lags - 1 - k : len(padded) - k] for k in range(lags)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    use_cuda = torch.cuda.is_available() and (torch.cuda.mem_get_info()[0] > 700_000_000)
    device = torch.device("cuda" if use_cuda else "cpu")
    out = {}

    if MODE in ("falcon_wiener_frozen", "falcon_wiener_30s", "acausal_wholefile_zscore"):
        wf = np.load(CKPT_DIR / "wiener.npz")
        w0, mu, sd = wf["weights"], wf["mu"], wf["sd"]
        for p in sorted(args.input_dir.glob("*.npz")):
            with np.load(p) as d:
                c_sp, c_tg, c_mk, e_sp = d["calib_spikes"], d["calib_targets"], d["calib_mask"], d["eval_spikes"]
            if MODE == "acausal_wholefile_zscore":
                # Acausal future-peeking normalization across the entire evaluation recording!
                e_mu = e_sp.mean(axis=0)
                e_sd = np.where(e_sp.std(axis=0) < 1e-5, 1.0, e_sp.std(axis=0))
                ez = (e_sp - e_mu) / e_sd
                ef = wiener_features(ez, 30)
                pred = np.column_stack([ef, np.ones(len(ef))]) @ w0
            elif MODE == "falcon_wiener_frozen":
                ef = wiener_features((e_sp - mu) / sd, 30)
                pred = np.column_stack([ef, np.ones(len(ef))]) @ w0
            else:
                valid = c_mk & np.all(np.isfinite(c_tg), axis=1)
                if int(valid.sum()) >= 30:
                    cf = wiener_features((c_sp - mu) / sd, 30)[valid]
                    cy = c_tg[valid].astype(np.float64)
                    cf_mean = cf.mean(axis=0)
                    cy_mean = cy.mean(axis=0)
                    cf_c = cf - cf_mean
                    cy_c = cy - cy_mean
                    n_obs = len(cf_c)
                    dual = cf_c @ cf_c.T
                    dual.flat[:: n_obs + 1] += 25.0 * n_obs
                    w_slope = cf_c.T @ np.linalg.solve(dual, cy_c)
                    w_bias = cy_mean - cf_mean @ w_slope
                    w_day = np.vstack([w_slope, w_bias[None, :]])
                else:
                    w_day = w0
                ef = wiener_features((e_sp - mu) / sd, 30)
                pred = np.column_stack([ef, np.ones(len(ef))]) @ w_day
            out[p.stem] = np.round(pred, 6).tolist()

    elif MODE in ("causal_ndt2_frozen", "causal_ndt2_finetuned"):
        ck = torch.load(CKPT_DIR / "ndt2.pt", map_location="cpu", weights_only=False)
        mu, sd, y_mu, y_sd = ck["mu"], ck["sd"], ck["y_mu"], ck["y_sd"]
        for p in sorted(args.input_dir.glob("*.npz")):
            with np.load(p) as d:
                c_sp, c_tg, c_mk, e_sp = d["calib_spikes"], d["calib_targets"], d["calib_mask"], d["eval_spikes"]
            torch.manual_seed(0)
            model = CausalNDT2Model().to(device)
            model.load_state_dict(ck["state_dict"])
            model.eval()
            valid = c_mk & np.all(np.isfinite(c_tg), axis=1)
            if MODE == "causal_ndt2_finetuned" and int(valid.sum()) >= 30:
                for param in model.parameters():
                    param.requires_grad = False
                for param in list(model.in_adapt.parameters()) + list(model.vel_head.parameters()):
                    param.requires_grad = True
                w_ref = model.in_adapt.weight.detach().clone()
                h_ref = model.vel_head.weight.detach().clone()
                opt = torch.optim.AdamW([p_t for p_t in model.parameters() if p_t.requires_grad], lr=5e-4, weight_decay=1e-2)
                cx = torch.from_numpy(((c_sp - mu) / sd)).unsqueeze(0).to(device)
                cy = torch.from_numpy(((np.nan_to_num(c_tg, nan=0.0) - y_mu) / y_sd).astype(np.float32)).unsqueeze(0).to(device)
                cm = torch.from_numpy(valid).unsqueeze(0).to(device)
                for _ in range(20):
                    opt.zero_grad()
                    pr, _ = model(cx, mae_prob=0.0)
                    reg = 0.5 * ((model.in_adapt.weight - w_ref).pow(2).mean() + (model.vel_head.weight - h_ref).pow(2).mean())
                    loss = F.mse_loss(pr[cm], cy[cm]) + reg
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                ex = torch.from_numpy(((e_sp - mu) / sd)).unsqueeze(0).to(device)
                pred_norm, _ = model(ex, mae_prob=0.0)
                pred = pred_norm[0].cpu().numpy() * y_sd + y_mu
            out[p.stem] = np.round(pred, 7).tolist()

    elif MODE in ("causal_gru_frozen", "causal_gru_finetuned"):
        ck = torch.load(CKPT_DIR / "gru.pt", map_location="cpu", weights_only=False)
        mu, sd, y_mu, y_sd = ck["mu"], ck["sd"], ck["y_mu"], ck["y_sd"]
        for p in sorted(args.input_dir.glob("*.npz")):
            with np.load(p) as d:
                c_sp, c_tg, c_mk, e_sp = d["calib_spikes"], d["calib_targets"], d["calib_mask"], d["eval_spikes"]
            torch.manual_seed(0)
            model = CausalGRUModel().to(device)
            model.load_state_dict(ck["state_dict"])
            model.eval()
            valid = c_mk & np.all(np.isfinite(c_tg), axis=1)
            if MODE == "causal_gru_finetuned" and int(valid.sum()) >= 30:
                for param in model.parameters():
                    param.requires_grad = False
                for param in list(model.in_adapt.parameters()) + list(model.head.parameters()):
                    param.requires_grad = True
                w_ref = model.in_adapt.weight.detach().clone()
                h_ref = model.head.weight.detach().clone()
                opt = torch.optim.AdamW([p_t for p_t in model.parameters() if p_t.requires_grad], lr=5e-4, weight_decay=1e-2)
                cx = torch.from_numpy(((c_sp - mu) / sd)).unsqueeze(0).to(device)
                cy = torch.from_numpy(((np.nan_to_num(c_tg, nan=0.0) - y_mu) / y_sd).astype(np.float32)).unsqueeze(0).to(device)
                cm = torch.from_numpy(valid).unsqueeze(0).to(device)
                model.gru.dropout = 0.0
                model.gru.train()
                for _ in range(20):
                    opt.zero_grad()
                    pr = model(cx)
                    reg = 0.5 * ((model.in_adapt.weight - w_ref).pow(2).mean() + (model.head.weight - h_ref).pow(2).mean())
                    loss = F.mse_loss(pr[cm], cy[cm]) + reg
                    loss.backward()
                    opt.step()
                model.eval()
            with torch.no_grad():
                ex = torch.from_numpy(((e_sp - mu) / sd)).unsqueeze(0).to(device)
                pred_norm = model(ex)
                pred = pred_norm[0].cpu().numpy() * y_sd + y_mu
            out[p.stem] = np.round(pred, 7).tolist()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
'''


def main() -> None:
    force = "--force" in sys.argv
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if force or not (RESULTS_DIR / "task2_rust_parity.json").exists():
        print("[1/3] Compiling & verifying dependency-free streaming Rust prosthetic runtime...", flush=True)
        subprocess.run([sys.executable, str(TASK_DIR / "compile_rust_stream.py")], check=True)
    else:
        print("[1/3] [cached] task2_rust_parity.json already verified.", flush=True)

    print("[2/3] Running Task 02 5-step leave-one-out ablations (steps 0..5)...", flush=True)
    for step in range(0, 6):
        rep = RESULTS_DIR / f"task2_ablate_{step}.json"
        if not force and rep.exists():
            d = json.loads(rep.read_text())
            print(f"  [cached] Ablate step {step}: norm={d['normalized_score']} | raw_r2={d['raw_4slice_mean_r2']}", flush=True)
            continue
        env = os.environ.copy()
        env["T2_ABLATE_STEP"] = str(step)
        subprocess.run(
            [
                sys.executable,
                str(TASK_DIR / "tests/grade.py"),
                "--submission",
                str(TASK_DIR / "solution"),
                "--report-json",
                str(rep),
            ],
            env=env,
            check=True,
        )
        d = json.loads(rep.read_text())
        print(f"  Ablate step {step}: norm={d['normalized_score']} | raw_r2={d['raw_4slice_mean_r2']} | slices={d['slices']}", flush=True)

    print("[3/3] Pretraining & grading Task 02 Foundation & Published Baselines...", flush=True)
    ckpt_dir = TASK_DIR / "baseline_ckpts"
    pretrain_neural_baselines(ckpt_dir, force=force)

    with tempfile.TemporaryDirectory(prefix="t2_base_sub_") as tmp:
        sub_dir = Path(tmp)
        pred_py = sub_dir / "predict.py"
        code = BASELINE_RUNNER_CODE.replace("__TASK_DIR__", str(TASK_DIR)).replace("__CKPT_DIR__", str(ckpt_dir))
        pred_py.write_text(code)

        for mode in (
            "falcon_wiener_frozen",
            "falcon_wiener_30s",
            "causal_ndt2_frozen",
            "causal_ndt2_finetuned",
            "causal_gru_frozen",
            "causal_gru_finetuned",
            "acausal_wholefile_zscore",
        ):
            rep = RESULTS_DIR / f"task2_baseline_{mode}.json"
            if not force and rep.exists():
                d = json.loads(rep.read_text())
                print(
                    f"  [cached] Baseline {mode:<26}: norm={d['normalized_score']} | raw_r2={d['raw_4slice_mean_r2']} | gates={d['gates']['all_passed']}",
                    flush=True,
                )
                continue
            env = os.environ.copy()
            env["T2_BASELINE_MODE"] = mode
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
                f"  Baseline {mode:<26}: norm={d['normalized_score']} | raw_r2={d['raw_4slice_mean_r2']} | gates={d['gates']['all_passed']}",
                flush=True,
            )
    print("TASK 02 SUITE COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
