#!/usr/bin/env python3
"""Strictly causal 7-DoF velocity decoder (calibration-normalized causal-EMA features + ridge).

Per test file:
 1. Per-channel sqrt-rate mean/std computed ONLY from calib_spikes (Recording 1); never from eval_spikes.
    Channels silent in calib are zeroed; z-scores clipped to +-5 (noisy-electrode robustness).
 2. Causal exponential filters (tau = 2,5,12,30 bins) via one-sided IIR -> feature at t uses bins <= t.
 3. Ridge decoder pretrained on 6 training days. If calib_targets are finite, refit on the calib
    block with strong shrinkage toward the pretrained weights.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import calib_norm_stats, normalize, causal_ema_features  # noqa: E402

MU2 = 30000.0


def feats(s, mu, sd, bad):
    F = causal_ema_features(normalize(s, mu, sd, bad))
    return np.c_[F, np.ones(len(F), np.float32)].astype(np.float64)


def predict_one(W, YS, cs, es, ct=None, cm=None):
    cs = np.asarray(cs, np.float32); es = np.asarray(es, np.float32)
    if cs.ndim != 2 or cs.shape[0] < 20:
        mu, sd, bad = np.zeros(es.shape[1]), np.ones(es.shape[1]), np.zeros(es.shape[1], bool)
    else:
        mu, sd, bad = calib_norm_stats(cs)
    Wd = W
    if ct is not None and np.isfinite(ct).any() and len(ct) == len(cs):
        ok = np.all(np.isfinite(ct), 1)
        if cm is not None and len(cm) == len(ct):
            ok &= np.asarray(cm, bool)
        ok[:30] = False
        if ok.sum() > 200:
            Fc = feats(cs, mu, sd, bad)[ok]; Yc = ct[ok] / YS
            Wd = np.linalg.solve(Fc.T @ Fc + MU2 * np.eye(len(W)), Fc.T @ Yc + MU2 * W)
    out = feats(es, mu, sd, bad) @ Wd * YS
    return np.nan_to_num(out).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    w = np.load(HERE / "ridge_weights.npz"); W = w["W"].astype(np.float64); YS = w["YS"].astype(np.float64)
    out = {}
    for p in sorted(a.input_dir.glob("*.npz")):
        with np.load(p, allow_pickle=False) as d:
            if "eval_spikes" in d.files:
                ct = d["calib_targets"].astype(np.float64) if "calib_targets" in d.files else None
                cm = d["calib_mask"] if "calib_mask" in d.files else None
                out[p.stem] = predict_one(W, YS, d["calib_spikes"], d["eval_spikes"], ct, cm)
            else:  # training-format file: first 3000 bins act as calibration
                s = d["spikes"]; n = min(3000, len(s) // 3)
                out[p.stem] = predict_one(W, YS, s[:n], s, d["targets"][:n].astype(np.float64), d["eval_mask"][:n])
    a.output.parent.mkdir(parents=True, exist_ok=True)
    if a.output.suffix == ".npz":
        np.savez(a.output, **out)
    else:
        a.output.write_text(json.dumps({k: v.tolist() for k, v in out.items()}) + "\n")


if __name__ == "__main__":
    main()
