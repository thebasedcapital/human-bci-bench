#!/usr/bin/env python3
"""Causal architectures, online Huber-gated running z-score, drift-subspace low-rank repair,
and dependency-free streaming Rust emitter for Task 02 (`02-causal-human-prosthetic`).

All hyperparameters selected strictly on held-in cross-recording forward folds (`day04..day06`)
inside `task2_train` — never opening `task2_private`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def causal_exp_features(
    counts: np.ndarray,
    bin_ms: int = 20,
    taus_ms: tuple[int, ...] = (80, 200, 480),
    use_poisson_sqrt: bool = True,
) -> np.ndarray:
    """Strictly causal multi-timescale exponential filter bank (exact finite kernel for Rust parity)."""
    x = np.maximum(counts.astype(np.float64), 0.0)
    if use_poisson_sqrt:
        x = np.sqrt(x + 0.10) - math.sqrt(0.10)
    cols = []
    for tau in taus_ms:
        # Finite causal window of 4*tau (capped at 60 bins = 1.2s) for exact O(1)/FIR streaming parity
        n_lags = min(60, max(1, round(3.0 * tau / bin_ms)))
        kernel = np.exp(-np.arange(0, n_lags, dtype=np.float64) * (bin_ms / float(tau)))
        kernel /= kernel.sum()
        out = np.zeros_like(x, dtype=np.float64)
        for lag, w in enumerate(kernel):
            if lag < len(x):
                out[lag:] += w * x[: len(x) - lag]
        cols.append(out)
    return np.column_stack(cols)


def prefix_stats_robust(features: np.ndarray, use_huber: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Label-free initialization statistics from a calibration prefix."""
    if len(features) == 0:
        raise ValueError("Empty prefix")
    if use_huber:
        q05 = np.percentile(features, 5.0, axis=0, keepdims=True)
        q95 = np.percentile(features, 95.0, axis=0, keepdims=True)
        in_b = (features >= q05) & (features <= q95)
        cnt = np.maximum(in_b.sum(axis=0), 1)
        mu = np.where(in_b, features, 0.0).sum(axis=0) / cnt
        var = np.where(in_b, (features - mu[None, :]) ** 2, 0.0).sum(axis=0) / cnt
    else:
        mu = features.mean(axis=0)
        var = features.var(axis=0)
    # Dead-feature floor: silent channels initialize to unit variance so waking/noisy bursts don't explode
    var = np.where(var < 1e-6, 1.0, var)
    return mu.astype(np.float64), var.astype(np.float64)


def causal_running_zscore_huber(
    features: np.ndarray,
    init_mean: np.ndarray,
    init_var: np.ndarray,
    tau_s: float = 30.0,
    bin_ms: int = 20,
    use_huber_gate: bool = True,
    ref_var: np.ndarray | None = None,
) -> np.ndarray:
    """Strictly causal bin-by-bin online running z-score with burst-damped updates and Huber soft-clamp.

    Crucial physical property:
    1. Prediction at bin `t` depends ONLY on `features[0..t]` and `(init_mean, init_var)` -> exact 0.0 lookahead!
    2. When an electrode goes hot/bursty mid-session (`drifted_30s`), clamping instantaneous innovations
       prevents a single burst from corrupting running mean, while `var` adapts smoothly to suppress the hot channel!
    """
    k = bin_ms / 1000.0 / tau_s
    mean = np.array(init_mean, dtype=np.float64, copy=True)
    var = np.array(init_var, dtype=np.float64, copy=True)
    out = np.empty_like(features, dtype=np.float64)

    # Channel reliability gate from calibration prefix vs source variance
    if use_huber_gate and ref_var is not None:
        ratio = (init_var + 1e-3) / (ref_var + 1e-3)
        med = float(np.median(ratio))
        rel_jump = np.abs(np.log(np.maximum(ratio / max(med, 1e-2), 1e-3)))
        ch_gate = 1.0 / np.sqrt(1.0 + (np.maximum(0.0, rel_jump - 1.0) / 0.8) ** 4)
    else:
        ch_gate = np.ones(features.shape[1], dtype=np.float64)

    for idx in range(len(features)):
        row = features[idx]
        delta = row - mean
        if use_huber_gate:
            # Softly cap mean-update innovation at 5 sigma while letting variance absorb the full excursion!
            sigma = np.sqrt(np.maximum(var, 1e-8))
            delta_mean = np.clip(delta, -5.0 * sigma, 5.0 * sigma)
            mean = mean + k * delta_mean
            var = (1.0 - k) * (var + k * delta * delta)
            z = (row - mean) / np.sqrt(np.maximum(var, 1e-8))
            out[idx] = (4.5 * np.tanh(z / 4.5)) * ch_gate
        else:
            mean = mean + k * delta
            var = (1.0 - k) * (var + k * delta * delta)
            out[idx] = (row - mean) / np.sqrt(np.maximum(var, 1e-8))
    return out


def causal_output_smooth(values: np.ndarray, beta: float = 0.10) -> np.ndarray:
    """Strictly causal exponential output smoother (`y_hat[t] = beta * raw[t] + (1 - beta) * y_hat[t-1]`)."""
    if beta >= 1.0:
        return values.copy()
    out = np.empty_like(values, dtype=np.float64)
    prev = values[0].astype(np.float64)
    out[0] = prev
    one_m = 1.0 - beta
    for t in range(1, len(values)):
        prev = beta * values[t] + one_m * prev
        out[t] = prev
    return out


def fit_ridge_with_bias(x: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """Fit `(D+1, 7)` ridge weights with unpenalized intercept column at index -1."""
    xb = np.column_stack([x, np.ones(len(x), dtype=np.float64)])
    gram = (xb.T @ xb) / len(xb)
    pen = np.full(xb.shape[1], alpha, dtype=np.float64)
    pen[-1] = 0.0
    gram.flat[:: gram.shape[0] + 1] += pen
    return np.linalg.solve(gram, (xb.T @ y) / len(xb))


@dataclass
class BaseProstheticDecoder:
    weights: np.ndarray          # (D+1, 7)
    source_mean: np.ndarray      # (D,)
    source_var: np.ndarray       # (D,)
    target_mean: np.ndarray      # (7,)
    target_scale: np.ndarray     # (7,)
    recent_drift_prior: np.ndarray  # (D+1, 7)


def fit_base_prosthetic(
    day_blocks: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]],
    alpha: float = 1.0,
    taus_ms: tuple[int, ...] = (80, 200, 480),
    use_step1_sqrt: bool = True,
    use_step2_running: bool = True,
    use_step3_drift_prior: bool = True,
) -> BaseProstheticDecoder:
    """Fit base decoder + recent-day drift prior strictly on held-in `day_blocks`."""
    raw_feat_all = []
    norm_x_all = []
    y_all = []
    per_day_xy = []

    for day_id in sorted(day_blocks):
        day_xs, day_ys = [], []
        for sp, tg, mk in day_blocks[day_id]:
            feat = causal_exp_features(sp, taus_ms=taus_ms, use_poisson_sqrt=use_step1_sqrt)
            raw_feat_all.append(feat)
            init_bins = min(len(feat), 1500)
            mu0, var0 = prefix_stats_robust(feat[:init_bins], use_huber=use_step2_running)
            if use_step2_running:
                zf = causal_running_zscore_huber(feat, mu0, var0, tau_s=30.0, use_huber_gate=True)
            else:
                zf = (feat - mu0) / np.sqrt(np.maximum(var0, 1e-8))
            valid = mk & np.all(np.isfinite(tg), axis=1)
            norm_x_all.append(zf[valid])
            y_all.append(tg[valid].astype(np.float64))
            day_xs.append(zf[valid])
            day_ys.append(tg[valid].astype(np.float64))
        per_day_xy.append((np.concatenate(day_xs, axis=0), np.concatenate(day_ys, axis=0)))

    pooled_raw = np.concatenate(raw_feat_all, axis=0)
    src_mu, src_var = prefix_stats_robust(pooled_raw, use_huber=use_step2_running)

    x_cat = np.concatenate(norm_x_all, axis=0)
    y_cat = np.concatenate(y_all, axis=0)
    t_mean = y_cat.mean(axis=0)
    t_scale = np.where(y_cat.std(axis=0) < 1e-6, 1.0, y_cat.std(axis=0))

    w_base = fit_ridge_with_bias(x_cat, y_cat, alpha=alpha)

    # Recent 3-day residual drift prior (learns slow directional electrode drift across held-in days)
    if use_step3_drift_prior and len(per_day_xy) >= 3:
        deltas = []
        for dx, dy in per_day_xy[-3:]:
            xb = np.column_stack([dx, np.ones(len(dx), dtype=np.float64)])
            res = dy - (xb @ w_base)
            deltas.append(fit_ridge_with_bias(dx, res, alpha=100.0))
        drift_prior = np.mean(deltas, axis=0)
    else:
        drift_prior = np.zeros_like(w_base)

    return BaseProstheticDecoder(
        weights=w_base,
        source_mean=src_mu,
        source_var=src_var,
        target_mean=t_mean,
        target_scale=t_scale,
        recent_drift_prior=drift_prior,
    )


def adapt_low_rank_patch(
    base: BaseProstheticDecoder,
    calib_z: np.ndarray,
    calib_targets: np.ndarray,
    calib_mask: np.ndarray,
    alpha: float = 100.0,
    rank: int = 6,
    use_drift_prior: bool = True,
    use_low_rank: bool = True,
) -> np.ndarray:
    """Adapt `(D+1, 7)` weights using short supervised calibration prefix (or return base+prior if 0s/unlabeled)."""
    w0 = base.weights + (base.recent_drift_prior if use_drift_prior else 0.0)
    valid = calib_mask & np.all(np.isfinite(calib_targets), axis=1)
    if not use_low_rank or int(valid.sum()) < 20:
        return w0.copy()

    x = calib_z[valid]
    y = calib_targets[valid].astype(np.float64)
    xb = np.column_stack([x, np.ones(len(x), dtype=np.float64)])
    y_norm = (y - base.target_mean) / base.target_scale
    w0_norm = (w0 - np.vstack([np.zeros((w0.shape[0] - 1, 7)), base.target_mean[None, :]])) / base.target_scale[None, :]
    residual = y_norm - (xb @ w0_norm)

    d_dim = x.shape[1]
    mu_x = x.mean(axis=0)
    bias_cross = residual.mean(axis=0)
    bias_norm = 1.0 + alpha

    gram = (x.T @ x) / len(x)
    gram.flat[:: d_dim + 1] += alpha
    gram -= np.outer(mu_x, mu_x) / bias_norm
    cross = (x.T @ residual) / len(x) - mu_x[:, None] * bias_cross / bias_norm
    delta = np.linalg.solve(gram, cross)

    if rank < 7:
        cov = delta.T @ cross
        cov = 0.5 * (cov + cov.T)
        cov *= base.target_scale[:, None] * base.target_scale[None, :]
        _, axes = np.linalg.eigh(cov)
        axes = axes[:, -rank:]
        proj = ((delta * base.target_scale) @ axes) @ (axes.T / base.target_scale)
    else:
        proj = delta

    bias_delta = (bias_cross - mu_x @ proj) / bias_norm
    patch_phys = np.vstack([proj * base.target_scale[None, :], bias_delta[None, :] * base.target_scale[None, :]])
    return w0 + patch_phys
