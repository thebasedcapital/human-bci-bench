#!/usr/bin/env python3
"""5-Step Causal Experimentalist Reference Pipeline for Task 02 (`02-causal-human-prosthetic`).

Supports `--ablate-step {1,2,3,4,5}` via environment variable `T2_ABLATE_STEP` for exact
leave-one-out step ablations through the official offline `tests/grade.py` verifier.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

TASK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_DIR))
from model_lib import (  # noqa: E402
    BaseProstheticDecoder,
    adapt_low_rank_patch,
    causal_exp_features,
    causal_output_smooth,
    fit_ridge_with_bias,
    prefix_stats_robust,
)

DEFAULT_TRAIN_DIR = Path("/home/dell/data/human-bci-bench/task2_train")
DEFAULT_WEIGHTS_NPZ = Path(__file__).resolve().parent / "base_weights.npz"


def run_causal_zscore(
    features: np.ndarray,
    init_mean: np.ndarray,
    init_var: np.ndarray,
    ref_var: np.ndarray,
    use_step2_online: bool = True,
    use_step3_anomaly_shield: bool = True,
    tau_s: float = 30.0,
    bin_ms: int = 20,
) -> np.ndarray:
    """Strictly causal front-end with independent toggles for Step 2 (online running stats)
    and Step 3 (hot/dead electrode variance-jump shield + Huber innovation clamp).
    """
    if use_step3_anomaly_shield:
        ratio = (init_var + 1e-3) / (ref_var + 1e-3)
        med = float(np.median(ratio))
        rel_jump = np.abs(np.log(np.maximum(ratio / max(med, 1e-2), 1e-3)))
        ch_gate = 1.0 / np.sqrt(1.0 + (np.maximum(0.0, rel_jump - 1.0) / 0.8) ** 4)
    else:
        ch_gate = np.ones(features.shape[1], dtype=np.float64)

    if not use_step2_online:
        z = (features - init_mean) / np.sqrt(np.maximum(init_var, 1e-8))
        if use_step3_anomaly_shield:
            z = (4.5 * np.tanh(z / 4.5)) * ch_gate
        return z

    k = bin_ms / 1000.0 / tau_s
    mean = np.array(init_mean, dtype=np.float64, copy=True)
    var = np.array(init_var, dtype=np.float64, copy=True)
    out = np.empty_like(features, dtype=np.float64)

    for idx in range(len(features)):
        row = features[idx]
        delta = row - mean
        if use_step3_anomaly_shield:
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


def build_or_load_base(
    train_dir: Path,
    ablate_step: int,
) -> tuple[BaseProstheticDecoder, tuple[int, ...], bool, bool, bool, bool, float]:
    use_s1 = ablate_step != 1
    use_s2 = ablate_step != 2
    use_s3 = ablate_step != 3
    use_s4 = ablate_step != 4
    use_s5 = ablate_step != 5

    taus = (80, 200, 480) if use_s1 else (240,)
    beta = 0.10 if use_s5 else 1.0

    cache_path = Path(__file__).resolve().parent / f"cached_base_s{ablate_step}.npz"
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as c:
            base = BaseProstheticDecoder(
                weights=c["weights"],
                source_mean=c["source_mean"],
                source_var=c["source_var"],
                target_mean=c["target_mean"],
                target_scale=c["target_scale"],
                recent_drift_prior=c["recent_drift_prior"],
            )
        return base, taus, use_s1, use_s2, use_s3, use_s4, beta

    day_blocks: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = defaultdict(list)
    for npz_path in sorted(train_dir.glob("*.npz")):
        with np.load(npz_path, allow_pickle=False) as d:
            day_idx = int(d["day_index"])
            day_blocks[day_idx].append((d["spikes"], d["targets"], d["eval_mask"]))

    raw_all, x_all, y_all, per_day_xy = [], [], [], []
    for day_id in sorted(day_blocks):
        dxs, dys = [], []
        for sp, tg, mk in day_blocks[day_id]:
            feat = causal_exp_features(sp, taus_ms=taus, use_poisson_sqrt=use_s1)
            raw_all.append(feat)
            mu0, var0 = prefix_stats_robust(feat[: min(len(feat), 1500)], use_huber=use_s3)
            zf = run_causal_zscore(
                feat,
                mu0,
                var0,
                var0,
                use_step2_online=use_s2,
                use_step3_anomaly_shield=use_s3,
            )
            valid = mk & np.all(np.isfinite(tg), axis=1)
            x_all.append(zf[valid])
            y_all.append(tg[valid].astype(np.float64))
            dxs.append(zf[valid])
            dys.append(tg[valid].astype(np.float64))
        per_day_xy.append((np.concatenate(dxs, axis=0), np.concatenate(dys, axis=0)))

    src_mu, src_var = prefix_stats_robust(np.concatenate(raw_all, axis=0), use_huber=use_s3)
    xc = np.concatenate(x_all, axis=0)
    yc = np.concatenate(y_all, axis=0)
    t_mean = yc.mean(axis=0)
    t_scale = np.where(yc.std(axis=0) < 1e-6, 1.0, yc.std(axis=0))
    w_base = fit_ridge_with_bias(xc, yc, alpha=1.0)

    if use_s4 and len(per_day_xy) >= 3:
        deltas = []
        for dx, dy in per_day_xy[-3:]:
            xb = np.column_stack([dx, np.ones(len(dx), dtype=np.float64)])
            deltas.append(fit_ridge_with_bias(dx, dy - (xb @ w_base), alpha=100.0))
        drift_prior = np.mean(deltas, axis=0)
    else:
        drift_prior = np.zeros_like(w_base)

    base = BaseProstheticDecoder(
        weights=w_base,
        source_mean=src_mu,
        source_var=src_var,
        target_mean=t_mean,
        target_scale=t_scale,
        recent_drift_prior=drift_prior,
    )
    np.savez(
        cache_path,
        weights=base.weights,
        source_mean=base.source_mean,
        source_var=base.source_var,
        target_mean=base.target_mean,
        target_scale=base.target_scale,
        recent_drift_prior=base.recent_drift_prior,
    )
    return base, taus, use_s1, use_s2, use_s3, use_s4, beta


def predict_case(
    base: BaseProstheticDecoder,
    calib_spikes: np.ndarray,
    calib_targets: np.ndarray,
    calib_mask: np.ndarray,
    eval_spikes: np.ndarray,
    taus: tuple[int, ...],
    use_s1: bool,
    use_s2: bool,
    use_s3: bool,
    use_s4: bool,
    beta: float,
) -> np.ndarray:
    c_feat = causal_exp_features(calib_spikes, taus_ms=taus, use_poisson_sqrt=use_s1)
    e_feat = causal_exp_features(eval_spikes, taus_ms=taus, use_poisson_sqrt=use_s1)

    if use_s2 and len(c_feat) > 0:
        init_mu, init_var = prefix_stats_robust(c_feat, use_huber=use_s3)
    else:
        init_mu, init_var = base.source_mean, base.source_var

    c_z = run_causal_zscore(
        c_feat,
        init_mu,
        init_var,
        base.source_var,
        use_step2_online=use_s2,
        use_step3_anomaly_shield=use_s3,
    )
    e_z = run_causal_zscore(
        e_feat,
        init_mu,
        init_var,
        base.source_var,
        use_step2_online=use_s2,
        use_step3_anomaly_shield=use_s3,
    )

    w_adapted = adapt_low_rank_patch(
        base,
        c_z,
        calib_targets,
        calib_mask,
        alpha=100.0,
        rank=6,
        use_drift_prior=use_s4,
        use_low_rank=use_s4,
    )
    eb = np.column_stack([e_z, np.ones(len(e_z), dtype=np.float64)])
    raw_pred = eb @ w_adapted
    return causal_output_smooth(raw_pred, beta=beta)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-dir", type=Path, default=DEFAULT_TRAIN_DIR)
    args = parser.parse_args()

    ablate_step = int(os.environ.get("T2_ABLATE_STEP", "0"))
    base, taus, s1, s2, s3, s4, beta = build_or_load_base(args.train_dir, ablate_step=ablate_step)

    out = {}
    for npz_path in sorted(args.input_dir.glob("*.npz")):
        with np.load(npz_path, allow_pickle=False) as d:
            pred = predict_case(
                base,
                d["calib_spikes"],
                d["calib_targets"],
                d["calib_mask"],
                d["eval_spikes"],
                taus,
                s1,
                s2,
                s3,
                s4,
                beta,
            )
        out[npz_path.stem] = np.round(pred, 7).tolist()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
