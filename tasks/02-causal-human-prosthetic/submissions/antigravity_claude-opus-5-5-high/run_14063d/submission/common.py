import numpy as np

TAUS = (2.0, 5.0, 12.0, 30.0)  # bins (20 ms) exponential smoothing time constants


def calib_norm_stats(calib_spikes, eps=0.05):
    """Per-channel mean/std from the calibration block (separate recording => no eval leakage)."""
    x = np.sqrt(np.clip(np.nan_to_num(calib_spikes.astype(np.float64)), 0, None))
    mu = x.mean(0)
    sd = x.std(0)
    bad = sd < 1e-3
    sd = np.maximum(sd, eps)
    return mu, sd, bad


def normalize(spikes, mu, sd, bad, clip=5.0):
    x = np.sqrt(np.clip(np.nan_to_num(spikes.astype(np.float64)), 0, None))
    z = (x - mu) / sd
    z[:, bad] = 0.0
    return np.clip(z, -clip, clip).astype(np.float32)


def causal_ema_features(z, taus=TAUS):
    """Strictly causal exponential filters: feature at t depends on z[:t+1] only."""
    T, C = z.shape
    feats = []
    for tau in taus:
        a = np.exp(-1.0 / tau)
        out = np.empty_like(z)
        acc = np.zeros(C, dtype=np.float64)
        # vectorized via scipy lfilter (causal IIR)
        from scipy.signal import lfilter
        out = lfilter([1 - a], [1, -a], z, axis=0).astype(np.float32)
        feats.append(out)
    return np.concatenate(feats, 1)
