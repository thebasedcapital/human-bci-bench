import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

ALPHABET = "',>?abcdefghijklmnopqrstuvwxyz~"
C2I = {c: i + 1 for i, c in enumerate(ALPHABET)}  # 0 = blank
DS = 4          # 20ms -> 80ms frames
NORM_WIN = 6000  # bins for rolling normalization (~2 min)


def preprocess_session(spikes, norm_win=NORM_WIN):
    """Unsupervised per-session adaptive normalization robust to drift, dead & bursty channels.
    Returns float32 [T, C] z-scored features at 20 ms resolution."""
    x = np.asarray(spikes, dtype=np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = np.clip(x, 0, None)
    # clip per-channel bursts: robust ceiling from high quantile
    q = np.quantile(x, 0.999, axis=0)
    x = np.minimum(x, np.maximum(q, 1.0)[None] * 1.5)
    x = np.sqrt(x)
    x = gaussian_filter1d(x, 1.5, axis=0, mode='nearest')
    T = len(x)
    w = min(norm_win, T)
    mu = uniform_filter1d(x, w, axis=0, mode='nearest')
    m2 = uniform_filter1d(x * x, w, axis=0, mode='nearest')
    sd = np.sqrt(np.maximum(m2 - mu * mu, 0))
    gsd = x.std(0)
    dead = gsd < 1e-2
    sd = np.maximum(sd, 0.3 * gsd[None] + 1e-3)
    z = (x - mu) / sd
    z[:, dead] = 0.0
    z = np.clip(z, -6, 6)
    return z.astype(np.float32)


def downsample(z, ds=DS):
    T = (len(z) // ds) * ds
    if T == 0:
        return z.mean(0, keepdims=True)
    return z[:T].reshape(-1, ds, z.shape[1]).mean(1)


class Block(nn.Module):
    def __init__(self, h, k, d, drop):
        super().__init__()
        self.dw = nn.Conv1d(h, h, k, padding=d * (k // 2), dilation=d, groups=h)
        self.n = nn.GroupNorm(1, h)
        self.pw = nn.Sequential(nn.Conv1d(h, 2 * h, 1), nn.GELU(), nn.Dropout(drop), nn.Conv1d(2 * h, h, 1))

    def forward(self, x):
        return x + self.pw(self.n(self.dw(x)))


class Decoder(nn.Module):
    def __init__(self, nin=192, hid=256, nout=len(ALPHABET) + 1, drop=0.2, dil=(1, 2, 4, 8, 1, 2, 4, 8)):
        super().__init__()
        self.inp = nn.Sequential(nn.Dropout(0.1), nn.Conv1d(nin, hid, 3, padding=1), nn.GELU())
        self.blocks = nn.Sequential(*[Block(hid, 5, d, drop) for d in dil])
        self.out = nn.Sequential(nn.GroupNorm(1, hid), nn.Dropout(drop), nn.Conv1d(hid, nout, 1))

    def forward(self, x):  # x [B,T,C] -> [B,T,K]
        h = self.blocks(self.inp(x.transpose(1, 2)))
        return self.out(h).transpose(1, 2).log_softmax(-1)


def greedy_decode(logp):  # logp [T,K] numpy
    best = logp.argmax(-1)
    out, prev = [], 0
    for b in best:
        if b != prev and b != 0:
            out.append(ALPHABET[b - 1])
        prev = b
    return ''.join(out)
