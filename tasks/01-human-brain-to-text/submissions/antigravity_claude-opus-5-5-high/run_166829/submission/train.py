import sys, glob, time, json, math
import numpy as np
import torch
import torch.nn as nn
import os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import *

torch.manual_seed(0); np.random.seed(0)
dev = args_dev = None

args = dict(a.split('=') for a in sys.argv[1:])
VAL = [int(v) for v in args.get('val', '7,8').split(',') if v]
EPOCHS = int(args.get('epochs', 150))
OUT = args.get('out', '/tmp/model.pt')
SEED = int(args.get('seed', 0))
dev = args.get('dev', 'cuda')
HID = int(args.get('hid', 256))
torch.manual_seed(SEED); np.random.seed(SEED)


def load(k):
    d = np.load(os.path.join(HERE, '..', 'data', 'train', f'train_{k:02d}.npz'))
    z = preprocess_session(d['spikes'])
    items = []
    for (a, b), c in zip(d['trial_bounds'], d['cues']):
        items.append((z[a:b], np.array([C2I[ch] for ch in str(c)]), str(c), k))
    return items

train, val = [], []
for k in range(1, 9):
    (val if k in VAL else train).extend(load(k))
print('train', len(train), 'val', len(val), flush=True)


def augment(x):
    # x: [T,C] numpy at 20ms
    T, C = x.shape
    # temporal stretch
    r = np.exp(np.random.uniform(-0.25, 0.25))
    nT = max(8, int(T * r))
    idx = np.clip((np.arange(nT) / r).astype(int), 0, T - 1)
    x = x[idx]
    # random time shift of frame phase
    s = np.random.randint(DS)
    x = x[s:]
    # per-channel gain/offset (firing rate shifts)
    x = x * np.random.lognormal(0, 0.2, (1, C)) + np.random.normal(0, 0.3, (1, C))
    # slow drift in offset
    if np.random.rand() < 0.5:
        ramp = np.linspace(0, 1, len(x))[:, None] * np.random.normal(0, 0.3, (1, C))
        x = x + ramp
    # channel mixing (neural drift)
    if np.random.rand() < 0.5:
        M = np.eye(C) + np.random.normal(0, 0.03, (C, C))
        x = x @ M
    # channel dropout
    p = np.random.uniform(0, 0.2)
    x = x * (np.random.rand(1, C) > p)
    # burst channels
    if np.random.rand() < 0.3:
        nb = np.random.randint(1, 8)
        ch = np.random.choice(C, nb, replace=False)
        x[:, ch] += np.random.uniform(1, 4, nb) * (np.random.rand(len(x), nb) < 0.2)
    # white noise
    x = x + np.random.normal(0, 0.2, x.shape)
    return x.astype(np.float32)


def batchify(items, aug):
    xs, ys = [], []
    for x, y, _, _ in items:
        if aug:
            x = augment(x)
        xs.append(torch.from_numpy(downsample(x)))
        ys.append(torch.from_numpy(y))
    xl = torch.tensor([len(x) for x in xs])
    yl = torch.tensor([len(y) for y in ys])
    X = nn.utils.rnn.pad_sequence(xs, batch_first=True)
    Y = torch.cat(ys)
    return X.to(dev), Y.to(dev), xl, yl


def cer(p, t):
    d = np.arange(len(t) + 1)
    for i, pc in enumerate(p, 1):
        nd = d.copy(); nd[0] = i
        for j, tc in enumerate(t, 1):
            nd[j] = min(d[j] + 1, nd[j - 1] + 1, d[j - 1] + (pc != tc))
        d = nd
    return d[-1]


def evaluate(model, items):
    model.eval(); E = N = 0; outs = []
    with torch.no_grad():
        for x, _, s, _ in items:
            lp = model(torch.from_numpy(downsample(x))[None].to(dev))[0].cpu().numpy()
            p = greedy_decode(lp); outs.append(p)
            E += cer(p, s); N += len(s)
    model.train()
    return E / max(N, 1), outs


model = Decoder(hid=HID).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
steps_per_ep = math.ceil(len(train) / 16)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=EPOCHS * steps_per_ep, pct_start=0.1)
ctc = nn.CTCLoss(zero_infinity=True)
t0 = time.time()
for ep in range(EPOCHS):
    perm = np.random.permutation(len(train)); tl = 0
    for i in range(0, len(train), 16):
        try:
            X, Y, xl, yl = batchify([train[j] for j in perm[i:i + 16]], True)
            lp = model(X).transpose(0, 1)
            loss = ctc(lp, Y, xl, yl)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tl += loss.item()
        except torch.OutOfMemoryError:
            opt.zero_grad(); X = Y = lp = loss = None; torch.cuda.empty_cache(); time.sleep(0.5)
        sched.step()
    if (ep + 1) % 10 == 0 or ep == EPOCHS - 1:
        torch.save(model.state_dict(), OUT)
        msg = f'ep {ep+1} loss {tl/steps_per_ep:.3f} t {time.time()-t0:.0f}s'
        if val:
            try:
                c, outs = evaluate(model, val)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache(); c, outs = -1, ['oom']
            msg += f' valCER {c:.3f} | {outs[0][:60]} <- {val[0][2][:60]}'
        print(msg, flush=True)
torch.save(model.state_dict(), OUT)
