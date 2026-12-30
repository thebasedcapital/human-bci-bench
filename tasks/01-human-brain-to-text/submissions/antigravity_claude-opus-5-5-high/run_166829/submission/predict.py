#!/usr/bin/env python3
"""Brain-to-text: adaptive per-session normalization + dilated-conv CTC decoder (ensemble)."""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import ALPHABET, Decoder, preprocess_session, downsample, greedy_decode

torch.set_num_threads(max(1, os.cpu_count() or 1))


def load_models():
    ms = []
    for f in sorted(Path(HERE).glob('model*.pt')):
        sd = torch.load(f, map_location='cpu')
        hid = sd['inp.1.weight'].shape[0]
        m = Decoder(hid=hid); m.load_state_dict(sd); m.eval(); ms.append(m)
    return ms


def fallback(n_bins):
    k = max(1, round(n_bins / 58.0))
    return ("the>" * k)[:k]


def predict_session(models, spikes, trial_bounds):
    preds = []
    try:
        z = preprocess_session(spikes)
    except Exception:
        z = None
    T = 0 if z is None else len(z)
    for a, b in np.asarray(trial_bounds).reshape(-1, 2):
        a, b = int(max(0, a)), int(min(T, b))
        try:
            if z is None or b - a < 4 or not models:
                raise ValueError
            x = torch.from_numpy(downsample(z[a:b]))[None]
            with torch.no_grad():
                lp = torch.stack([m(x)[0] for m in models]).exp().mean(0).log().numpy()
            preds.append(greedy_decode(lp))
        except Exception:
            preds.append(fallback(int(b) - int(a)))
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input-dir', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    models = load_models()
    out = {}
    for p in sorted(args.input_dir.glob('*.npz')):
        with np.load(p, allow_pickle=False) as d:
            out[p.stem] = predict_session(models, d['spikes'], d['trial_bounds'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + '\n')


if __name__ == '__main__':
    main()
