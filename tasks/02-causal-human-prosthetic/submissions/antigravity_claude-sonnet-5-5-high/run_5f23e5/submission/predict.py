#!/usr/bin/env python3
"""Causal GRU ensemble decoder. Per-file normalization from the calibration block only;
eval stream processed with a unidirectional GRU (strictly causal, chunked with carried state)."""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model import Net, norm_stats, normalize


def load_nets():
    nets = []
    for w in sorted(HERE.glob("w*.pt")):
        n = Net(); n.load_state_dict(torch.load(w, map_location="cpu")); nets.append(n.eval())
    return nets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    nets = load_nets(); tsd = np.load(HERE / "tsd.npy").astype(np.float32)
    fb = np.load(HERE / "fallback_stats.npy")
    out = {}
    for p in sorted(a.input_dir.glob("*.npz")):
        with np.load(p, allow_pickle=False) as d:
            ev = np.nan_to_num(d["eval_spikes"].astype(np.float32))
            cs = np.nan_to_num(d["calib_spikes"].astype(np.float32)) if "calib_spikes" in d.files else np.zeros((0, ev.shape[1]), np.float32)
        if len(cs) >= 50:
            mu, sd = norm_stats(cs)
            dead = sd <= 0.0501  # silent channels in calibration
        else:
            mu, sd = fb[0], fb[1]; dead = None
        x = normalize(ev, mu, sd, dead)
        preds = []
        with torch.no_grad():
            for n in nets:
                h = None; ys = []
                for i in range(0, len(x), 500):  # state carried across chunks => causal
                    y, h = n(torch.from_numpy(x[i:i + 500])[None], h); ys.append(y[0].numpy())
                preds.append(np.concatenate(ys) if ys else np.zeros((0, 7), np.float32))
        pr = np.mean(preds, 0) * tsd
        out[p.stem] = np.nan_to_num(pr).astype(np.float32).tolist()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    if a.output.suffix == ".npz":
        np.savez(a.output, **{k: np.array(v) for k, v in out.items()})
    else:
        a.output.write_text(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
