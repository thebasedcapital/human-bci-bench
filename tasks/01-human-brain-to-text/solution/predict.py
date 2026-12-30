#!/usr/bin/env python3
"""5-Step Physics-Grounded Bespoke Reference Pipeline for Task 01 (`01-human-brain-to-text`).

Supports leave-one-out step ablations via `T1_ABLATE_STEP={0,1,2,3,4,5}`:
- Step 1: Temporal stroke smoothing + Poisson Anscombe square-root variance stabilization
- Step 2: Robust 5%–95% trimmed session alignment + hot/dead electrode consensus reliability shield
- Step 3: Overlapping 280 ms pen-stroke patch BiGRU + Willett offset/white-noise biophysical training
- Step 4: Order-invariant unsupervised test-time day affine recalibration (`CORP`-style pseudo-label TTA)
- Step 5: Train-only character 4-gram + word-trie CTC prefix beam rescoring
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

TASK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_DIR))
from model_lib import (  # noqa: E402
    CharNGramLM,
    StrokePatchBiGRU,
    ctc_beam_decode,
    greedy_ctc_decode,
    preprocess_session_trials,
    unsupervised_tta_day_adapter,
)

CKPT_DIR = Path(__file__).resolve().parent / "checkpoints"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    ablate = int(os.environ.get("T1_ABLATE_STEP", "0"))
    use_s1 = ablate != 1
    use_s2 = ablate != 2
    use_s3 = ablate != 3
    use_s4 = ablate != 4
    use_s5 = ablate != 5

    # Determine which trained checkpoint matches the front-end / backbone setting
    if not use_s1:
        ckpt_name = "ref_no_s1.pt"
    elif not use_s3:
        ckpt_name = "ref_no_s3.pt"
    else:
        ckpt_name = "ref_full.pt"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(CKPT_DIR / ckpt_name, map_location="cpu", weights_only=False)
    ref_rate = ck["ref_rate"]
    lm = CharNGramLM.from_dict(ck["lm"]) if use_s5 else None

    patch_win = ck["patch_win"]
    patch_stride = ck["patch_stride"]
    model = StrokePatchBiGRU(
        n_days=ck["n_days"],
        patch_win=patch_win,
        patch_stride=patch_stride,
        hidden=ck["hidden"],
        n_layers=ck.get("n_layers", 3),
        dropout=0.30,
    ).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    out: dict[str, list[str]] = {}
    for npz_path in sorted(args.input_dir.glob("*.npz")):
        with np.load(npz_path, allow_pickle=False) as d:
            spikes = d["spikes"]
            bounds = d["trial_bounds"]

        trs, _ = preprocess_session_trials(
            spikes,
            bounds,
            ref_raw_rate=ref_rate,
            use_step1_sqrt=use_s1,
            use_step2_robust_gate=use_s2,
        )

        if use_s4:
            w_ad, b_ad = unsupervised_tta_day_adapter(model, trs, lm, device=device, steps=6)
        else:
            with torch.no_grad():
                w_ad = torch.stack([l.weight.detach() for l in model.day_linears], dim=0).mean(0).to(device)
                b_ad = torch.stack([l.bias.detach() for l in model.day_linears], dim=0).mean(0).to(device)

        preds = []
        for tr in trs:
            xt = torch.from_numpy(tr).unsqueeze(0).to(device)
            with torch.no_grad():
                xa = F.linear(xt, w_ad, b_ad)
                lp, ol = model.forward_adapted(xa, torch.tensor([len(tr)], device=device))
                seq = lp[0, : int(ol[0].item())].cpu().numpy()
            if use_s5 and lm is not None:
                preds.append(ctc_beam_decode(seq, lm, beam_width=12))
            else:
                preds.append(greedy_ctc_decode(seq))
        out[npz_path.stem] = preds

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
