#!/usr/bin/env python3
"""Chronic Brain-to-Text Reference Pipeline for Task 01 (`01-human-brain-to-text`).

Default (`T1_ABLATE_STEP` unset or `v2`):
- Stavisky-inspired 3-seed Dual-Head `HybridLanguageBiGRU` (CTC + Neural Language Encoder)
- Linear smoothed firing rates + 5%-95% trimmed session alignment + hot/dead channel shield
- Order-invariant ensemble-consensus unsupervised TTA with adaptive confidence fallback
- N-best character 4-gram CTC beam search rescored by ensemble NLE cosine similarity (`lambda_nle=3.0`)

Legacy leave-one-out ablations (`T1_ABLATE_STEP={0,1,2,3,4,5}`) remain supported for reproduction.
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
from nle_ensemble import (  # noqa: E402
    HybridLanguageBiGRU,
    SentenceEmbedder,
    ctc_beam_decode_nbest,
    ensemble_tta_adapt,
)

CKPT_DIR = Path(__file__).resolve().parent / "checkpoints"


def run_nle_ensemble_v2(input_dir: Path, output_path: Path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(CKPT_DIR / "nle_ensemble_v2.pt", map_location="cpu", weights_only=False)
    ref_rate = ck["ref_rate"]
    lm = CharNGramLM.from_dict(ck["lm"])
    embedder = SentenceEmbedder.from_dict(ck["embedder"])
    lambda_nle = float(ck.get("lambda_nle", 3.0))

    models: list[HybridLanguageBiGRU] = []
    for sd in ck["state_dicts"]:
        m = HybridLanguageBiGRU(
            hidden=int(ck["hidden"]),
            n_layers=int(ck["n_layers"]),
            emb_dim=int(ck["emb_dim"]),
            dropout=float(ck["dropout"]),
        ).to(device)
        m.load_state_dict(sd)
        m.eval()
        models.append(m)

    out: dict[str, list[str]] = {}
    for npz_path in sorted(input_dir.glob("*.npz")):
        with np.load(npz_path, allow_pickle=False) as d:
            spikes = d["spikes"]
            bounds = d["trial_bounds"]

        trs, _ = preprocess_session_trials(
            spikes,
            bounds,
            ref_raw_rate=ref_rate,
            use_step1_sqrt=False,
            use_step2_robust_gate=True,
        )
        adapters = ensemble_tta_adapt(models, trs, lm, device=device, steps=8)

        preds: list[str] = []
        for tr in trs:
            xt = torch.from_numpy(tr).unsqueeze(0).to(device)
            lt = torch.tensor([len(tr)], device=device)
            probs_sum = None
            emb_sum = None
            with torch.no_grad():
                for m, (w_ad, b_ad) in zip(models, adapters):
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                        lp, ol, z = m.forward_adapted(F.linear(xt, w_ad, b_ad), lt)
                    p = torch.exp(lp[0, : int(ol[0].item())].float()).cpu().numpy()
                    probs_sum = p if probs_sum is None else (probs_sum + p)
                    z_np = z[0].float().cpu().numpy()
                    emb_sum = z_np if emb_sum is None else (emb_sum + z_np)
            seq_lp = np.log(np.maximum(probs_sum / len(models), 1e-9))
            z_ens = emb_sum / max(float(np.linalg.norm(emb_sum)), 1e-8)

            nbest = ctc_beam_decode_nbest(seq_lp, lm, beam_width=16, n_best=12)
            cand_strs = [s for _, s in nbest]
            cand_embs = embedder.encode(cand_strs)
            cand_sims = cand_embs @ z_ens
            best_i = int(np.argmax([sc + lambda_nle * float(sim) for (sc, _), sim in zip(nbest, cand_sims)]))
            preds.append(cand_strs[best_i])
        out[npz_path.stem] = preds
        if device.type == "cuda":
            torch.cuda.empty_cache()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(out, indent=2) + "\n")


def run_legacy_ablation(input_dir: Path, output_path: Path, ablate: int) -> None:
    use_s1 = ablate != 1
    use_s2 = ablate != 2
    use_s3 = ablate != 3
    use_s4 = ablate != 4
    use_s5 = ablate != 5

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

    model = StrokePatchBiGRU(
        n_days=ck["n_days"],
        patch_win=ck["patch_win"],
        patch_stride=ck["patch_stride"],
        hidden=ck["hidden"],
        n_layers=ck.get("n_layers", 3),
        dropout=0.30,
    ).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    out: dict[str, list[str]] = {}
    for npz_path in sorted(input_dir.glob("*.npz")):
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

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(out, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    ablate_env = os.environ.get("T1_ABLATE_STEP", "").strip()
    if ablate_env in ("0", "1", "2", "3", "4", "5"):
        run_legacy_ablation(args.input_dir, args.output, int(ablate_env))
    else:
        run_nle_ensemble_v2(args.input_dir, args.output)


if __name__ == "__main__":
    main()
