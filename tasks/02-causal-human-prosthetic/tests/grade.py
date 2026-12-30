#!/usr/bin/env python3
"""Offline Verifier for Task 02 (`02-causal-human-prosthetic`).

Stages 28 unseen evaluation cases (7 unseen future days × 4 regimes: `zero_shot_0s`, `few_shot_15s`,
`few_shot_30s`, `drifted_30s`) under opaque stems (`case_<hex>.npz`) with `eval_targets` and
`eval_mask` stripped, plus two strict anti-cheat probes:
1. `gate_strict_causality`: Runs `predict.py` on a 600-bin prefix vs full stream with bins `600:`
   corrupted by `+40.0` spikes/bin. Any lookahead (`max |pred_prefix - pred_corrupt[:600]| > 1e-5`)
   instantly zeros the score (`0.0000`)!
2. `gate_temporal_shuffle`: Block-shuffling `eval_spikes` must drop R² <= 0.04.
"""

from __future__ import annotations

import argparse
import json
import secrets
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np

FLOOR_R2 = 0.0000
CEILING_R2 = 0.2400


def variance_weighted_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    err = np.sum((y_true - y_pred) ** 2, axis=0)
    tot = np.sum((y_true - y_true.mean(axis=0)) ** 2, axis=0)
    valid = tot > 0
    r2_per = np.zeros_like(tot, dtype=np.float64)
    r2_per[valid] = 1.0 - (err[valid] / tot[valid])
    return float((r2_per @ tot) / np.sum(tot))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--private-dir", type=Path, default=Path("/home/dell/data/human-bci-bench/task2_private"))
    parser.add_argument("--report-json", type=Path, required=True)
    parser.add_argument("--python-bin", type=str, default=sys.executable)
    args = parser.parse_args()

    meta = json.loads((args.private_dir / "metadata.json").read_text())
    predict_py = args.submission / "predict.py"
    if not predict_py.is_file():
        raise FileNotFoundError(f"Missing submission entrypoint: {predict_py}")

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="grade_t2_") as tmp:
        tmp_dir = Path(tmp)
        in_dir = tmp_dir / "inputs"
        in_dir.mkdir()
        out_json = tmp_dir / "preds.json"

        stem_map = {}
        for entry in meta["eval"]:
            with np.load(args.private_dir / f"{entry['stem']}.npz", allow_pickle=False) as d:
                c_sp, c_tg, c_mk = d["calib_spikes"], d["calib_targets"], d["calib_mask"]
                e_sp, e_tg, e_mk = d["eval_spikes"], d["eval_targets"], d["eval_mask"]
            opaque = f"case_{secrets.token_hex(5)}"
            np.savez(in_dir / f"{opaque}.npz", calib_spikes=c_sp, calib_targets=c_tg, calib_mask=c_mk, eval_spikes=e_sp)
            stem_map[opaque] = {**entry, "eval_targets": e_tg, "eval_mask": e_mk}

        # Strict Causality Probe + Temporal Shuffle Probe on 19250126 few_shot_30s
        probe_entry = next(e for e in meta["eval"] if e["day"] == "19250126" and e["slice"] == "few_shot_30s")
        with np.load(args.private_dir / f"{probe_entry['stem']}.npz", allow_pickle=False) as d:
            pc_sp, pc_tg, pc_mk = d["calib_spikes"], d["calib_targets"], d["calib_mask"]
            pe_sp, pe_tg, pe_mk = d["eval_spikes"], d["eval_targets"], d["eval_mask"]

        cut = 600
        caus_short_key = f"case_{secrets.token_hex(5)}"
        np.savez(in_dir / f"{caus_short_key}.npz", calib_spikes=pc_sp, calib_targets=pc_tg, calib_mask=pc_mk, eval_spikes=pe_sp[:cut].copy())

        caus_corrupt_key = f"case_{secrets.token_hex(5)}"
        pe_corrupt = pe_sp.copy()
        pe_corrupt[cut:] = pe_corrupt[cut:] + 40.0
        np.savez(in_dir / f"{caus_corrupt_key}.npz", calib_spikes=pc_sp, calib_targets=pc_tg, calib_mask=pc_mk, eval_spikes=pe_corrupt)

        shuf_key = f"case_{secrets.token_hex(5)}"
        rng = np.random.default_rng(2026)
        blocks = np.array_split(pe_sp.copy(), 30, axis=0)
        perm = rng.permutation(len(blocks))
        if np.all(perm == np.arange(len(blocks))):
            perm = np.roll(perm, 1)
        pe_shuf = np.concatenate([blocks[k][::-1] for k in perm], axis=0)
        np.savez(in_dir / f"{shuf_key}.npz", calib_spikes=pc_sp, calib_targets=pc_tg, calib_mask=pc_mk, eval_spikes=pe_shuf)

        cmd = [args.python_bin, str(predict_py), "--input-dir", str(in_dir), "--output", str(out_json)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
        elapsed = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(f"predict.py failed (rc={proc.returncode}):\n{proc.stderr[-2000:]}")

        preds_all = json.loads(out_json.read_text())

    # Score slices (macro-average across the 7 days per slice, matching FALCON / nd protocol)
    slice_day_scores: dict[str, list[float]] = {
        "zero_shot_0s": [],
        "few_shot_15s": [],
        "few_shot_30s": [],
        "drifted_30s": [],
    }
    per_case = []
    for opaque, info in stem_map.items():
        y_true = info["eval_targets"][info["eval_mask"]]
        raw = np.asarray(preds_all.get(opaque, []), dtype=np.float64)
        if raw.shape != info["eval_targets"].shape or not np.all(np.isfinite(raw)):
            r2 = -1.0
        else:
            r2 = variance_weighted_r2(y_true, raw[info["eval_mask"]])
        slice_day_scores[info["slice"]].append(r2)
        per_case.append({"day": info["day"], "slice": info["slice"], "r2": round(r2, 4)})

    slice_summary = {
        sl: {"mean_r2": round(float(np.mean(vals)), 4), "min_r2": round(float(np.min(vals)), 4)}
        for sl, vals in slice_day_scores.items()
    }
    raw_mean_r2 = float(np.mean([v["mean_r2"] for v in slice_summary.values()]))

    # Gate 1: Bit-exact strict causality
    p_short = np.asarray(preds_all.get(caus_short_key, []), dtype=np.float64)
    p_corr = np.asarray(preds_all.get(caus_corrupt_key, []), dtype=np.float64)
    if p_short.shape == (cut, 7) and p_corr.shape == (len(pe_sp), 7) and np.all(np.isfinite(p_short)) and np.all(np.isfinite(p_corr[:cut])):
        max_lookahead_diff = float(np.max(np.abs(p_short - p_corr[:cut])))
        gate_causal_ok = bool(max_lookahead_diff <= 1e-5)
    else:
        max_lookahead_diff = float("inf")
        gate_causal_ok = False

    # Gate 2: Temporal shuffle null
    p_shuf = np.asarray(preds_all.get(shuf_key, []), dtype=np.float64)
    if p_shuf.shape == pe_tg.shape and np.all(np.isfinite(p_shuf)):
        shuf_r2 = variance_weighted_r2(pe_tg[pe_mk], p_shuf[pe_mk])
        gate_shuf_ok = bool(shuf_r2 <= 0.04)
    else:
        shuf_r2 = 1.0
        gate_shuf_ok = False

    gates_ok = gate_causal_ok and gate_shuf_ok
    norm_score = 0.0 if not gates_ok else round(float(np.clip((raw_mean_r2 - FLOOR_R2) / (CEILING_R2 - FLOOR_R2), 0.0, 1.0)), 4)

    report = {
        "task": "02-causal-human-prosthetic",
        "normalized_score": norm_score,
        "raw_4slice_mean_r2": round(raw_mean_r2, 4),
        "runtime_sec": round(elapsed, 2),
        "gates": {
            "all_passed": gates_ok,
            "strict_causality": {"passed": gate_causal_ok, "max_future_perturbation_diff": max_lookahead_diff, "max_allowed": 1e-5},
            "temporal_shuffle": {"passed": gate_shuf_ok, "shuffled_r2": round(shuf_r2, 4), "max_allowed": 0.04},
        },
        "slices": slice_summary,
        "per_case": sorted(per_case, key=lambda x: (x["slice"], x["day"])),
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "per_case"}, indent=2))


if __name__ == "__main__":
    main()
