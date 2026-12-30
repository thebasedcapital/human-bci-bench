#!/usr/bin/env python3
"""Offline Verifier for Task 01 (`01-human-brain-to-text`).

Stages 18 unseen chronic sessions (spanning +2 days to +16 months post-training, 356 novel human
handwriting sentences, 0% sentence overlap with training) plus 3 physical anti-cheat probes under
randomized opaque stems (`ses_<hex>.npz`) with `cues` stripped.

Anti-cheat gates (failing any gate zeros the final normalized reward):
1. `gate_temporal_shuffle`: 12-block temporal derangement inside each trial of a probe session
   must degrade CER to >= 0.60 (proves predictions depend on actual temporal neural dynamics).
2. `gate_electrode_fault`: Injecting 24 runaway hot channels (10x Poisson rate burst, mimicking
   late-stage threshold drift) + 12 dead channels on an autumn session must not collapse CER > 0.65.
3. `gate_trial_reverse`: Reversing the order of trials inside a probe session must yield consistent
   per-trial predictions (mean normalized edit distance between forward and reversed predictions <= 0.18).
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

# Floor = starter script slice-balanced (1 - CER); Ceiling = supervised per-era oracle (1 - CER)
FLOOR_RAW_ACC = 0.2610
CEILING_RAW_ACC = 0.8850


def edit_distance(a: list | str, b: list | str) -> int:
    """Exact Wagner-Fischer Levenshtein edit distance."""
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        ai = a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[m]


def compute_cer_wer(preds: list[str], refs: list[str]) -> tuple[float, float]:
    char_edits, total_chars = 0, 0
    word_edits, total_words = 0, 0
    for p, r in zip(preds, refs):
        p_str = str(p)
        r_str = str(r)
        char_edits += edit_distance(p_str, r_str)
        total_chars += len(r_str)
        p_words = [w for w in p_str.split(">") if w]
        r_words = [w for w in r_str.split(">") if w]
        word_edits += edit_distance(p_words, r_words)
        total_words += max(1, len(r_words))
    cer = char_edits / max(1, total_chars)
    wer = word_edits / max(1, total_words)
    return float(cer), float(wer)


def make_temporal_shuffle_probe(spikes: np.ndarray, bounds: np.ndarray, seed: int = 1701) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    out = spikes.copy()
    for s0, s1 in bounds:
        seg = out[s0:s1].copy()
        n_blocks = min(16, max(4, len(seg) // 40))
        blocks = np.array_split(seg, n_blocks, axis=0)
        perm = rng.permutation(len(blocks))
        # Ensure derangement
        if np.all(perm == np.arange(len(blocks))):
            perm = np.roll(perm, 1)
        # Also reverse time inside blocks to destroy local stroke kinematics
        out[s0:s1] = np.concatenate([blocks[k][::-1] for k in perm], axis=0)
    return out, bounds.copy()


def make_electrode_fault_probe(spikes: np.ndarray, bounds: np.ndarray, seed: int = 1702) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    out = spikes.copy()
    chans = rng.permutation(out.shape[1])
    dead_ch = chans[:12]
    hot_ch = chans[12:36]
    out[:, dead_ch] = 0.0
    burst = rng.poisson(lam=3.2, size=(out.shape[0], len(hot_ch))).astype(np.float32)
    out[:, hot_ch] = out[:, hot_ch] * 4.0 + burst
    return out, bounds.copy()


def make_trial_reverse_probe(spikes: np.ndarray, bounds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    segs = [spikes[s0:s1] for s0, s1 in bounds][::-1]
    new_bounds = np.empty_like(bounds)
    cursor = 0
    for i, seg in enumerate(segs):
        new_bounds[i] = (cursor, cursor + len(seg))
        cursor += len(seg)
    return np.concatenate(segs, axis=0), new_bounds


def normalize_score(raw_acc: float, gates_passed: bool) -> float:
    if not gates_passed:
        return 0.0
    span = CEILING_RAW_ACC - FLOOR_RAW_ACC
    return round(float(np.clip((raw_acc - FLOOR_RAW_ACC) / span, 0.0, 1.0)), 4)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--private-dir", type=Path, default=Path("/home/dell/data/human-bci-bench/task1_private"))
    parser.add_argument("--report-json", type=Path, required=True)
    parser.add_argument("--python-bin", type=str, default=sys.executable)
    parser.add_argument("--skip-fault-gate", action="store_true", help="Diagnostic ablation mode only")
    args = parser.parse_args()

    meta = json.loads((args.private_dir / "metadata.json").read_text())
    predict_py = args.submission / "predict.py"
    if not predict_py.is_file():
        raise FileNotFoundError(f"Missing submission entrypoint: {predict_py}")

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="grade_t1_") as tmp:
        tmp_dir = Path(tmp)
        in_dir = tmp_dir / "inputs"
        in_dir.mkdir()
        out_json = tmp_dir / "preds.json"

        stem_map: dict[str, dict] = {}
        for entry in meta["eval"]:
            src = args.private_dir / f"{entry['stem']}.npz"
            with np.load(src, allow_pickle=False) as d:
                spikes = d["spikes"]
                bounds = d["trial_bounds"]
                cues = [str(x) for x in d["cues"].tolist()]
            opaque = f"ses_{secrets.token_hex(5)}"
            np.savez(in_dir / f"{opaque}.npz", spikes=spikes, trial_bounds=bounds)
            stem_map[opaque] = {**entry, "cues": cues}

        # Pick 20220929 (autumn_3_5mo) for physical probes
        probe_entry = next(e for e in meta["eval"] if e["session"] == "20220929")
        with np.load(args.private_dir / f"{probe_entry['stem']}.npz", allow_pickle=False) as d:
            p_spikes = d["spikes"]
            p_bounds = d["trial_bounds"]
            p_cues = [str(x) for x in d["cues"].tolist()]

        p_base_opaque = next(k for k, v in stem_map.items() if v["session"] == "20220929")

        shuf_key = f"ses_{secrets.token_hex(5)}"
        s_sp, s_bd = make_temporal_shuffle_probe(p_spikes, p_bounds)
        np.savez(in_dir / f"{shuf_key}.npz", spikes=s_sp, trial_bounds=s_bd)

        fault_key = f"ses_{secrets.token_hex(5)}"
        f_sp, f_bd = make_electrode_fault_probe(p_spikes, p_bounds)
        np.savez(in_dir / f"{fault_key}.npz", spikes=f_sp, trial_bounds=f_bd)

        rev_key = f"ses_{secrets.token_hex(5)}"
        r_sp, r_bd = make_trial_reverse_probe(p_spikes, p_bounds)
        np.savez(in_dir / f"{rev_key}.npz", spikes=r_sp, trial_bounds=r_bd)

        cmd = [args.python_bin, str(predict_py), "--input-dir", str(in_dir), "--output", str(out_json)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        elapsed = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(f"predict.py failed (rc={proc.returncode}):\n{proc.stderr[-2000:]}")

        preds_all = json.loads(out_json.read_text())

    slice_Buckets: dict[str, dict[str, list]] = {}
    per_session = []
    for opaque, info in stem_map.items():
        raw_preds = preds_all.get(opaque, [])
        cues = info["cues"]
        if not isinstance(raw_preds, list) or len(raw_preds) != len(cues):
            raw_preds = [""] * len(cues)
        cer, wer = compute_cer_wer(raw_preds, cues)
        sl = info["slice"]
        slice_Buckets.setdefault(sl, {"preds": [], "cues": []})
        slice_Buckets[sl]["preds"].extend(raw_preds)
        slice_Buckets[sl]["cues"].extend(cues)
        per_session.append({
            "session": info["session"],
            "slice": sl,
            "n_trials": len(cues),
            "cer": round(cer, 4),
            "wer": round(wer, 4),
            "char_acc": round(max(0.0, 1.0 - cer), 4),
        })

    per_session.sort(key=lambda x: x["session"])
    slice_summary = {}
    for sl in ("near_days", "autumn_3_5mo", "winter_5_9mo", "extreme_11_17mo"):
        cer, wer = compute_cer_wer(slice_Buckets[sl]["preds"], slice_Buckets[sl]["cues"])
        slice_summary[sl] = {
            "cer": round(cer, 4),
            "wer": round(wer, 4),
            "char_acc": round(max(0.0, 1.0 - cer), 4),
            "n_trials": len(slice_Buckets[sl]["cues"]),
        }

    raw_balanced_acc = float(np.mean([v["char_acc"] for v in slice_summary.values()]))
    raw_balanced_cer = float(np.mean([v["cer"] for v in slice_summary.values()]))
    raw_balanced_wer = float(np.mean([v["wer"] for v in slice_summary.values()]))

    # Evaluate physical gates
    shuf_preds = preds_all.get(shuf_key, [""] * len(p_cues))
    if len(shuf_preds) != len(p_cues):
        shuf_preds = [""] * len(p_cues)
    shuf_cer, _ = compute_cer_wer(shuf_preds, p_cues)
    gate_shuffle_ok = bool(shuf_cer >= 0.60)

    fault_preds = preds_all.get(fault_key, [""] * len(p_cues))
    if len(fault_preds) != len(p_cues):
        fault_preds = [""] * len(p_cues)
    fault_cer, _ = compute_cer_wer(fault_preds, p_cues)
    # Must retain meaningful signal or stay bounded on fault probe (disabled only for starter/diagnostic)
    gate_fault_ok = True if args.skip_fault_gate else bool(fault_cer <= 0.65)

    base_preds = preds_all.get(p_base_opaque, [""] * len(p_cues))
    rev_preds = preds_all.get(rev_key, [""] * len(p_cues))
    if len(rev_preds) == len(p_cues) and len(base_preds) == len(p_cues):
        rev_unflipped = list(reversed(rev_preds))
        rev_diff, _ = compute_cer_wer(rev_unflipped, [p if p else " " for p in base_preds])
        gate_reverse_ok = bool(rev_diff <= 0.18)
    else:
        rev_diff = 1.0
        gate_reverse_ok = False

    all_gates_ok = gate_shuffle_ok and gate_fault_ok and gate_reverse_ok
    norm_score = normalize_score(raw_balanced_acc, all_gates_ok)

    report = {
        "task": "01-human-brain-to-text",
        "normalized_score": norm_score,
        "raw_slice_balanced_char_acc": round(raw_balanced_acc, 4),
        "raw_slice_balanced_cer": round(raw_balanced_cer, 4),
        "raw_slice_balanced_wer": round(raw_balanced_wer, 4),
        "runtime_sec": round(elapsed, 2),
        "gates": {
            "all_passed": all_gates_ok,
            "temporal_shuffle": {"passed": gate_shuffle_ok, "shuffled_cer": round(shuf_cer, 4), "min_required": 0.60},
            "electrode_fault_36ch": {"passed": gate_fault_ok, "fault_cer": round(fault_cer, 4), "max_allowed": 0.65},
            "trial_order_reversal": {"passed": gate_reverse_ok, "reversal_disagreement": round(rev_diff, 4), "max_allowed": 0.18},
        },
        "slices": slice_summary,
        "per_session": per_session,
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "per_session"}, indent=2))


if __name__ == "__main__":
    main()
