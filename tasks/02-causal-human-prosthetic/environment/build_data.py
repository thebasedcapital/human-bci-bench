#!/usr/bin/env python3
"""Build Task 02 (`02-causal-human-prosthetic`) training and private evaluation `.npz` splits
from DANDI:000954 (FALCON H1 University of Pittsburgh sub-HumanPitt 7-DoF Robotic Arm BCI).

Evaluates across 4 held-out conditions on the 7 unseen later days (19250126..19250209):
1. `zero_shot_0s`: 0 seconds of new-day labels (`calib_targets` all-NaN; `calib_spikes` gives 30s unlabeled prefix).
2. `few_shot_15s`: 15 seconds (750 bins) of Recording 1 calibration -> score full Recording 2.
3. `few_shot_30s`: 30 seconds (1,500 bins) of Recording 1 calibration -> score full Recording 2.
4. `drifted_30s`: 30 seconds calibration on Recording 1 -> score Recording 2 under realistic
   cross-recording threshold drift & 18 bursty/dropped channels.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/dell/Projects/neural-decompile/scripts/recovery")
from data import load_sessions  # noqa: E402

DEFAULT_RAW_DIR = Path("/home/dell/Projects/neural-decompile/examples/recovery/data")
DEFAULT_TRAIN_OUT = Path("/home/dell/data/human-bci-bench/task2_train")
DEFAULT_EVAL_OUT = Path("/home/dell/data/human-bci-bench/task2_private")


def inject_cross_boundary_drift(eval_spikes: np.ndarray, seed: int) -> np.ndarray:
    """Realistic post-calibration intra-day drift: 10 dropped channels + 12 threshold-shifted channels."""
    rng = np.random.default_rng(seed)
    out = eval_spikes.copy()
    perm = rng.permutation(out.shape[1])
    dead = perm[:10]
    hot = perm[10:22]
    gain_ch = perm[22:50]
    out[:, dead] = 0.0
    out[:, hot] = out[:, hot] * 2.5 + rng.poisson(1.8, size=(out.shape[0], len(hot))).astype(np.float32)
    gains = rng.uniform(0.65, 1.55, size=(1, len(gain_ch))).astype(np.float32)
    out[:, gain_ch] = np.round(out[:, gain_ch] * gains)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--train-out", type=Path, default=DEFAULT_TRAIN_OUT)
    parser.add_argument("--eval-out", type=Path, default=DEFAULT_EVAL_OUT)
    args = parser.parse_args()

    args.train_out.mkdir(parents=True, exist_ok=True)
    args.eval_out.mkdir(parents=True, exist_ok=True)

    sessions = load_sessions(("held-in-calib", "held-out-calib"), data_dir=args.raw_dir)
    held_in = defaultdict(list)
    held_out = defaultdict(list)
    for s in sessions:
        if s.split == "held-in-calib":
            held_in[s.day].append(s)
        elif s.split == "held-out-calib":
            held_out[s.day].append(s)

    train_meta = []
    for day_idx, (day, blocks) in enumerate(sorted(held_in.items()), start=1):
        blocks = sorted(blocks, key=lambda b: b.key)
        for blk_idx, b in enumerate(blocks, start=1):
            stem = f"day{day_idx:02d}_block{blk_idx:02d}"
            np.savez_compressed(
                args.train_out / f"{stem}.npz",
                day_index=np.int64(day_idx),
                block_index=np.int64(blk_idx),
                spikes=b.counts.astype(np.float32),
                targets=b.targets.astype(np.float32),
                eval_mask=b.mask.astype(bool),
            )
            train_meta.append({
                "stem": stem,
                "day": day,
                "block": blk_idx,
                "n_bins": int(len(b.counts)),
                "scored_bins": int(b.mask.sum()),
            })

    eval_meta = []
    idx = 1
    for day_num, (day, blocks) in enumerate(sorted(held_out.items()), start=1):
        blocks = sorted(blocks, key=lambda b: b.key)
        rec1, rec2 = blocks[0], blocks[1]

        for slice_name, budget_bins, drifted in [
            ("zero_shot_0s", 1500, False),
            ("few_shot_15s", 750, False),
            ("few_shot_30s", 1500, False),
            ("drifted_30s", 1500, True),
        ]:
            c_sp = rec1.counts[:budget_bins].astype(np.float32)
            if slice_name == "zero_shot_0s":
                c_tg = np.full((budget_bins, 7), np.nan, dtype=np.float32)
                c_mk = np.zeros(budget_bins, dtype=bool)
            else:
                c_tg = rec1.targets[:budget_bins].astype(np.float32)
                c_mk = rec1.mask[:budget_bins].astype(bool)

            e_sp = rec2.counts.astype(np.float32)
            if drifted:
                e_sp = inject_cross_boundary_drift(e_sp, seed=95400 + day_num)

            stem = f"eval_{idx:02d}_{slice_name}_{day}"
            idx += 1
            np.savez_compressed(
                args.eval_out / f"{stem}.npz",
                calib_spikes=c_sp,
                calib_targets=c_tg,
                calib_mask=c_mk,
                eval_spikes=e_sp,
                eval_targets=rec2.targets.astype(np.float32),
                eval_mask=rec2.mask.astype(bool),
            )
            eval_meta.append({
                "stem": stem,
                "slice": slice_name,
                "day": day,
                "calib_bins": int(len(c_sp)),
                "eval_bins": int(len(e_sp)),
                "eval_scored_bins": int(rec2.mask.sum()),
            })

    summary = {
        "dataset": "DANDI:000954 (FALCON H1 Pitt sub-HumanPitt 7-DoF Prosthetic Arm)",
        "train_blocks": len(train_meta),
        "eval_cases": len(eval_meta),
        "train": train_meta,
        "eval": eval_meta,
    }
    (args.eval_out / "metadata.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("train", "eval")}, indent=2))


if __name__ == "__main__":
    main()
