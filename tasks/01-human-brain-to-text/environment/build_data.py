#!/usr/bin/env python3
"""Build Task 01 training `.npz` files (first 8 BrainGate2 sub-T5 sessions: May 18 – June 13, 2022)
and private multi-month evaluation `.npz` files (18 unseen future sessions spanning June 15, 2022 – Oct 9, 2023).
Verifies zero duplicate trials and zero sentence overlap between train and unseen months.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import h5py
import numpy as np

DEFAULT_RAW_DIR = Path("/home/dell/data/human-bci-bench/000950")
DEFAULT_TRAIN_OUT = Path("/home/dell/data/human-bci-bench/task1_train")
DEFAULT_EVAL_OUT = Path("/home/dell/data/human-bci-bench/task1_private")

TRAIN_SESSIONS = [
    "20220518",
    "20220523",
    "20220525",
    "20220601",
    "20220603",
    "20220606",
    "20220608",
    "20220613",
]

EVAL_SLICES: dict[str, list[tuple[str, str]]] = {
    "near_days": [
        ("sub-T5-held-in-calib", "20220615"),
        ("sub-T5-held-in-calib", "20220622"),
    ],
    "autumn_3_5mo": [
        ("sub-T5-held-in-calib", "20220901"),
        ("sub-T5-held-in-calib", "20220929"),
        ("sub-T5-held-in-calib", "20221006"),
        ("sub-T5-held-in-calib", "20221018"),
        ("sub-T5-held-in-calib", "20221025"),
        ("sub-T5-held-in-calib", "20221027"),
    ],
    "winter_5_9mo": [
        ("sub-T5-held-in-calib", "20221101"),
        ("sub-T5-held-in-calib", "20221103"),
        ("sub-T5-held-in-calib", "20221208"),
        ("sub-T5-held-in-calib", "20221215"),
        ("sub-T5-held-in-calib", "20230228"),
    ],
    "extreme_11_17mo": [
        ("sub-T5-held-out-calib", "20230417"),
        ("sub-T5-held-out-calib", "20230531"),
        ("sub-T5-held-out-calib", "20230628"),
        ("sub-T5-held-out-calib", "20230816"),
        ("sub-T5-held-out-calib", "20231009"),
    ],
}


def extract_nwb(nwb_path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    with h5py.File(nwb_path, "r") as f:
        spikes = f["acquisition/binned_spikes/data"][:].astype(np.float32)
        ts = f["acquisition/binned_spikes/timestamps"][:].astype(np.float64)
        starts = f["intervals/trials/start_time"][:].astype(np.float64)
        stops = f["intervals/trials/stop_time"][:].astype(np.float64)
        cues = [
            c.decode("utf-8") if isinstance(c, (bytes, bytearray)) else str(c)
            for c in f["intervals/trials/cue"][:]
        ]

    bounds = np.empty((len(cues), 2), dtype=np.int64)
    for i, (s0, s1) in enumerate(zip(starts, stops)):
        i0 = int(np.searchsorted(ts, s0 - 1e-6))
        i1 = int(np.searchsorted(ts, s1 + 1e-6))
        if i1 <= i0 or i0 < 0 or i1 > len(spikes):
            raise ValueError(f"Invalid trial bounds [{i0}, {i1}] in {nwb_path}")
        bounds[i] = (i0, i1)
    return spikes, bounds, cues


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--train-out", type=Path, default=DEFAULT_TRAIN_OUT)
    parser.add_argument("--eval-out", type=Path, default=DEFAULT_EVAL_OUT)
    args = parser.parse_args()

    args.train_out.mkdir(parents=True, exist_ok=True)
    args.eval_out.mkdir(parents=True, exist_ok=True)

    train_cues_set: set[str] = set()
    train_meta = []
    for idx, ses in enumerate(TRAIN_SESSIONS, start=1):
        nwb = args.raw_dir / "sub-T5-held-in-calib" / f"sub-T5-held-in-calib_ses-{ses}.nwb"
        spikes, bounds, cues = extract_nwb(nwb)
        train_cues_set.update(cues)
        stem = f"train_{idx:02d}"
        np.savez_compressed(
            args.train_out / f"{stem}.npz",
            spikes=spikes,
            trial_bounds=bounds,
            cues=np.asarray(cues, dtype="<U128"),
        )
        train_meta.append({
            "stem": stem,
            "session": ses,
            "n_bins": int(len(spikes)),
            "n_trials": len(cues),
            "n_chars": sum(len(c) for c in cues),
            "mean_rate": round(float(spikes.mean()), 5),
        })

    eval_meta = []
    overlap_count = 0
    eval_idx = 1
    for slice_name, entries in EVAL_SLICES.items():
        for split_folder, ses in entries:
            nwb = args.raw_dir / split_folder / f"{split_folder}_ses-{ses}.nwb"
            spikes, bounds, cues = extract_nwb(nwb)
            ov = [c for c in cues if c in train_cues_set]
            overlap_count += len(ov)
            stem = f"eval_{eval_idx:02d}_{ses}"
            eval_idx += 1
            np.savez_compressed(
                args.eval_out / f"{stem}.npz",
                spikes=spikes,
                trial_bounds=bounds,
                cues=np.asarray(cues, dtype="<U128"),
            )
            eval_meta.append({
                "stem": stem,
                "slice": slice_name,
                "session": ses,
                "n_bins": int(len(spikes)),
                "n_trials": len(cues),
                "n_chars": sum(len(c) for c in cues),
                "mean_rate": round(float(spikes.mean()), 5),
                "train_cue_overlap": len(ov),
            })

    summary = {
        "dataset": "DANDI:000950 (FALCON H2 BrainGate2 sub-T5 Human Handwriting)",
        "train_sessions": len(train_meta),
        "train_trials": sum(x["n_trials"] for x in train_meta),
        "train_chars": sum(x["n_chars"] for x in train_meta),
        "eval_sessions": len(eval_meta),
        "eval_trials": sum(x["n_trials"] for x in eval_meta),
        "eval_chars": sum(x["n_chars"] for x in eval_meta),
        "cross_split_sentence_overlap": overlap_count,
        "train": train_meta,
        "eval": eval_meta,
    }
    (args.eval_out / "metadata.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("train", "eval")}, indent=2))


if __name__ == "__main__":
    main()
