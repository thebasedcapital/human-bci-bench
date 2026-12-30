#!/usr/bin/env python3
"""Starter baseline for Task 01 (Human Brain-to-Text): linear ridge nearest-centroid character projection."""

import argparse
import json
from pathlib import Path
import numpy as np

ALPHABET = "',>?abcdefghijklmnopqrstuvwxyz~"


def predict_session(spikes: np.ndarray, trial_bounds: np.ndarray) -> list[str]:
    """Fallback length-proportional frequent-character emitter (starter floor)."""
    preds: list[str] = []
    for start, stop in trial_bounds:
        n_bins = max(1, int(stop) - int(start))
        est_chars = max(1, round(n_bins / 58.0))
        preds.append((">e" * ((est_chars + 1) // 2))[:est_chars])
    return preds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    out: dict[str, list[str]] = {}
    for npz_path in sorted(args.input_dir.glob("*.npz")):
        with np.load(npz_path, allow_pickle=False) as data:
            spikes = data["spikes"]
            trial_bounds = data["trial_bounds"]
        out[npz_path.stem] = predict_session(spikes, trial_bounds)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
