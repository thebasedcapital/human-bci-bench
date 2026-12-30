#!/usr/bin/env python3
"""Starter baseline for Task 02 (`02-causal-human-prosthetic`): zero-velocity emitter (`R² = 0.00`)."""

import argparse
import json
from pathlib import Path
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    out = {}
    for npz_path in sorted(args.input_dir.glob("*.npz")):
        with np.load(npz_path, allow_pickle=False) as d:
            t_eval = int(d["eval_spikes"].shape[0])
        out[npz_path.stem] = np.zeros((t_eval, 7), dtype=np.float32).tolist()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
