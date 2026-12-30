# harbor-canary: b1c70950-4a8e-4d12-9c31-88f2a701e5b4

`/app/data/train/` has 20 ms binned intracortical Utah-array spike recordings (`spikes`), trial `[start_bin, stop_bin]` intervals (`trial_bounds`), and copied sentence strings (`cues`) from human motor cortex during self-paced attempted handwriting across 8 early recording sessions.

I want you to build a chronic brain-to-text decoding pipeline and put all your code and weights in `/app/submission/`.

Specs:
- The CLI entrypoint is `python3 /app/submission/predict.py --input-dir <dir> --output <json>`.
- `--input-dir` is a folder of unlabeled session `.npz` files (`spikes` and `trial_bounds` only), and `--output` is a JSON file mapping each file stem (like `"train_01"`) to a list of decoded strings, one per row of `trial_bounds`.
- The pipeline must generalize zero-label to unseen recording sessions spanning up to 16 months later under firing-rate shifts, electrode dropouts/bursts, and neural drift.
