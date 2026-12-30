# harbor-canary: c2d80954-7b1f-4e63-8a19-53c9e204f7a1

`/app/data/train/` has 20 ms binned intracortical spike recordings (`spikes`), 7-DoF prosthetic arm/hand velocity commands (`targets`), and scored-bin masks (`eval_mask`) across 6 earlier recording days (2–3 separate recording blocks per day) from a human clinical BCI participant.

I want you to build a strictly causal real-time 7-DoF prosthetic velocity decoding pipeline and put all your code and weights in `/app/submission/`.

Specs:
- The CLI entrypoint is `python3 /app/submission/predict.py --input-dir <dir> --output <npz_or_json>` (JSON mapping each file stem to `(T_eval, 7)` nested float lists).
- Each unseen test `.npz` file has a short new-day calibration block (`calib_spikes`, `calib_targets`, `calib_mask` — `calib_targets` may be all-NaN in zero-shot conditions) from Recording 1 and an unlabeled continuous stream `eval_spikes` from Recording 2.
- Predictions on `eval_spikes` MUST be strictly causal (prediction at bin `t` cannot depend on `eval_spikes[t+1:]`; any lookahead or whole-recording normalization fails verification) and robust to cross-day drift and noisy electrodes.
