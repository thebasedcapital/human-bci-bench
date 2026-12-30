# AGENTS.md — human-bci-bench (HumanNeuroBench)

End-to-end raw-data evaluation benchmarks and bespoke experimentalist compilers for **real human clinical intracortical brain-computer interfaces**, modeled on `SysNeuroBench` (Harbor v1.4) and extending it from mouse microscopy to chronic human neuroprostheses.

## Datasets & Storage Rules
- Raw NWB archives and built `.npz` splits live in `/home/dell/data/human-bci-bench/` (never commit `.nwb` or `.npz` files to git):
  - `000950/` — **FALCON H2** (`DANDI:000950`, CC-BY-4.0): BrainGate2 participant `sub-T5`, 192-channel motor-cortex attempted handwriting across 26 sessions spanning **17 months** (`2022-05-18` to `2023-10-09`).
  - `000954/` — **FALCON H1** (`DANDI:000954`, CC-BY-4.0): University of Pittsburgh participant `sub-HumanPitt`, 176-channel motor-cortex 7-DoF prosthetic arm/hand velocity control across 13 chronic days (shared cache symlinked from `/home/dell/Projects/neural-decompile/examples/recovery/data`).
- Search rule: never invoke `grep`, `egrep`, or `fgrep` on this machine; use `rg`.
- Toolchain: Python 3.12 via `uv`, Rust via `cargo`/`rustc`. Quadro RTX 4000 (`cuda:0`, 8 GB VRAM) is available to PyTorch.

## Scientific Integrity & Holdout Discipline
1. **Strict Temporal Holdout**: No model architecture, hyperparameter, threshold, or prompt may be tuned on `private_data` (`test` or `holdout` splits). All development selection uses forward temporal folds strictly inside `train/` plus synthetic artifact stress tests.
2. **Physical Anti-Cheat Gates**:
   - Task 01 (`01-human-brain-to-text`): temporal-derangement null gate, 32-channel hot/dead electrode fault gate, and trial-order reversal consistency gate.
   - Task 02 (`02-causal-human-prosthetic`): bit-exact prefix-truncation causality gate (`max |pred(X[:t]) - pred(X)[:t]| <= 1e-5`), temporal-shuffle null gate, and cross-boundary hot-channel gate.
3. **Blind Agent Sandbox**: Autonomous LLM agent runs execute inside an isolated `/tmp/bci_blind_run_<id>/app` workspace containing only `instruction.md`, `data/train/`, and starter `submission/predict.py`, with zero access to `private_data`, `grade.py`, or reference solutions.
