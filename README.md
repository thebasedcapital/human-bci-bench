<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/tbc-banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/tbc-banner-light.svg">
  <img alt="human-bci-bench — Clinical human intracortical BCI benchmarks" src="docs/assets/tbc-banner-light.svg" width="100%">
</picture>

<br>

**Do pretrained neural foundation models outperform bespoke, physics-grounded decoders—or autonomous agents building them—on real chronic human brain-computer interfaces?**

---

## Overview

`human-bci-bench` brings the [`SysNeuroBench`](https://github.com/offpolicyinc/sysneurobench) experimentalist benchmark paradigm to **clinical human intracortical motor-cortex recordings** from the [`FALCON`](https://dandiarchive.org/dandiset/000950) benchmark (`DANDI:000950` and `DANDI:000954`).

Every split is strictly forward-chronological. There is no synthetic training data. Every submission must pass offline physical anti-cheat verifiers—checking bit-exact prefix causality, temporal-shuffle nulls, and injected electrode dropouts—before receiving a nonzero score.

- **Task 01 (`01-human-brain-to-text`, `DANDI:000950`)** — BrainGate2 participant `sub-T5`, 192-channel attempted handwriting across **17 months** (`18` unseen future sessions, `356` novel sentences, `0%` sentence overlap).
- **Task 02 (`02-causal-human-prosthetic`, `DANDI:000954`)** — University of Pittsburgh participant `sub-HumanPitt`, 176-channel 7-DoF prosthetic velocity control evaluated across zero-shot, few-shot (`15 s`, `30 s`), and post-calibration fault drift (`drifted_30s`).

---

## Key Findings

### 1. A Blind Agent Outperforms Pretrained Foundation Baselines Zero-Shot (Task 02)
Inside an isolated zero-internet sandbox (`run_5f23e5`, `21` tool calls, `1,120.1 s`), **`Claude Sonnet 5.5`** iteratively designed a drift-augmented 4-GRU ensemble from forward-day validation alone. It passed bit-exact prefix causality (`max_future_perturbation_diff = 0.0`) and reached **`0.4770` zero-label unseen-day R²** (`0.3833` 4-slice mean)—beating target-normalized `CausalNDT2` both zero-shot (`0.1975`) and after 30 s fine-tuning (`0.3903`), `CausalGRU` (`0.1448` / `0.2027`), Frozen Causal Wiener (`0.1120`), and our human-authored linear reference (`0.1800`).

### 2. Static Calibration Breaks Under Mid-Session Drift; Streaming Rust Stays Positive
When electrodes drop out or burst after calibration (`drifted_30s`), every decoder tied to static calibration-block normalization suffers negative-day collapses: `CausalNDT2` (`-0.5763` frozen / `-0.7135` fine-tuned), `CausalGRU` (`-1.7380` / `-1.7841`), Blind `Opus 5.5` (`-1.8698`), and Blind `Sonnet 5.5` (worst day `-0.2565`).

Pairing multi-τ (`80 / 200 / 480 ms`) causal filters with an online causal running z-score (`τ = 30 s`), a variance-jump shield, and a Rank-6 residual patch yields the **highest `drifted_30s` stability (`+0.1521` mean, `+0.0780` worst day, zero negative days)**. That entire pipeline compiles to **186 lines of `std`-only Rust** running in **`23.318 µs / bin`** (`857.7×` faster than the `20 ms` real-time budget) with **`6.94e-18`** max parity error across `68,932` bins.

### 3. Year-Scale Drift Collapses Foundation Baselines on Brain-to-Text (Task 01)
Across 17 months of chronic drift—culminating in a **`12.6×` firing-rate surge (`2.5606` spikes/bin, `47` hot channels)** on `2023-10-09`—frozen `NDT2` (`CER = 0.9561`), session-z-scored `NDT2` (`0.8415`), `FALCON-BiGRU` (`1.2388–1.6223`), and 24-step Blind `Opus 5.5` (`0.9501`) all fail the physical verifier (`normalized_score = 0.0000`).

A bespoke pipeline combining `5%–95%` trimmed session alignment, hot/dead channel reliability shielding, a shared BiGRU, unsupervised TTA, and a 4-gram beam LM reaches `0.2778–0.2801` CER on `near_days` (`78.63%` character accuracy on `2022-06-15`), passes the 36-channel fault probe (`0.5246 <= 0.65`), and achieves `0.5893` 17-month slice-balanced CER (`41.07%` char acc, `normalized_score = 0.2399`). Untouched holdout ablations also show that applying nonlinear Anscombe `√x` *before* linear session z-scoring distorts additive baseline drift (`CER: 0.6130 -> 0.6439`, `fault_cer: 0.6178 -> 0.6921`).

Extending that linear-rate + robust-shield pipeline with a Stavisky-inspired (`arXiv:2612.46087`) **3-seed Hybrid BiGRU+Transformer + Neural Language Encoder (NLE) + order-invariant consensus TTA + N-best NLE reranking (`nle_ensemble_v2`)**—selected strictly on forward-dev folds (`train_01..06 -> train_07..08`)—cuts `near_days` CER nearly in half to **`0.1449`** (`89.19%` character accuracy on `2022-06-15`), drops 36-channel fault CER to **`0.3969`**, and raises the locked 17-month score to **`0.5254` CER** (`47.46%` char acc, `normalized_score = 0.3423`, **+42.7% relative**), still leaving **65.8% benchmark headroom** on zero-label multi-year drift.

---

## Task 02: Causal Human Prosthetic (`DANDI:000954`)

| Solver / Pipeline | Causality Gate (`<= 1e-5`) | `zero_shot_0s` R² | `few_shot_15s` R² | `few_shot_30s` R² | `drifted_30s` R² (Worst Day) | 4-Slice Mean R² | Normalized Score |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Blind Agent: `Claude Sonnet 5.5` (`run_5f23e5`, 4-GRU)** | `0.0` (PASS) | **0.4770** | **0.4770** | **0.4770** | 0.1020 (`-0.2565`) | **0.3833** | **1.0000** |
| **5-Step Causal Reference (`std` Rust, `23.3 µs/bin`)** | `0.0` (PASS) | 0.1800 | 0.1824 | 0.1831 | **0.1521 (`+0.0780`)** | 0.1744 | 0.7267 |
| **FALCON Frozen 600 ms Causal Wiener** | `0.0` (PASS) | 0.1120 | 0.1120 | 0.1120 | -0.1131 (`-0.4006`) | 0.0557 | 0.2322 |
| **Causal `NDT2` Patch Transformer + 30 s Fine-Tune** | `1.0e-7` (PASS) | 0.1975 | 0.2798 | 0.3903 | -0.7135 (`-1.8944`) | 0.0385 | 0.1605 |
| **Causal `NDT2` Patch Transformer (Frozen, 30% MAE)** | `1.0e-7` (PASS) | 0.1975 | 0.1975 | 0.1975 | -0.5763 (`-2.0787`) | 0.0040 | 0.0169 |
| **Acausal Whole-Recording Z-Score Probe (Illegal Lookahead)** | `0.0110` (**FAIL**) | 0.1285 | 0.1285 | 0.1285 | 0.1191 (`+0.0766`) | 0.1262 | **0.0000** |
| **Starter Causal EMA Ridge** | `0.0` (PASS) | -0.0014 | -0.0014 | -0.0014 | -0.0014 (`-0.0019`) | -0.0014 | 0.0000 |
| **Naive 30 s Re-Fit 600 ms Wiener (`5,281` params)** | `0.0` (PASS) | 0.1120 | -0.0444 | 0.0250 | -0.5833 (`-1.3723`) | -0.1227 | 0.0000 |
| **Causal Multi-Session `GRU` (Frozen / 30 s Fine-Tuned)** | `1.0e-7` (PASS) | 0.1448 | 0.0775 | 0.2027 | -1.7841 (`-5.5659`) | -0.3398 | 0.0000 |
| **Blind Agent: `Claude Opus 5.5` (`run_14063d`, Ridge)** | `0.0` (PASS) | 0.1284 | 0.1028 | 0.1318 | -1.8698 (`-4.7231`) | -0.3767 | 0.0000 |

### Leave-One-Out Ablations (`results/task2_ablate_0..5.json`)

| Configuration | `zero_shot_0s` | `few_shot_15s` | `few_shot_30s` | `drifted_30s` (Worst Day) | 4-Slice Mean R² | Normalized Score |
|---|---:|---:|---:|---:|---:|---:|
| **Full 5-Step Causal Reference (`ablate=0`)** | 0.1800 | 0.1824 | 0.1831 | **0.1521 (`+0.0780`)** | 0.1744 | 0.7267 |
| `-Step 1`: Drop Multi-τ (`80/200/480 ms`) & Poisson `√x` | 0.1514 | 0.1528 | 0.1536 | 0.1321 (`+0.0887`) | 0.1475 | 0.6145 |
| `-Step 2`: Drop Online Causal Running Z-Score (`τ=30 s`) | 0.1217 | 0.1496 | 0.1528 | 0.0666 (`-0.0035`) | 0.1227 | 0.5111 |
| `-Step 3`: Drop Huber `4.5 tanh` & Variance-Jump Shield | **0.1891** | **0.1892** | **0.1921** | 0.1515 (`+0.0533`) | **0.1805** | **0.7520** |
| `-Step 4`: Drop Cross-Day Drift Prior & Rank-6 Patch | 0.1798 | 0.1750 | 0.1798 | 0.1485 (`+0.0727`) | 0.1708 | 0.7116 |
| `-Step 5`: Drop Causal Kinematic Smoother (`β=0.10`) | 0.1529 | 0.1552 | 0.1555 | 0.1281 (`+0.0538`) | 0.1479 | 0.6164 |

---

## Task 01: 17-Month Brain-to-Text (`DANDI:000950`)

| Configuration / Baseline | 36-Ch Fault CER (`<= 0.65`) | `near_days` (+2–9d) | `autumn` (+3–5mo) | `winter` (+5–9mo) | `extreme` (+11–17mo) | Mean CER (Char Acc) | Normalized Score |
|---|---:|---:|---:|---:|---:|---:|---:|
| **3-Seed Hybrid BiGRU+Transformer + NLE + Consensus TTA + LM (`nle_ensemble_v2`)** | **0.3969 (PASS)** | **0.1449** | **0.5243** | **0.6160** | 0.8164 | **0.5254 (47.46%)** | **0.3423** |
| **Bespoke Shared BiGRU + Shield + TTA + LM (`ablate=3`)** | 0.5246 (PASS) | 0.2801 | 0.5984 | 0.6837 | 0.7950 | 0.5893 (41.07%) | 0.2399 |
| **Bespoke Linear-Rate StrokeBiGRU + Shield + TTA + LM (`ablate=1`)** | 0.6178 (PASS) | 0.2778 | 0.6365 | 0.7108 | 0.8271 | 0.6130 (38.69%) | 0.2018 |
| `-Step 5`: Drop 4-Gram CTC Beam LM (`ablate=5`, Greedy) | 0.6482 (PASS) | 0.3284 | 0.6568 | 0.7018 | 0.8289 | 0.6290 (37.10%) | 0.1763 |
| `-Step 2`: Drop 5%–95% Robust Shield (`ablate=2`) | 0.6084 (PASS) | 0.3374 | 0.7050 | 0.7463 | **0.7897** | 0.6446 (35.54%) | 0.1513 |
| `-Step 4`: Drop Unsupervised Pseudo-Label TTA (`ablate=4`) | 0.6503 (**FAIL**) | 0.3025 | 0.6563 | 0.7036 | 0.8360 | 0.6246 (37.54%) | 0.0000 |
| Full 5-Step Reference w/ `√x` + Day Affines (`ablate=0`) | 0.6921 (**FAIL**) | 0.3067 | 0.6906 | 0.7280 | 0.8503 | 0.6439 (35.61%) | 0.0000 |
| Starter Character Prior Heuristic (`FLOOR_RAW_ACC = 0.2610`) | 0.7654 (**FAIL**) | 0.7469 | 0.7423 | 0.7413 | 0.7255 | 0.7390 (26.10%) | 0.0000 |
| `NDT2` Patch Transformer + Unsupervised Session Z-Score | 0.8335 (**FAIL**) | 0.7556 | 0.8378 | 0.8437 | 0.9287 | 0.8415 (15.85%) | 0.0000 |
| Blind Agent: `Claude Opus 5.5` (`run_166829`, Dilated Conv) | 0.9508 (**FAIL**) | 0.9522 | 0.9512 | 0.9507 | 0.9465 | 0.9501 (4.98%) | 0.0000 |
| `NDT2` Patch Transformer (Frozen, Static Source Z-Score) | 1.0000 (**FAIL**) | 0.9211 | 0.9443 | 0.9681 | 0.9911 | 0.9561 (4.38%) | 0.0000 |
| `FALCON-BiGRU` Multi-Session Baseline (Frozen / Session Z-Score) | 0.8168 (**FAIL**) | 1.1663 | 1.1570 | 1.2246 | 1.2406 | 1.2388 (0.00%) | 0.0000 |

### Sample Zero-Label Decoded Sentences (`sub-T5`)

```text
2022-06-15 (+2 days, CER 0.2137 / 78.63% char accuracy)
  cue:     it>is>in>the>western>interest>to>see>mr>gorbachev>succeed~
  decoded: it>is>p>the>westerp>interest>to>see>mr>grberevsucecd

2022-09-29 (+3.5 months after 71-day gap, 0 new labels)
  cue:     although>bob>dressed>like>a>slob,>he>kept>a>neat>office~
  decoded: lthoch>bk>ressew>lk>as>cbhe>kepa>eatoffic~

2023-10-09 (+17 months, 12.6x rate burst across 47 hot channels)
  cue:     there>was>someone>in>front>with>the>sheriff~
  decoded: t>wanyo
```

---

## Integrity and Scope

- **Virgin holdout vs. prior inspection.** `DANDI:000950` (`Task 01`, 47 NWB files, `1,225.0 MB`) was downloaded fresh with SHA-256 verification and evaluated with zero test-set tuning; its locked `0.65` fault gate in `grade.py` was never altered post-hoc. `DANDI:000954` (`Task 02`) reuses public recordings previously studied in [`neural-decompile`](https://github.com/thebasedcapital/neural-decompile) (`10.5281/zenodo.19339860`). All blind LLM agent runs (`run_5f23e5`, `run_14063d`, `run_166829`) executed in isolated `/tmp` sandboxes without access to `neural-decompile`, `sysneurobench`, `grade.py`, or private evaluation splits.
- **Chronological splits vs. remote EvalAI.** Because official FALCON EvalAI private labels remain on the competition server, `human-bci-bench` constructs strict forward-chronological splits directly from the public DANDI NWB archives.
- **Single participant per task.** Results reflect two clinical participants (`sub-T5` and `sub-HumanPitt`) in offline open-loop evaluation.

---

## Repository Layout

```text
human-bci-bench/
├── run_blind_agent.py                              # Zero-internet Harbor-style sandbox runner for LLM agents
├── Makefile                                        # End-to-end build, baseline, Rust parity & blind-agent targets
├── results/                                        # 27 verified JSON evaluation reports (baselines, ablations, parity)
└── tasks/
    ├── 01-human-brain-to-text/                     # DANDI:000950 (17-month handwriting, fault & derangement gates)
    │   ├── environment/build_data.py
    │   ├── tests/grade.py
    │   ├── solution/predict.py
    │   └── submissions/                            # Blind agent code, traces & verifier reports
    └── 02-causal-human-prosthetic/                 # DANDI:000954 (7-DoF causal velocity, prefix-causality gate)
        ├── environment/build_data.py
        ├── tests/grade.py
        ├── compile_rust_stream.py
        ├── rust_runtime/prosthetic_stream.rs       # 186-line std-only streaming Rust decoder (23.3 µs/bin)
        └── submissions/                            # Blind agent code, traces & verifier reports
```

---

## Reproduce

```bash
# Build chronological splits from public DANDI NWB archives
uv run python tasks/01-human-brain-to-text/environment/build_data.py
uv run python tasks/02-causal-human-prosthetic/environment/build_data.py

# Compile and verify the std-only streaming Rust runtime (23.318 µs/bin, 6.94e-18 parity)
uv run python tasks/02-causal-human-prosthetic/compile_rust_stream.py

# Run full baselines and leave-one-out ablations
uv run python tasks/02-causal-human-prosthetic/run_baselines_and_ablations.py
uv run python tasks/01-human-brain-to-text/run_baselines_and_ablations.py

# Launch a sandboxed blind agent run
uv run python run_blind_agent.py \
  --task 02-causal-human-prosthetic \
  --model antigravity/claude-sonnet-5-5-high \
  --max-steps 22
```

Related TBC Research work: [`neural-decompile`](https://github.com/thebasedcapital/neural-decompile) (auditable streaming decoders & certified RNN/FSM repair) · [`bci-ternary-silicon`](https://github.com/thebasedcapital/bci-ternary-silicon) (multiplier-free Sky130HD cortical BCI silicon).
